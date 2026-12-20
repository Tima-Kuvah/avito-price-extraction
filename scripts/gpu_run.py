"""Точка входа r1_gpu.pyz. До проверки окружения нужна только стандартная библиотека."""

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback
from zipfile import ZipFile

PYTHON = sys.executable
PACKAGE = Path(sys.argv[0]).resolve()


def setup(cv):
    if not (3, 11) <= sys.version_info[:2] <= (3, 13):
        raise RuntimeError("Выберите образ с Python 3.11–3.13 и PyTorch для NVIDIA")
    required = 12 if cv else 5
    if not Path("packages/.ready").exists() and shutil.disk_usage(".").free < required * 1024**3:
        raise RuntimeError(f"Для запуска оставьте минимум {required} ГиБ свободного места")
    subprocess.run([PYTHON, "-c", """
import torch
if tuple(map(int, torch.__version__.split('.')[:2])) < (2, 6) or not torch.cuda.is_available():
    raise RuntimeError("Нужен образ с PyTorch >= 2.6 и доступной CUDA")
print("PyTorch", torch.__version__, "GPU", torch.cuda.get_device_name(0))
print("Свободно ГиБ", round(torch.cuda.mem_get_info()[0] / 2**30, 2))
"""], check=True)
    # Устанавливаем библиотеки в каталог запуска, оставляем системный PyTorch с CUDA.
    if not Path("packages/.ready").exists():
        subprocess.run([PYTHON, "-m", "pip", "install", "--disable-pip-version-check",
                        "--only-binary=:all:", "--target", "packages", "--upgrade",
                        "-r", "requirements-gpu.txt"], check=True)
        Path("packages/.ready").touch()
    os.environ["PYTHONPATH"] = str(Path("packages").resolve()) + os.pathsep + os.getenv("PYTHONPATH", "")
    subprocess.run([PYTHON, "-c", """
import torch
from src.rubert.train import BertForSequenceClassification
if not torch.cuda.is_available():
    raise RuntimeError("CUDA недоступна после установки зависимостей")
"""], check=True)


def train(fold, smoke, cv=False, epochs=3, version=None):
    ranking = version.startswith("R2") if version else Path("ranking.json").exists()
    services = version.endswith("-S") if version else Path("services.json").exists()
    prepared = "plain" if version and not services else "prepared"
    settings = json.loads(Path("services.json").read_text(encoding="utf-8")) if services and not version else {}
    checkpoint = cv or version is not None or settings.get("extended", False)
    for batch in [16, 8, 4, 2, 1]:
        output = Path(f"fold-{fold}-batch-{batch}" if cv else f"batch-{batch}")
        if version:
            output = Path(f"{version}-batch-{batch}")
        if checkpoint and (output / "OOM").exists():
            continue
        cmd = [PYTHON, "-u", "-m", "src.rubert.train", "--prepared", prepared,
               "--fold", str(fold), "--batch-size", str(batch), "--output", str(output)]
        if ranking:
            cmd.append("--ranking")
        if services:
            cmd.append("--services-head")
        if version:
            cmd.extend(["--patience", "2"])
        elif services:
            if settings.get("extended"):
                cmd.append("--extended")
                epochs = settings["epochs"]
            cmd.extend(["--patience", str(settings["patience"])])
        if checkpoint:
            cmd.extend(["--epochs", str(epochs), "--checkpoint"])
        if smoke:
            cmd.append("--smoke")
        print("Запускаем", " ".join(cmd), flush=True)
        oom = False
        with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              text=True, encoding="utf-8", errors="replace") as process:
            for line in process.stdout:
                print(line, end="", flush=True)
                if "cuda out of memory" in line.lower() or "cuda.outofmemoryerror" in line.lower():
                    oom = True
        if process.returncode == 0:
            return output
        if not oom or batch == 1:
            raise RuntimeError("Обучение прервано. Проверьте последние строки train.log")
        if checkpoint:
            output.mkdir(exist_ok=True)
            (output / "OOM").touch()
            (output / "resume.pt").unlink(missing_ok=True)
            (output / "resume.tmp").unlink(missing_ok=True)
        print("Не хватило видеопамяти. Начинаем обучение заново с меньшим батчем.", flush=True)


def pack_results(output, name, expected):
    with ZipFile(name + ".part", "w") as archive:
        for path in output.rglob("*"):
            if path.is_file() and path.name not in ("resume.pt", "resume.tmp"):
                archive.write(path, path.relative_to(output).as_posix())
    with ZipFile(name + ".part") as archive:
        if archive.testzip() or not set(expected).issubset(archive.namelist()):
            raise RuntimeError("Не удалось проверить архив с весами")
    Path(name + ".part").replace(name)
    print("Готово", Path(name).resolve(), flush=True)


def cross_validate(smoke, epochs):
    results = Path("results")
    results.mkdir(exist_ok=True)
    expected = []
    for fold in range(5):
        destination = results / f"fold-{fold}"
        if not destination.exists():
            print(f"Фолд {fold} из 0–4", flush=True)
            output = train(fold, smoke, cv=True, epochs=epochs)
            completed = len(json.loads((output / "history.json").read_text(encoding="utf-8")))
            if completed != epochs:
                marker = output / "early_stop.json"
                if not (0 < completed < epochs and marker.is_file()
                        and json.loads(marker.read_text(encoding="utf-8"))["epoch"] == completed):
                    raise RuntimeError("Фолд не завершён и нет подтверждения ранней остановки")
            output.rename(destination)
        # Наличие папки в results означает, что фолд полностью завершён.
        (destination / "resume.pt").unlink(missing_ok=True)
        expected.append(f"fold-{fold}/best/model.safetensors")
        print("Сохранён", destination, flush=True)
    pack_results(results, "smoke-results.zip" if smoke else "results.zip", expected)


def compare(smoke):
    # Для обычной головы нужны те же токены без признака маршрутизации.
    shutil.copytree("prepared", "plain", dirs_exist_ok=True)
    path = Path("plain/examples.json")
    data = json.loads(path.read_text(encoding="utf-8"))
    for example in data["examples"]:
        del example["is_service"]
    path.write_text(json.dumps(data), encoding="utf-8")
    del data

    results = Path("results")
    results.mkdir(exist_ok=True)
    expected = ["summary.json"]
    summary = {}
    for version in ("R1", "R2", "R1-S", "R2-S"):
        destination = results / version
        if not destination.exists():
            print("Обучаем", version, flush=True)
            output = train(0, smoke, epochs=3, version=version)
            if len(json.loads((output / "history.json").read_text(encoding="utf-8"))) != 3:
                raise RuntimeError(f"{version} не завершила три эпохи")
            output.rename(destination)
        (destination / "resume.pt").unlink(missing_ok=True)
        expected.append(f"{version}/best/model.safetensors")
        best = json.loads((destination / "best_epoch.json").read_text(encoding="utf-8"))
        history = json.loads((destination / "history.json").read_text(encoding="utf-8"))
        summary[version] = history[best["epoch"] - 1]
        (results / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    pack_results(results, "smoke-results.zip" if smoke else "results.zip", expected)


def worker(smoke):
    os.environ.update(PYTHONUTF8="1", PYTHONUNBUFFERED="1", OPENBLAS_NUM_THREADS="1",
                      TOKENIZERS_PARALLELISM="false", HF_HUB_DISABLE_TELEMETRY="1",
                      HF_HUB_DOWNLOAD_TIMEOUT="120", HF_HUB_ETAG_TIMEOUT="30")
    if smoke:
        os.environ["HF_HUB_OFFLINE"] = "1"
    with ZipFile(PACKAGE) as archive:
        archive.extractall()
    if Path("compare.json").exists():
        if not smoke:
            setup(True)
        compare(smoke)
        if not smoke:
            print("Скачайте архив и остановите аренду вручную.", flush=True)
        return
    settings = Path("ranking.json") if Path("ranking.json").exists() else Path("prepared/examples.json")
    if Path("services.json").exists():
        settings = Path("services.json")
    config = json.loads(settings.read_text(encoding="utf-8"))
    fold = config["fold"]
    if not smoke:
        setup(fold == "all")
    if fold == "all":
        cross_validate(smoke, config.get("epochs", 10))
    else:
        output = train(fold, smoke)
        (output / "resume.pt").unlink(missing_ok=True)
        pack_results(output, "smoke-results.zip" if smoke else "results.zip", ["best/model.safetensors"])
    if not smoke:
        print("Скачайте архив и остановите аренду вручную.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true", help="Проверка в готовом окружении без GPU")
    parser.add_argument("--resume", type=Path, help="Папка прерванного запуска с сохранением состояния")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        if sys.platform == "linux":
            import fcntl
            lock = Path("worker.lock").open("a")
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        Path("FAILED").unlink(missing_ok=True)
        try:
            worker(args.smoke)
        except Exception:
            traceback.print_exc()
            Path("FAILED").write_text("См. train.log", encoding="utf-8")
            raise SystemExit(1)
        Path("DONE").touch()
        return

    if not args.smoke and sys.platform != "linux":
        parser.error("Нужен Linux с NVIDIA. Для локальной проверки используйте --smoke")
    with ZipFile(PACKAGE) as archive:
        manifest = {"smoke": args.smoke, "files": {i.filename: i.CRC for i in archive.infolist()}}
    if args.resume:
        folder = args.resume.resolve()
        marker = folder / "package.json"
        if not marker.is_file() or json.loads(marker.read_text()) != manifest:
            parser.error("Нужна папка этого же запуска с тем же архивом")
        if (folder / "DONE").exists():
            parser.error("Запуск уже завершён")
    else:
        prefix = "r2" if "ranking.json" in manifest["files"] else "r1"
        if "services.json" in manifest["files"]:
            prefix += "s"
            with ZipFile(PACKAGE) as archive:
                if json.loads(archive.read("services.json")).get("extended"):
                    prefix += "-extended"
        if "compare.json" in manifest["files"]:
            prefix = "compare"
        folder = Path.cwd() / time.strftime(prefix + "-%Y%m%d-%H%M%S")
        folder.mkdir(mode=0o700)
        (folder / "package.json").write_text(json.dumps(manifest))
    log = folder / "train.log"
    cmd = [PYTHON, "-X", "utf8", "-u", str(PACKAGE), "--worker"]
    if args.smoke:
        cmd.append("--smoke")
    offset = log.stat().st_size if log.exists() else 0
    with log.open("ab") as stream:
        process = subprocess.Popen(cmd, cwd=folder, stdin=subprocess.DEVNULL,
                                   stdout=stream, stderr=subprocess.STDOUT,
                                   start_new_session=sys.platform == "linux")
    print("Папка запуска", folder, flush=True)
    print("Лог", log, flush=True)
    if not args.smoke:
        print("Обучение идёт в фоне. Можно закрыть терминал, оставив сервер включённым.", flush=True)
    # Показываем лог до завершения. При разрыве SSH дочерний процесс пишет в файл.
    with log.open(encoding="utf-8", errors="replace") as stream:
        stream.seek(offset)
        while process.poll() is None:
            print(stream.read(), end="", flush=True)
            time.sleep(1)
        print(stream.read(), end="", flush=True)
    raise SystemExit(process.returncode)


if __name__ == "__main__":
    main()
