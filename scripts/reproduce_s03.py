from pathlib import Path
from subprocess import run
from sys import executable
from urllib.request import urlopen
from zipfile import ZipFile

from PIL import Image, ImageOps


root = Path(__file__).resolve().parents[1]
data = root / "data" / "s03"
sprint = root / "sprints" / "s03"

data.mkdir(parents=True, exist_ok=True)
(sprint / "figures").mkdir(exist_ok=True)

# 1. Digit Recognizer: подойдёт как готовый train.csv, так и архив Kaggle.
if not (data / "train.csv").is_file():
    archive = data / "digit-recognizer.zip"
    if not archive.is_file():
        raise SystemExit(
            "Положи digit-recognizer.zip или train.csv в data/s03/ "
            "и повтори запуск."
        )
    with ZipFile(archive) as z:
        z.extract("train.csv", data)

# 2. Wiki-Vote: скачиваем только при первом запуске.
wiki = data / "wiki-Vote.txt.gz"
if not wiki.is_file():
    url = "https://snap.stanford.edu/data/wiki-Vote.txt.gz"
    with urlopen(url, timeout=60) as response:
        wiki.write_bytes(response.read())

# 3. SVD: воспроизводим ту же чёрно-белую фотографию 512 × 512.
if not (data / "cat.png").is_file():
    url = (
        "https://raw.githubusercontent.com/scikit-image/scikit-image/"
        "v0.24.0/skimage/data/chelsea.png"
    )
    with urlopen(url, timeout=60) as response, Image.open(response) as source:
        ImageOps.fit(source.convert("L"), (512, 512)).save(data / "cat.png")

# 4. Сначала тесты. Если они упадут, до ноутбуков не доходим.
run(
    [executable, "-m", "pytest", "-q", "tests/test_spectral.py"],
    cwd=root,
    check=True,
)

# 5. Выполняем ноутбуки по порядку и сохраняем новые выводы в них самих.
for notebook in sorted(sprint.glob("*.ipynb")):
    print(f"Запускаю {notebook.name}", flush=True)
    run(
        [
            executable, "-m", "nbconvert",
            "--to", "notebook", "--execute", "--inplace",
            "--ExecutePreprocessor.kernel_name=python3",
            "--ExecutePreprocessor.timeout=1200",
            notebook.name,
        ],
        cwd=sprint,
        check=True,
    )