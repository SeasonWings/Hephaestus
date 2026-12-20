"""Collect upstream runtime notices alongside the Windows build."""

import shutil
import sys
from importlib import metadata
from pathlib import Path

runtime = Path(sys.argv[1])
out = runtime / "ThirdParty"
out.mkdir(exist_ok=True)
for f in Path("notices").glob("*.txt"):
    shutil.copyfile(f, out / f.name)
base = Path(sys.base_prefix) / "LICENSE.txt"
if base.exists():
    shutil.copyfile(base, out / "Python-LICENSE.txt")

packages = (
    "av numpy opencv-python-headless scipy rapidocr onnxruntime PySide6-Essentials "
    "PySide6-Addons shiboken6 pillow omegaconf pyclipper shapely protobuf PyYAML "
    "tqdm colorlog colorama certifi charset-normalizer idna requests urllib3 "
    "packaging flatbuffers six"
)
lines = [
    "Hephaestus for Windows",
    "Qt for Python / PySide6 (LGPL v3), dynamically loaded. https://www.qt.io/qt-for-python",
    "Qt sources: https://download.qt.io/official_releases/qt/",
    "PyAV and OpenCV include FFmpeg components. https://ffmpeg.org/",
    "RapidOCR includes PaddleOCR model weights. See RapidOCR model notices.",
    "",
]
for name in packages.split():
    d = metadata.distribution(name)
    lines.append(f"{name} {d.version}   https://pypi.org/project/{name}/{d.version}/")
    for f in d.files or ():
        if not f.name.upper().startswith(
            ("LICENSE", "NOTICE", "COPYING", "THIRDPARTY", "MODEL_LICENSES")
        ):
            continue
        src = Path(d.locate_file(f))
        if src.is_file():
            dest = out / name
            dest.mkdir(exist_ok=True)
            shutil.copyfile(src, dest / str(f).replace("/", "_"))
(out / "Contents.txt").write_text("\n".join(lines) + "\n", "utf8")
