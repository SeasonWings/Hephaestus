$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
uv sync --frozen --group media --link-mode copy --inexact
if ($LASTEXITCODE) { throw 'Could not install dependencies' }
$python = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
New-Item -ItemType Directory -Force -Path build | Out-Null
& $python -c "from PySide6.QtGui import QGuiApplication; from hephaestus.views import logo; a=QGuiApplication(['build','-platform','offscreen']); assert logo(256).save('build/hephaestus.ico')"
if ($LASTEXITCODE) { throw 'Icon generation failed' }
$version = & $python -c "import hephaestus; print(hephaestus.__version__)"
if ($LASTEXITCODE) { throw 'Could not read the release version' }
$dist = Join-Path 'dist' "v$version"
$app = Join-Path $dist 'Hephaestus'
& $python -m PyInstaller --noconfirm --distpath $dist --onedir --windowed --noupx --name Hephaestus --icon build/hephaestus.ico `
    --collect-data rapidocr --add-data 'hephaestus/models:hephaestus/models' `
    --exclude-module torch --exclude-module onnx --exclude-module yt_dlp --exclude-module imageio_ffmpeg `
    --exclude-module pytest --exclude-module tkinter --exclude-module scipy.stats.tests `
    --log-level WARN desktop.py
if ($LASTEXITCODE) { throw 'Packaging failed' }
if(Test-Path -LiteralPath README.md) { Copy-Item -LiteralPath README.md -Destination $app }
& $python tools/notices.py $app
if ($LASTEXITCODE) { throw 'Runtime notices unavailable' }
