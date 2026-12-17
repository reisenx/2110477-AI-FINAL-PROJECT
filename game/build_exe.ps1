# Builds dist/Othello.exe (run from anywhere; works in the game/ folder)
Set-Location $PSScriptRoot
uv run pyinstaller --onefile --windowed --name Othello --icon icon.ico `
    --add-data "icon.ico;." --add-data "icon.png;." `
    --exclude-module numpy --exclude-module scipy --exclude-module matplotlib --exclude-module pandas `
    --exclude-module PIL --exclude-module tkinter --exclude-module IPython --exclude-module pytest `
    --exclude-module setuptools --exclude-module pkg_resources main.py
if ($LASTEXITCODE -eq 0) { Write-Host "Built: $PSScriptRoot\dist\Othello.exe" }
