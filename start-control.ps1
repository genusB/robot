param([switch]$Robot, [int]$Port = 8765)
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$pythonPath = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $pythonPath)) { throw 'Missing .venv. Create the environment and install unitree_sdk2_python first.' }
$launchArgs = @('-m', 'g1_control.server', '--open', '--port', [string]$Port)
if ($Robot) { $launchArgs += '--enable-robot' }
& $pythonPath @launchArgs
