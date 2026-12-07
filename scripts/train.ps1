param(
    [int]$Epochs = 20,
    [double]$LearningRate = 0.08,
    [string]$TextFile = "data\train.txt",
    [string]$ModelFile = "models\nova-small.nvm"
)
$ErrorActionPreference = "Stop"
Set-Location (Join-Path $PSScriptRoot "..")
if (!(Test-Path ".\nova.exe")) { throw "nova.exe not found. Run .\scripts\build.ps1 first." }
New-Item -ItemType Directory -Force -Path (Split-Path $ModelFile) | Out-Null
& .\nova.exe train $TextFile $ModelFile $Epochs $LearningRate
if ($LASTEXITCODE -ne 0) { throw "Training failed with exit code $LASTEXITCODE" }
