param(
    [string]$Prompt = "Independent AI",
    [int]$Tokens = 200,
    [double]$Temperature = 0.8,
    [long]$Seed = -1,
    [string]$ModelFile = "models\nova-small.nvm"
)
$ErrorActionPreference = "Stop"
Set-Location (Join-Path $PSScriptRoot "..")
if (!(Test-Path ".\nova.exe")) { throw "nova.exe not found. Run .\scripts\build.ps1 first." }
if (!(Test-Path $ModelFile)) { throw "Model not found. Train it first with .\scripts\train.ps1." }
& .\nova.exe generate $ModelFile $Prompt $Tokens $Temperature $Seed
if ($LASTEXITCODE -ne 0) { throw "Generation failed with exit code $LASTEXITCODE" }
