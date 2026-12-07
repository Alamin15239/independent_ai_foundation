$ErrorActionPreference = "Stop"
Set-Location (Join-Path $PSScriptRoot "..")
if (Get-Command cl.exe -ErrorAction SilentlyContinue) {
    cl.exe /nologo /std:c++17 /O2 /EHsc /W4 /D_CRT_SECURE_NO_WARNINGS engine\main.cpp engine\tensor.cpp engine\transformer.cpp engine\decoder.cpp /Fe:nova.exe
} elseif (Get-Command g++.exe -ErrorAction SilentlyContinue) {
    g++.exe -std=c++17 -O2 -Wall -Wextra -pedantic engine\main.cpp engine\tensor.cpp engine\transformer.cpp engine\decoder.cpp -o nova.exe
} else {
    throw "No C++ compiler found. Install Visual Studio Build Tools (C++ workload) or MinGW-w64, then reopen PowerShell."
}
Write-Host "Build complete: .\nova.exe"
