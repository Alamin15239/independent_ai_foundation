$ErrorActionPreference = "Stop"
Set-Location (Join-Path $PSScriptRoot "..")
New-Item -ItemType Directory -Force -Path tests | Out-Null
if (Get-Command cl.exe -ErrorAction SilentlyContinue) {
    cl.exe /nologo /std:c++17 /O2 /EHsc /W4 /D_CRT_SECURE_NO_WARNINGS tests\nova_tests.cpp engine\tensor.cpp engine\transformer.cpp engine\decoder.cpp /Fe:tests\nova_tests.exe
    cl.exe /nologo /std:c++17 /O2 /EHsc /W4 /D_CRT_SECURE_NO_WARNINGS tests\tensor_tests.cpp engine\tensor.cpp engine\transformer.cpp engine\decoder.cpp /Fe:tests\tensor_tests.exe
    cl.exe /nologo /std:c++17 /O2 /EHsc /W4 /D_CRT_SECURE_NO_WARNINGS tests\transformer_tests.cpp engine\tensor.cpp engine\transformer.cpp engine\decoder.cpp /Fe:tests\transformer_tests.exe
    cl.exe /nologo /std:c++17 /O2 /EHsc /W4 /D_CRT_SECURE_NO_WARNINGS tests\decoder_tests.cpp engine\tensor.cpp engine\transformer.cpp engine\decoder.cpp /Fe:tests\decoder_tests.exe
} elseif (Get-Command g++.exe -ErrorAction SilentlyContinue) {
    g++.exe -std=c++17 -O2 -Wall -Wextra -pedantic tests\nova_tests.cpp engine\tensor.cpp engine\transformer.cpp engine\decoder.cpp -o tests\nova_tests.exe
    g++.exe -std=c++17 -O2 -Wall -Wextra -pedantic tests\tensor_tests.cpp engine\tensor.cpp engine\transformer.cpp engine\decoder.cpp -o tests\tensor_tests.exe
    g++.exe -std=c++17 -O2 -Wall -Wextra -pedantic tests\transformer_tests.cpp engine\tensor.cpp engine\transformer.cpp engine\decoder.cpp -o tests\transformer_tests.exe
    g++.exe -std=c++17 -O2 -Wall -Wextra -pedantic tests\decoder_tests.cpp engine\tensor.cpp engine\transformer.cpp engine\decoder.cpp -o tests\decoder_tests.exe
} else {
    throw "No C++ compiler found."
}
& .\tests\nova_tests.exe
if ($LASTEXITCODE -ne 0) { throw "Tests failed with exit code $LASTEXITCODE" }
& .\tests\tensor_tests.exe
if ($LASTEXITCODE -ne 0) { throw "Tensor tests failed with exit code $LASTEXITCODE" }
& .\tests\transformer_tests.exe
if ($LASTEXITCODE -ne 0) { throw "Transformer tests failed with exit code $LASTEXITCODE" }
& .\tests\decoder_tests.exe
if ($LASTEXITCODE -ne 0) { throw "Decoder tests failed with exit code $LASTEXITCODE" }
[System.IO.File]::Delete((Join-Path (Get-Location) 'tests\nova_tests.exe'))
[System.IO.File]::Delete((Join-Path (Get-Location) 'tests\tensor_tests.exe'))
[System.IO.File]::Delete((Join-Path (Get-Location) 'tests\transformer_tests.exe'))
[System.IO.File]::Delete((Join-Path (Get-Location) 'tests\decoder_tests.exe'))
