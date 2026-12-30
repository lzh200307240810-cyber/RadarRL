@echo off
setlocal
cd /d "%~dp0.." || exit /b 1
if exist ".vscode\build.local.cmd" call ".vscode\build.local.cmd"
if not "%~1"=="" set "SIM_PYTHON=%~1"
if not defined SIM_PYTHON for %%P in (python.exe) do set "SIM_PYTHON=%%~$PATH:P"
if not defined SIM_PYTHON (
    echo Activate Python 3.10+ or set SIM_PYTHON to python.exe. 1>&2
    exit /b 1
)

set "VSWHERE=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"
set "VS_ROOT="
for /f "usebackq tokens=*" %%V in (`"%VSWHERE%" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do set "VS_ROOT=%%V"
if not defined VS_ROOT (
    echo Install Visual Studio Build Tools with Desktop development with C++. 1>&2
    exit /b 1
)
set "VC_ARGS="
if defined SIM_MSVC_VERSION set "VC_ARGS=-vcvars_ver=%SIM_MSVC_VERSION%"
call "%VS_ROOT%\VC\Auxiliary\Build\vcvars64.bat" %VC_ARGS% || exit /b 1
chcp 65001 >nul
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Debug -DCMAKE_CXX_COMPILER=cl ^
    -DSIM_BUILD_PYTHON=ON "-DPython_EXECUTABLE:FILEPATH=%SIM_PYTHON%" || exit /b 1
cmake --build build
exit /b %errorlevel%
