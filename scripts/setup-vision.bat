@echo off
REM One-time setup for the page-image retriever (ColSmol-500M + 256M).
REM Run from anywhere; the script finds the project root from its own path.
REM Downloads about 1.4 GB of weights plus about 1.3 GB of Python packages.
REM
REM PyTorch build is picked for the machine: Intel XPU when an Arc/Intel GPU
REM has driver 32.0.101.9033 or newer, NVIDIA CUDA when nvidia-smi is present,
REM otherwise CPU-only. If a GPU build installs but is not usable, it falls
REM back to CPU. Override with PIXELOPDF_VISION_TORCH=xpu^|cuda^|cpu.

setlocal EnableExtensions
cd /d "%~dp0.."

if not exist ".venv\Scripts\python.exe" (
    echo ERROR: .venv\Scripts\python.exe not found.
    echo Run this from the pixelopdf project that already has the text pipeline.
    goto fail
)

set "PY=.venv\Scripts\python.exe"

echo.
echo [1/6] Upgrading pip
"%PY%" -m pip install --upgrade pip
if errorlevel 1 goto fail

echo.
set "TORCH_PLAN=cpu"
if defined PIXELOPDF_VISION_TORCH set "TORCH_PLAN=%PIXELOPDF_VISION_TORCH%"
if not defined PIXELOPDF_VISION_TORCH (
    for /f "usebackq delims=" %%i in (`"%PY%" "scripts\detect_vision_torch.py"`) do set "TORCH_PLAN=%%i"
)
if /i not "%TORCH_PLAN%"=="xpu" if /i not "%TORCH_PLAN%"=="cuda" set "TORCH_PLAN=cpu"

echo [2/6] Installing PyTorch for %TORCH_PLAN%
call :install_torch
if errorlevel 1 goto fail

echo.
echo [3/6] Installing Sentence Transformers with image support, peft and accelerate
"%PY%" -m pip install "sentence-transformers[image]>=6.0" peft accelerate
if errorlevel 1 goto fail

echo.
echo [4/6] Downloading ColSmol weights (500M and 256M)
"%PY%" -c "from huggingface_hub import snapshot_download as d; [d(r) for r in ('vidore/ColSmolVLM-Instruct-500M-base','vidore/colSmol-500M','vidore/ColSmolVLM-Instruct-256M-base','vidore/colSmol-256M')]"
if errorlevel 1 goto fail

echo.
echo [5/6] Checking the imports
"%PY%" -c "import torch, sentence_transformers; x = bool(getattr(torch, 'xpu', None) is not None and torch.xpu.is_available()); print('torch', torch.__version__, 'xpu', x, 'cuda', torch.cuda.is_available()); print('sentence-transformers', sentence_transformers.__version__)"
if errorlevel 1 goto fail

echo.
echo [6/6] Smoke test on one real page (GPU when available, otherwise CPU)
"%PY%" "scripts\smoke_vision.py" --both
if errorlevel 1 goto fail

echo.
echo Setup complete. Model cache: %USERPROFILE%\.cache\huggingface\hub
if /i not "%~1"=="--no-pause" pause
exit /b 0

:install_torch
if /i "%TORCH_PLAN%"=="xpu" goto install_xpu
if /i "%TORCH_PLAN%"=="cuda" goto install_cuda
goto install_cpu

:install_xpu
"%PY%" -m pip install --index-url https://download.pytorch.org/whl/xpu "torch==2.16.0+xpu" "torchvision==0.29.2+xpu"
if errorlevel 1 goto cpu_fallback
"%PY%" -c "import torch, sys; x = bool(getattr(torch, 'xpu', None) is not None and torch.xpu.is_available()); sys.exit(0 if x else 1)"
if not errorlevel 1 goto install_torch_ok
echo XPU torch installed but no Intel XPU is available; falling back to CPU.
"%PY%" -m pip uninstall -y torch torchvision
goto install_cpu

:install_cuda
echo NVIDIA CUDA install is implemented but was not tested on NVIDIA hardware here.
"%PY%" -m pip install --index-url https://download.pytorch.org/whl/cu132 --extra-index-url https://pypi.org/simple torch torchvision
if errorlevel 1 goto cpu_fallback
"%PY%" -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)"
if not errorlevel 1 goto install_torch_ok
echo CUDA torch installed but CUDA is not usable on this machine; falling back to CPU.
"%PY%" -m pip uninstall -y torch torchvision
goto install_cpu

:cpu_fallback
echo GPU PyTorch install failed; trying CPU wheels.
set "TORCH_PLAN=cpu"

:install_cpu
"%PY%" -m pip install --index-url https://download.pytorch.org/whl/cpu torch torchvision
if not errorlevel 1 goto install_torch_ok
echo CPU index failed; trying the default index instead.
"%PY%" -m pip install torch torchvision
if errorlevel 1 exit /b 1

:install_torch_ok
exit /b 0

:fail
echo.
echo Setup FAILED. The message above says which step stopped.
if /i not "%~1"=="--no-pause" pause
exit /b 1
