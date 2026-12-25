# -*- mode: python ; coding: utf-8 -*-

# PyInstaller spec for the desktop app. `pyinstaller pixelopdf.spec` (or
# build-installer.bat) produces dist\pixeloPDF\pixeloPDF.exe plus its
# dependencies. onedir, not onefile: unpacking the corpus and the Python runtime
# on every launch costs seconds, and the installer can carry a folder as easily
# as a single file.
#
# The bundle is the base app only: PDF parsing/rendering, chunking, text
# embeddings (over a local OpenAI-compatible server), retrieval, the answer
# call and the WebView2 window, all on the PyInstaller-bundled Python. The
# page-image encoder's PyTorch stack and ColSmol weights are user-managed and
# are deliberately NOT collected here; src/vision_worker.py ships as data and
# runs under the interpreter chosen in Settings.

import os
import sys

from PyInstaller.utils.hooks import collect_data_files

SPEC_ROOT = os.path.abspath(SPECPATH)
if SPEC_ROOT not in sys.path:
    sys.path.insert(0, SPEC_ROOT)

from src.packaging import bundled_datas, check_base_bundle

# Refuse to build a base package missing its own inputs (built web/dist,
# VERSION, data manifest, standalone vision worker data script).
check_base_bundle(SPEC_ROOT)

# web/dist, VERSION, data files, the redistributable PDFs, their seed chunks
# and text vectors, plus src/vision_worker.py as data. Non-redistributable PDFs
# (OSTEP, marked "bundle": false in data/sources.json), uploads, page cache,
# Hugging Face weights and index/visual vectors stay out.
datas = bundled_datas(SPEC_ROOT)
datas += collect_data_files("webview")

# The window only needs pywebview's EdgeChromium backend. No torch /
# transformers hidden imports, metadata or native torchvision/XPU runtime files
# belong in the base app: those come from the user's own vision Python.
hiddenimports = [
    "clr",
    "webview.platforms.edgechromium",
]

# Keep static analysis from pulling any user-managed vision stack even when
# the build Python (for example the project's .venv) has it installed. The
# worker is data and never analyzed, so these exclusions do not affect it.
excludes = [
    "tkinter",
    "PySide6",
    "shiboken6",
    "torch",
    "torchvision",
    "torchaudio",
    "torchtext",
    "torch_xla",
    "torchao",
    "triton",
    "triton.language",
    "transformers",
    "sentence_transformers",
    "sentencepiece",
    "tokenizers",
    "safetensors",
    "huggingface_hub",
    "peft",
    "accelerate",
    "kernels",
    "deepspeed",
    "bitsandbytes",
    "datasets",
    "timm",
    "onnxruntime",
    "tensorflow",
    "keras",
    "jax",
    "flax",
    "pandas",
    "matplotlib",
    "IPython",
    "pytest",
    "wandb",
    "scikit-learn",
    "scipy",
]

a = Analysis(
    ["desktop.py"],
    pathex=[],
    binaries=[],
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=excludes,
    noarchive=False,
    optimize=0,
)
pyz = PYZ(a.pure)

# Console CLI entry (`pixeloPDF-cli.exe`) sharing the same collected libraries.
# `pixeloPDF.cmd` calls it, so `pixeloPDF rebuild-text --force` and
# `pixeloPDF rebuild-visual --force` work from any directory even though the
# desktop exe is windowed and cannot print to a terminal.
a_cli = Analysis(
    ["cli_entry.py"],
    pathex=[],
    binaries=[],
    datas=[],
    hiddenimports=[],
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=excludes,
    noarchive=False,
    optimize=0,
)
cli_pyz = PYZ(a_cli.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="pixeloPDF",
    icon="assets/pixelopdf.ico",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)
cli_exe = EXE(
    cli_pyz,
    a_cli.scripts,
    [],
    exclude_binaries=True,
    name="pixeloPDF-cli",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=True,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)
coll = COLLECT(
    exe,
    cli_exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name="pixeloPDF",
)
