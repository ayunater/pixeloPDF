"""PyInstaller entry point for the console ``pixeloPDF-cli`` command."""

from src.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
