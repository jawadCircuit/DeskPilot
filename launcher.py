"""PyInstaller entry script for DeskPilot.exe (same entry as `python -m app.main`)."""

from app.main import main

if __name__ == "__main__":
    raise SystemExit(main())
