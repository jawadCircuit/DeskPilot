"""Build dist\\DeskPilot.exe (single-file, windowed) with PyInstaller.

Run from the project root with the project venv:
    .venv\\Scripts\\python.exe tools\\build_exe.py

Steps: regenerate the icon -> run PyInstaller with the Qt modules DeskPilot never uses excluded.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# Qt submodules the app does not use. Leaving them out keeps the single exe much smaller.
EXCLUDED_QT = (
    "QtWebEngineCore", "QtWebEngineQuick", "QtWebEngineWidgets", "QtWebChannel", "QtWebSockets", "QtWebView",
    "QtQml", "QtQuick", "QtQuick3D", "QtQuickWidgets", "QtQuickControls2", "QtQuickTest",
    "QtMultimedia", "QtMultimediaWidgets", "QtPdf", "QtPdfWidgets", "QtPdfQuick",
    "QtCharts", "QtDataVisualization", "QtGraphs", "QtSql", "QtTest", "QtDesigner", "QtUiTools",
    "QtBluetooth", "QtNfc", "QtPositioning", "QtLocation", "QtSensors", "QtSerialPort", "QtSerialBus",
    "QtScxml", "QtStateMachine", "QtHelp", "Qt3DCore", "Qt3DRender", "Qt3DInput", "Qt3DLogic",
    "Qt3DAnimation", "Qt3DExtras", "QtSpatialAudio", "QtTextToSpeech", "QtRemoteObjects", "QtHttpServer",
    "QtOpenGL", "QtOpenGLWidgets", "QtPrintSupport", "QtXml", "QtNetworkAuth", "QtConcurrent", "QtDBus",
    "QtCanvasPainter", "QtLottie",
)
EXCLUDED_OTHER = ("tkinter", "_tkinter", "PIL.ImageTk", "PIL.ImageQt", "PIL.ImageShow")


def main() -> int:
    icon = ROOT / "assets" / "icon.ico"
    version_file = ROOT / "packaging" / "version_info.txt"
    if not icon.exists():
        subprocess.run([sys.executable, str(ROOT / "tools" / "make_icon.py")], check=True, cwd=ROOT)

    dist = ROOT / "dist"
    work = ROOT / "build" / "work"
    spec_dir = ROOT / "build"
    cmd = [
        sys.executable, "-m", "PyInstaller", "--noconfirm", "--clean",
        "--onefile", "--windowed", "--name", "DeskPilot",
        "--icon", str(icon), "--version-file", str(version_file),
        "--distpath", str(dist), "--workpath", str(work), "--specpath", str(spec_dir),
    ]
    for mod in EXCLUDED_QT:
        cmd += ["--exclude-module", f"PySide6.{mod}"]
    for mod in EXCLUDED_OTHER:
        cmd += ["--exclude-module", mod]
    # Local voice: bundle the Vosk package with its native libvosk.dll and cffi bindings
    # (there is no built-in PyInstaller hook for it). The 40 MB recognition model itself is
    # downloaded once on first use, not shipped in the exe.
    cmd += ["--collect-all", "vosk"]
    cmd.append(str(ROOT / "launcher.py"))
    print("Running:", " ".join(cmd[:12]), "...")
    rc = subprocess.run(cmd, cwd=ROOT).returncode
    if rc != 0:
        return rc

    # The work directory is only intermediate build output.
    shutil.rmtree(work, ignore_errors=True)
    exe = dist / "DeskPilot.exe"
    if not exe.exists():
        print("PyInstaller finished but dist\\DeskPilot.exe was not produced.")
        return 1
    print(f"Built {exe} ({exe.stat().st_size / (1024 * 1024):.1f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
