"""DeskPilot entry point: python -m app.main (or DeskPilot.exe)."""

from __future__ import annotations

import argparse
import ctypes
import sys
import traceback
from pathlib import Path

from . import APP_NAME, APP_TAGLINE, __version__


def _parse_args(argv: list[str]) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="DeskPilot", description=f"{APP_NAME} — {APP_TAGLINE}")
    g = p.add_mutually_exclusive_group()
    g.add_argument("--voice", action="store_true", help="start the voice engine on launch")
    g.add_argument("--no-voice", action="store_true", help="do not start the voice engine on launch")
    p.add_argument("--page", choices=("control", "voice", "settings", "help"), default=None, help="page to open first")
    p.add_argument("--version", action="version", version=f"{APP_NAME} {__version__}")
    p.add_argument("--self-test", action="store_true",
                   help="check that the bundled runtime (GUI, imaging, audio, WebSocket) loads, then exit")
    return p.parse_args(argv)


def _self_test() -> int:
    """Headless packaging check: exit code 0 when every runtime piece imports and PortAudio loads."""
    import importlib
    import json
    from .config import data_dir

    checks: dict[str, str] = {}
    for name in ("PySide6.QtWidgets", "PySide6.QtGui", "numpy", "PIL.ImageGrab", "PIL.ImageDraw", "requests",
                 "websockets.sync.client", "sounddevice", "vosk"):
        try:
            importlib.import_module(name)
            checks[name] = "ok"
        except Exception as exc:  # noqa: BLE001
            checks[name] = f"FAIL: {exc}"
    try:
        import sounddevice as sd
        checks["portaudio"] = f"ok ({len(sd.query_hostapis())} host APIs)"
    except Exception as exc:  # noqa: BLE001
        checks["portaudio"] = f"FAIL: {exc}"
    try:
        from . import local_speech
        checks["local_speech"] = local_speech.self_check()
    except Exception as exc:  # noqa: BLE001
        checks["local_speech"] = f"FAIL: {exc}"
    ok = all(v.startswith("ok") for v in checks.values())
    report = {"ok": ok, "version": __version__, "frozen": bool(getattr(sys, "frozen", False)), "checks": checks}
    try:
        (Path(data_dir()) / "self_test.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    except Exception:  # noqa: BLE001
        pass
    try:
        print(json.dumps(report, indent=2))
    except Exception:  # noqa: BLE001
        pass
    return 0 if ok else 1


def _write_error_log(text: str) -> None:
    try:
        from .config import log_error

        log_error(text)
    except Exception:
        pass


def _install_excepthook() -> None:
    def hook(exc_type, exc, tb) -> None:  # noqa: ANN001
        if issubclass(exc_type, KeyboardInterrupt):
            sys.__excepthook__(exc_type, exc, tb)
            return
        text = "".join(traceback.format_exception(exc_type, exc, tb))
        _write_error_log(text)
        try:
            sys.__stderr__.write(text)
        except Exception:
            pass

    sys.excepthook = hook


def _set_app_user_model_id() -> None:
    try:
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("DeskPilot.Desktop.1")
    except Exception:
        pass


def _dark_title_bar(win) -> None:  # noqa: ANN001
    """Match the native title bar/caption to the active theme (dark or light)."""
    try:
        from .ui import theme as T
        T.style_window_frame(win)
    except Exception:
        pass


def _lock_pid(lock_path: Path) -> int | None:
    """PID recorded on the first line of a QLockFile, or None when it is unreadable."""
    try:
        first = lock_path.read_text(encoding="utf-8", errors="replace").splitlines()[0].strip()
        pid = int(first)
        return pid if pid > 0 else None
    except Exception:  # noqa: BLE001
        return None


def _pid_is_running(pid: int) -> bool:
    """True when a process with this PID exists (Windows).  Errs on the safe side: True if unsure."""
    try:
        from ctypes import wintypes
        SYNCHRONIZE = 0x00100000
        WAIT_TIMEOUT = 0x00000102
        ERROR_ACCESS_DENIED = 5
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.OpenProcess.restype = wintypes.HANDLE
        k32.OpenProcess.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
        k32.WaitForSingleObject.restype = wintypes.DWORD
        k32.WaitForSingleObject.argtypes = (wintypes.HANDLE, wintypes.DWORD)
        k32.CloseHandle.argtypes = (wintypes.HANDLE,)
        handle = k32.OpenProcess(SYNCHRONIZE, False, int(pid))
        if not handle:
            # Access denied means the process exists (e.g. elevated); anything else means it is gone.
            return ctypes.get_last_error() == ERROR_ACCESS_DENIED
        try:
            return k32.WaitForSingleObject(handle, 0) == WAIT_TIMEOUT
        finally:
            k32.CloseHandle(handle)
    except Exception:  # noqa: BLE001
        return True


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(list(sys.argv[1:] if argv is None else argv))
    if args.self_test:
        return _self_test()

    # DPI awareness must be set before QApplication exists so coordinates line up.
    from .actuator import enable_dpi_awareness
    enable_dpi_awareness()
    _set_app_user_model_id()
    _install_excepthook()

    from PySide6.QtCore import QLockFile, Qt, QTimer
    from PySide6.QtGui import QGuiApplication
    from PySide6.QtWidgets import QApplication, QMessageBox

    QGuiApplication.setHighDpiScaleFactorRoundingPolicy(Qt.HighDpiScaleFactorRoundingPolicy.PassThrough)
    app = QApplication(sys.argv[:1])
    app.setApplicationName(APP_NAME)
    # (No applicationDisplayName: Qt would append it to the window title and repeat the name.)
    app.setOrganizationName(APP_NAME)
    app.setApplicationVersion(__version__)
    app.setQuitOnLastWindowClosed(True)

    from .config import Config, data_dir
    from .ui import theme as T
    from .ui.main_window import MainWindow

    app.setWindowIcon(T.logo_icon())
    app.setFont(T.primary_font(13.0))
    saved_theme = str(Config().get("theme") or "dark")
    T.apply_theme(app, saved_theme if saved_theme in ("dark", "light") else "dark")

    # One instance at a time: two agents fighting over the mouse would be chaos.
    lock_path = Path(data_dir()) / "deskpilot.lock"
    lock = QLockFile(str(lock_path))
    # Never expire the lock by age: a running instance must keep it no matter how long it runs.
    lock.setStaleLockTime(0)
    if not lock.tryLock(150):
        # ...but Qt then also never clears a lock left behind by a crashed or killed instance,
        # which would block startup forever.  Clear it ourselves when its owner is gone.
        owner = _lock_pid(lock_path)
        if owner is not None and not _pid_is_running(owner):
            lock.removeStaleLockFile()
        if not lock.tryLock(150):
            QMessageBox.information(
                None, APP_NAME,
                "DeskPilot is already running. Look for its window in the taskbar (or press Ctrl+Alt+Q there to stop a task).",
            )
            return 0

    cfg = Config()
    autostart_voice = not args.no_voice
    if args.voice:
        autostart_voice = True
    win = MainWindow(cfg=cfg, autostart_voice=autostart_voice, enable_hotkey=True)
    if args.page:
        win.show_page(args.page)
    win.show()
    _dark_title_bar(win)
    # Re-apply after the first paint; some Windows builds ignore the first request.
    QTimer.singleShot(60, lambda: _dark_title_bar(win))

    app.aboutToQuit.connect(win.shutdown)
    code = app.exec()
    try:
        win.shutdown()
    finally:
        lock.unlock()
    return int(code)


if __name__ == "__main__":
    raise SystemExit(main())
