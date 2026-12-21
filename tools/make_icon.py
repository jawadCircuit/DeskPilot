"""Render the DeskPilot mark to assets/icon.ico (multi-size) and assets/icon.png.

Run:  .venv\\Scripts\\python.exe tools\\make_icon.py
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PIL import Image  # noqa: E402
from PySide6.QtCore import Qt  # noqa: E402
from PySide6.QtGui import QImage  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from app.ui import theme as T  # noqa: E402

SIZES = (16, 24, 32, 48, 64, 128, 256)


def render(size: int) -> Image.Image:
    pm = T.app_icon_pixmap(size)           # dpr=1 -> exactly size x size pixels
    img = pm.toImage().convertToFormat(QImage.Format.Format_RGBA8888)
    w, h = img.width(), img.height()
    buf = bytes(img.constBits())
    return Image.frombuffer("RGBA", (w, h), buf, "raw", "RGBA", img.bytesPerLine(), 1).copy()


def main() -> int:
    app = QApplication.instance() or QApplication(sys.argv[:1])  # noqa: F841 - needed for QPainter fonts/gradients
    out = ROOT / "assets"
    out.mkdir(exist_ok=True)
    imgs = {s: render(s) for s in SIZES}
    biggest = SIZES[-1]
    png = out / "icon.png"
    ico = out / "icon.ico"
    imgs[biggest].save(png, "PNG")
    imgs[biggest].save(ico, format="ICO", sizes=[(s, s) for s in SIZES],
                       append_images=[imgs[s] for s in SIZES if s != biggest])
    print(f"wrote {png} ({png.stat().st_size} bytes) and {ico} ({ico.stat().st_size} bytes), sizes {SIZES}")
    # sanity check: Pillow can read the ICO back and sees the expected sizes
    with Image.open(ico) as im:
        print("ico sizes:", sorted(im.info.get("sizes", [])))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
