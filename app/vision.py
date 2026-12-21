"""Screen capture for the vision model + a lightweight preview for the GUI."""

from __future__ import annotations

import io
from dataclasses import dataclass

from PIL import Image, ImageDraw, ImageGrab

from .actuator import get_cursor, virtual_screen_rect


@dataclass
class Capture:
    jpeg: bytes                          # downscaled JPEG (what the model sees)
    width: int                           # JPEG dimensions in pixels
    height: int
    rect: tuple[int, int, int, int]      # virtual screen (left, top, width, height) at capture time
    cursor_norm: tuple[float, float] | None = None   # cursor position on the 0-1000 grid


def capture_screen(max_width: int = 1400, quality: int = 74, mark_cursor: bool = True) -> Capture:
    """Grab the whole virtual desktop, annotate the cursor, and encode as JPEG."""
    left, top, vw, vh = virtual_screen_rect()
    img = ImageGrab.grab(all_screens=True)
    if img.mode != "RGB":
        img = img.convert("RGB")
    # Make sure the image really covers the virtual screen (some multi-monitor setups pad it).
    if img.size != (vw, vh) and img.size[0] > 0 and img.size[1] > 0:
        vw, vh = img.size
    scale = min(1.0, float(max_width) / float(vw)) if vw else 1.0
    if scale < 0.999:
        # BILINEAR is ~25% faster than LANCZOS and looks the same once encoded as JPEG.
        out = img.resize((max(1, int(round(vw * scale))), max(1, int(round(vh * scale)))), Image.BILINEAR)
    else:
        out = img.copy()

    cursor_norm: tuple[float, float] | None = None
    if mark_cursor and vw > 0 and vh > 0:
        cx, cy = get_cursor()
        lx, ly = (cx - left) * out.size[0] / vw, (cy - top) * out.size[1] / vh
        cursor_norm = (max(0.0, min(1000.0, (cx - left) * 1000.0 / vw)),
                       max(0.0, min(1000.0, (cy - top) * 1000.0 / vh)))
        if 0 <= lx < out.size[0] and 0 <= ly < out.size[1]:
            draw = ImageDraw.Draw(out)
            r = 9
            draw.ellipse((lx - r - 2, ly - r - 2, lx + r + 2, ly + r + 2), outline=(0, 0, 0), width=3)
            draw.ellipse((lx - r, ly - r, lx + r, ly + r), outline=(255, 255, 255), width=2)
            draw.line((lx - r - 7, ly, lx - r + 2, ly), fill=(0, 0, 0), width=3)
            draw.line((lx + r - 2, ly, lx + r + 7, ly), fill=(0, 0, 0), width=3)
            draw.line((lx, ly - r - 7, lx, ly - r + 2), fill=(0, 0, 0), width=3)
            draw.line((lx, ly + r - 2, lx, ly + r + 7), fill=(0, 0, 0), width=3)
            draw.line((lx - r - 6, ly, lx - r + 2, ly), fill=(255, 255, 255), width=1)
            draw.line((lx + r - 2, ly, lx + r + 6, ly), fill=(255, 255, 255), width=1)
            draw.line((lx, ly - r - 6, lx, ly - r + 2), fill=(255, 255, 255), width=1)
            draw.line((lx, ly + r - 2, lx, ly + r + 6), fill=(255, 255, 255), width=1)

    buf = io.BytesIO()
    # optimize=True only saves ~5% bytes but costs ~10-20 ms per screenshot, so leave it off.
    out.save(buf, format="JPEG", quality=int(quality))
    return Capture(jpeg=buf.getvalue(), width=out.size[0], height=out.size[1], rect=(left, top, vw, vh), cursor_norm=cursor_norm)


def norm_to_screen(nx: float, ny: float, rect: tuple[int, int, int, int]) -> tuple[float, float]:
    """Map a 0-1000 grid coordinate to absolute screen pixels."""
    left, top, vw, vh = rect
    x = left + (max(0.0, min(1000.0, float(nx))) / 1000.0) * vw
    y = top + (max(0.0, min(1000.0, float(ny))) / 1000.0) * vh
    return x, y


def screen_to_norm(x: float, y: float, rect: tuple[int, int, int, int]) -> tuple[int, int]:
    left, top, vw, vh = rect
    nx = int(round(max(0.0, min(1000.0, (x - left) * 1000.0 / max(1, vw)))))
    ny = int(round(max(0.0, min(1000.0, (y - top) * 1000.0 / max(1, vh)))))
    return nx, ny
