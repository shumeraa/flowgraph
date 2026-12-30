"""Drawing helpers for the README figures. PHOTOS=False draws masks on a plain background, so no dataset image is shown."""
import json, sys
from pathlib import Path
import cv2, numpy as np
from PIL import Image, ImageDraw, ImageFont
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT / "src"))
from sn_common import H, SN, W, frames_of, gt, rgb

cv2.setNumThreads(1)
PHOTOS = True; S = 2                                    # S: drawing scale
INK, MUTE, LINE, PAPER = (28, 32, 38), (105, 112, 122), (205, 210, 217), (247, 248, 250)
OK, BAD, NEW = (0, 135, 110), (205, 55, 60), (35, 105, 215)
PAL = [(230, 120, 30), (0, 140, 130), (120, 80, 210), (200, 45, 140), (30, 125, 210), (110, 150, 30), (215, 55, 55), (150, 105, 60), (20, 100, 70), (75, 90, 170), (190, 150, 0), (90, 90, 90)]
FD = Path("/usr/share/fonts/dejavu")


def font(px, bold=False): return ImageFont.truetype(str(FD / ("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf")), px)
def unpack(m): return np.unpackbits(m, axis=-1)[..., :H * W].astype(bool).reshape(m.shape[:-1] + (H, W))
def big(m): return cv2.GaussianBlur(cv2.resize(m.astype(np.float32), None, fx=S, fy=S, interpolation=cv2.INTER_LINEAR), (0, 0), 1.6) > 0.5
def contours(m, t=60): return [c for c in cv2.findContours(big(m).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0] if cv2.contourArea(c) > t * S]


def base(s, f):
    """photo, or a plain panel with the outlines of the scene's ground-truth objects in light grey for orientation"""
    if PHOTOS: return (np.array(rgb(s, f).resize((W * S, H * S), Image.LANCZOS)) * 0.85 + 38).clip(0, 255).astype(np.uint8)
    x = np.full((H * S, W * S, 3), PAPER, np.uint8); ins, info = gt(s, f)
    for g, (_, a) in info.items():
        if a > 300: cv2.drawContours(x, contours(ins == g), -1, LINE, 2, cv2.LINE_AA)
    return x


def paint(x, m, c, a=0.55, width=5, filled=True):
    b = big(m)
    if filled: x[b] = (x[b] * (1 - a) + np.array(c) * a).astype(np.uint8)
    cv2.drawContours(x, contours(m), -1, c, width, cv2.LINE_AA); return x


def dashed(x, m, c, width=5, on=16, off=12):
    for k in contours(m):
        p = k[:, 0].astype(float); p = np.vstack([p, p[:1]]); d = np.r_[0, np.cumsum(np.hypot(*np.diff(p, axis=0).T))]
        for t in np.arange(0, d[-1], on + off):
            q = np.arange(t, min(t + on, d[-1]), 2); pts = np.stack([np.interp(q, d, p[:, 0]), np.interp(q, d, p[:, 1])], 1).round().astype(np.int32)
            cv2.polylines(x, [pts], False, c, width, cv2.LINE_AA)
    return x


def centre(m):
    d = cv2.distanceTransform(np.pad(m.astype(np.uint8), 1), cv2.DIST_L2, 5)[1:-1, 1:-1]; y, x = np.unravel_index(d.argmax(), d.shape); return x * S, y * S


def tags(x, items, size=34):
    """items: (centre xy, text, colour); labels are pushed apart so that they do not overlap"""
    im = Image.fromarray(x); d = ImageDraw.Draw(im); F = font(size, True); used = []
    for (cx, cy), t, c in sorted(items, key=lambda i: i[0][1]):
        l, u, r, b = d.textbbox((0, 0), t, font=F); w, h = r - l + 20, size + 14; X = min(max(6, cx - w / 2), im.width - w - 6); Y0 = min(max(6, cy - h / 2), im.height - h - 6)
        for dy in [k * v for v in range(0, 500, 8) for k in (1, -1)]:
            Y = Y0 + dy
            if 4 <= Y <= im.height - h - 4 and not any(X < q[2] + 3 and X + w > q[0] - 3 and Y < q[3] + 3 and Y + h > q[1] - 3 for q in used): break
        used.append((X, Y, X + w, Y + h)); d.rounded_rectangle(used[-1], 8, fill=c, outline=(255, 255, 255), width=2); d.text((X + 10 - l, Y + h / 2), t, font=F, fill=(255, 255, 255), anchor="lm")
    return im


def grid(rows, path, width=1800, gap=28, head=46, size=30, bands=None):
    """rows of (title, colour, image); titles above the panels (a second title line gets the colour). bands: one heading per row; they also draw an arrow between the panels"""
    n = max(map(len, rows)); gap = 84 if bands else gap; w = (width - gap * (n - 1)) // n; hs = w * H // W; out = []; top = 74 if bands else 0
    for q, r in enumerate(rows):
        y = Image.new("RGB", (width, top + head + hs), (255, 255, 255)); d = ImageDraw.Draw(y); y0 = top + head
        if bands: d.rounded_rectangle((0, 0, width - 1, top - 16), 10, fill=INK); d.text((20, (top - 16) / 2), bands[q], font=font(32, True), fill=(255, 255, 255), anchor="lm")
        for k, (t, c, im) in enumerate(r):
            x = k * (w + gap); [d.text((x, top + 4 + q * (size + 10)), l, font=font(size, True), fill=c if q or "\n" not in t else INK) for q, l in enumerate(t.split("\n"))]; y.paste(im.resize((w, hs), Image.LANCZOS), (x, y0)); d.rectangle((x, y0, x + w - 1, y0 + hs - 1), outline=LINE, width=2)
            if bands and k: m = y0 + hs // 2; d.line((x - gap + 10, m, x - 32, m), fill=INK, width=12); d.polygon([(x - 38, m - 26), (x - 8, m), (x - 38, m + 26)], fill=INK)
        out.append(y)
    gy = 36 if bands else 28; z = Image.new("RGB", (width, sum(o.height for o in out) + gy * (len(out) - 1)), (255, 255, 255)); y = 0
    for o in out: z.paste(o, (0, y)); y += o.height + gy
    z.save(path, quality=90); print(path, z.size, Path(path).stat().st_size // 1024, "KB")
