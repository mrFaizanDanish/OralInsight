"""Makes every picture of the page and of the programs from the two renders.

    python pictures.py RENDER_FOLDER

Writes the pictures into web/static and desktop, and the tooth numbers of the start page into web/static/index.html.
"""
import json
import re
import sys
from pathlib import Path

from PIL import Image, ImageChops, ImageDraw, ImageFilter

HERE = Path(__file__).resolve().parent
DESKTOP, STATIC = HERE.parent, HERE.parents[1] / "web" / "static"
CHOSEN, MISSING = "36", "46"


def gradient(size, top, bottom):
    line = Image.new("RGB", (1, size))
    for y in range(size):
        t = y / (size - 1)
        line.putpixel((0, y), tuple(round(a + (b - a) * t) for a, b in zip(top, bottom)))
    return line.resize((size, size))


def tile(tooth, size=1024):
    """The tooth on a teal tile with round corners, lit from above."""
    corner = int(size * 0.235)
    shape = Image.new("L", (size, size), 0)
    ImageDraw.Draw(shape).rounded_rectangle((0, 0, size - 1, size - 1), corner, fill=255)
    picture = gradient(size, (34, 160, 148), (4, 62, 64))
    glow = Image.new("L", (size, size), 0)
    ImageDraw.Draw(glow).ellipse((-size * 0.25, -size * 0.55, size * 0.95, size * 0.45), fill=70)
    picture = Image.composite(Image.new("RGB", (size, size), (190, 255, 246)), picture, glow.filter(ImageFilter.GaussianBlur(size * 0.12)))
    inner = Image.new("L", (size, size), 0)
    edge = int(size * 0.012)
    ImageDraw.Draw(inner).rounded_rectangle((edge, edge * 1.6, size - 1 - edge, size - 1 - edge), corner - edge, fill=255)
    rim = ImageChops.subtract(shape, inner.filter(ImageFilter.GaussianBlur(edge * 0.8))).point(lambda v: v * 0.55)
    fade = Image.linear_gradient("L").resize((size, size)).transpose(Image.Transpose.FLIP_TOP_BOTTOM)
    picture = Image.composite(Image.new("RGB", (size, size), (215, 255, 250)), picture, ImageChops.multiply(rim, fade)).convert("RGBA")
    high = int(size * 0.84)
    small = tooth.resize((round(tooth.width * high / tooth.height), high), Image.Resampling.LANCZOS)
    at = ((size - small.width) // 2, (size - high) // 2)
    shade = Image.new("L", (size, size), 0)
    shade.paste(small.getchannel("A"), (at[0] + int(size * 0.015), at[1] + int(size * 0.045)))
    shade = shade.filter(ImageFilter.GaussianBlur(size * 0.035)).point(lambda v: v * 0.50)
    picture = Image.composite(Image.new("RGBA", (size, size), (0, 26, 28, 255)), picture, shade)
    picture.alpha_composite(small, at)
    picture.putalpha(shape)
    return picture


def numbers(spots, crop, size):
    """The numbers over the teeth, drawn like the app draws them, as SVG for index.html."""
    wide = 1000
    scale = wide / (crop[2] - crop[0])
    place = {k: [(v[0] * size[0] - crop[0]) * scale, (v[1] * size[1] - crop[1]) * scale, (v[2] * size[0] - crop[0]) * scale, (v[3] * size[1] - crop[1]) * scale]
             for k, v in spots.items()}
    parts = []
    for fdi, (x1, y1, x2, y2) in place.items():
        kind = "chosen" if fdi == CHOSEN else "missing" if fdi == MISSING else ""
        text, w, h = f"{fdi}?" if fdi == MISSING else fdi, 54 if fdi == MISSING else 44, 30
        box = f'<rect class="box" x="{x1:.0f}" y="{y1:.0f}" width="{x2 - x1:.0f}" height="{y2 - y1:.0f}" rx="8"/>' if kind else ""
        x, y = (x1 + x2) / 2, y1 - (h + 2 if kind else h / 2 + 4)
        parts.append(f'<g{f" class={chr(34)}{kind}{chr(34)}" if kind else ""}>{box}<rect class="plate" x="{x - w / 2:.0f}" y="{y:.0f}" width="{w}" height="{h}" rx="6"/>'
                     f'<text x="{x:.0f}" y="{y + 21.5:.0f}">{text}</text></g>')
    return f'<svg viewBox="0 0 {wide} {(crop[3] - crop[1]) * scale:.0f}" aria-hidden="true">' + "".join(parts) + "</svg>"


def main(folder):
    tooth = Image.open(folder / "logo.png").convert("RGBA")
    tooth = tooth.crop(tooth.getchannel("A").point(lambda v: 255 if v > 8 else 0).getbbox())
    tooth.resize((round(tooth.width * 360 / tooth.height), 360), Image.Resampling.LANCZOS).save(STATIC / "tooth.webp", quality=88, method=6)
    logo = tile(tooth)
    logo.resize((192, 192), Image.Resampling.LANCZOS).save(STATIC / "logo.png", optimize=True)
    logo.resize((256, 256), Image.Resampling.LANCZOS).save(DESKTOP / "icon.png", optimize=True)
    logo.resize((256, 256), Image.Resampling.LANCZOS).save(DESKTOP / "icon.ico", sizes=[(s, s) for s in (16, 24, 32, 48, 64, 128, 256)])
    logo.resize((72, 72), Image.Resampling.LANCZOS).save(DESKTOP / "window_logo.png", optimize=True)

    arch = Image.open(folder / "arch.png").convert("RGBA")
    left, top, right, bottom = arch.getchannel("A").point(lambda v: 255 if v > 8 else 0).getbbox()
    crop = (left - 4, top - 60, right + 4, bottom + 4)
    cut = arch.crop(crop)
    cut.resize((1500, round(1500 * cut.height / cut.width)), Image.Resampling.LANCZOS).save(STATIC / "arch.webp", quality=84, method=6)
    page = STATIC / "index.html"
    drawn = numbers(json.loads((folder / "arch.json").read_text()), crop, arch.size)
    text, changed = re.subn(r"<!-- numbers -->.*?<!-- /numbers -->", lambda _: f"<!-- numbers -->{drawn}<!-- /numbers -->", page.read_text(), flags=re.S)
    if changed != 1:
        raise SystemExit("index.html has no place for the numbers")
    page.write_text(text)
    print(cut.size, *(f"{p.name} {p.stat().st_size // 1024} KB" for p in (STATIC / "tooth.webp", STATIC / "logo.png", STATIC / "arch.webp", DESKTOP / "icon.ico")))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
