"""Regenerate pre-Android-8 launcher icons. Requires Pillow."""
from pathlib import Path
from PIL import Image, ImageDraw

RES = Path(__file__).resolve().parents[1] / "app/src/main/res"
SIZES = {"mdpi": 48, "hdpi": 72, "xhdpi": 96, "xxhdpi": 144, "xxxhdpi": 192}

for density, size in SIZES.items():
    scale = 4
    canvas = Image.new("RGBA", (size * scale, size * scale), (11, 23, 32, 255))
    draw = ImageDraw.Draw(canvas)
    unit = size * scale / 108

    def circle(x, y, radius, fill=None, outline=None, width=1):
        draw.ellipse(tuple(round(v * unit) for v in
                           (x-radius, y-radius, x+radius, y+radius)),
                     fill=fill, outline=outline, width=max(1, round(width * unit)))

    mint = (99, 230, 190, 255)
    circle(54, 54, 29, outline=mint, width=2.5)
    circle(54, 54, 23, outline=mint, width=1.5)
    circle(49, 54, 12, fill=mint)
    circle(69, 48, 3, fill=mint)
    circle(64, 67.5, 2.5, fill=mint)
    canvas = canvas.resize((size, size), Image.Resampling.LANCZOS)
    folder = RES / ("mipmap-" + density)
    folder.mkdir(exist_ok=True)
    for name in ("ic_launcher.webp", "ic_launcher_round.webp"):
        canvas.save(folder / name, "WEBP", lossless=True)
