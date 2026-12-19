"""Draw the SAV Viewer icon (an original design: a data grid with a bar chart) at every size needed."""
from pathlib import Path

from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
S = 1024


def draw():
    im = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    d.rounded_rectangle([40, 40, S - 40, S - 40], radius=200, fill=(31, 79, 168, 255))
    # data grid (white sheet with header row)
    x0, y0, x1, y1 = 170, 190, 720, 760
    d.rounded_rectangle([x0, y0, x1, y1], radius=36, fill=(255, 255, 255, 255))
    d.rounded_rectangle([x0, y0, x1, y0 + 110], radius=36, fill=(214, 226, 247, 255))
    d.rectangle([x0, y0 + 70, x1, y0 + 110], fill=(214, 226, 247, 255))
    for i in range(1, 4):
        x = x0 + i * (x1 - x0) / 4
        d.line([x, y0, x, y1], fill=(170, 186, 214, 255), width=10)
    for j in range(1, 5):
        y = y0 + 110 + j * (y1 - y0 - 110) / 5
        d.line([x0, y, x1, y], fill=(170, 186, 214, 255), width=10)
    # bar chart badge
    d.rounded_rectangle([540, 520, 880, 860], radius=60, fill=(255, 170, 51, 255))
    for k, h in enumerate([130, 210, 280]):
        bx = 590 + k * 95
        d.rounded_rectangle([bx, 810 - h, bx + 62, 810], radius=14, fill=(255, 255, 255, 255))
    return im


if __name__ == "__main__":
    big = draw()
    big.resize((512, 512), Image.LANCZOS).save(HERE.parent / "savviewer" / "assets" / "icon.png")
    big.save(HERE / "icon.png")
    big.save(HERE / "icon.ico", sizes=[(16, 16), (24, 24), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)])
    print("icons written")
