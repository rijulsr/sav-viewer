"""Draw the macOS disk-image background: an arrow from the app to Applications, plus first-start help.
Writes dmg_background.png (600x400) and dmg_background@2x.png next to this file."""
from pathlib import Path

import matplotlib
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
FONTS = Path(matplotlib.get_data_path()) / "fonts" / "ttf"   # DejaVu, freely licensed


def draw(scale):
    W, H = 600 * scale, 400 * scale
    im = Image.new("RGB", (W, H), (247, 249, 253))
    d = ImageDraw.Draw(im)
    bold = ImageFont.truetype(str(FONTS / "DejaVuSans-Bold.ttf"), 20 * scale)
    reg = ImageFont.truetype(str(FONTS / "DejaVuSans.ttf"), 12 * scale)
    small = ImageFont.truetype(str(FONTS / "DejaVuSans.ttf"), 11 * scale)
    blue, grey = (31, 79, 168), (95, 99, 104)

    def centred(y, text, font, fill):
        w = d.textlength(text, font=font)
        d.text(((W - w) / 2, y * scale), text, font=font, fill=fill)

    centred(28, "Drag SAV Viewer onto Applications", bold, blue)
    centred(58, "to install it. Then open it from Launchpad or the Applications folder.", reg, grey)
    # arrow between the two icons (icon centres at x=150 and x=450, y=190)
    y = 190 * scale
    d.line([(235 * scale, y), (355 * scale, y)], fill=blue, width=6 * scale)
    d.polygon([(372 * scale, y), (350 * scale, y - 14 * scale), (350 * scale, y + 14 * scale)], fill=blue)
    # first-start help box
    d.rounded_rectangle([40 * scale, 300 * scale, 560 * scale, 372 * scale], radius=10 * scale,
                        fill=(255, 255, 255), outline=(201, 214, 240), width=scale)
    lines = ["First start: if macOS says it cannot check the app for malicious software,",
             "open System Settings > Privacy & Security, scroll down and click Open Anyway.",
             "You only need to do this once."]
    for i, t in enumerate(lines):
        centred(310 + 18 * i, t, small, grey)
    return im


if __name__ == "__main__":
    draw(1).save(HERE / "dmg_background.png", dpi=(72, 72))
    draw(2).save(HERE / "dmg_background@2x.png", dpi=(144, 144))
    print("written")
