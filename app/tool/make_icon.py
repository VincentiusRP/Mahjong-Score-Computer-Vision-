"""Gambar ikon aplikasi: ubin 中 di depan ubin 發, di atas latar hijau meja.

Pakai:  python app\\tool\\make_icon.py
Hasil:  app/assets/icon/icon.png      (ikon penuh 1024, untuk Android lama)
        app/assets/icon/icon_fg.png   (latar depan adaptive icon, transparan)
        app/assets/icon/icon_bg.png   (latar belakang adaptive icon)
"""
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter, ImageFont

OUT = Path(__file__).resolve().parent.parent / "assets" / "icon"
S = 4  # supersampling
N = 1024
FONT = "C:/Windows/Fonts/msjhbd.ttc"  # Microsoft JhengHei Bold (aksara tradisional, seperti di HK)

FELT_IN, FELT_OUT = (40, 132, 96), (16, 74, 52)
IVORY, IVORY_SHADE = (252, 248, 236), (232, 224, 204)
BACK, BACK_DARK = (52, 170, 122), (28, 112, 80)
RED, GREEN = (200, 22, 42), (22, 122, 70)


def background(n):
    """Gradasi radial hijau meja."""
    img = Image.new("RGB", (n, n))
    px = img.load()
    c = n / 2
    for y in range(n):
        for x in range(n):
            t = min(1.0, (((x - c) ** 2 + (y - c * 0.85) ** 2) ** 0.5) / (n * 0.72))
            px[x, y] = tuple(round(a + (b - a) * t) for a, b in zip(FELT_IN, FELT_OUT))
    return img


def tile(w, h, char, color):
    """Satu ubin berdiri: badan hijau (tebal) + muka gading dengan aksara."""
    depth = int(h * 0.09)
    r = int(w * 0.16)
    img = Image.new("RGBA", (w, h + depth), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    # badan / punggung ubin
    d.rounded_rectangle((0, depth, w - 1, h + depth - 1), r, fill=BACK_DARK)
    d.rounded_rectangle((0, int(depth * 0.55), w - 1, h + int(depth * 0.55) - 1), r, fill=BACK)
    # muka: gradasi gading tipis
    face = Image.new("RGBA", (w, h))
    fp = face.load()
    for y in range(h):
        t = y / h
        col = tuple(round(a + (b - a) * t * 0.8) for a, b in zip(IVORY, IVORY_SHADE))
        for x in range(w):
            fp[x, y] = col + (255,)
    mask = Image.new("L", (w, h), 0)
    ImageDraw.Draw(mask).rounded_rectangle((0, 0, w - 1, h - 1), r, fill=255)
    img.paste(face, (0, 0), mask)
    # garis dalam halus
    inset = int(w * 0.07)
    d.rounded_rectangle((inset, inset, w - 1 - inset, h - 1 - inset), int(r * 0.6),
                        outline=(214, 204, 180), width=max(2, w // 90))
    # aksara
    font = ImageFont.truetype(FONT, int(h * 0.62))
    box = d.textbbox((0, 0), char, font=font)
    tx = (w - (box[2] - box[0])) / 2 - box[0]
    ty = (h - (box[3] - box[1])) / 2 - box[1]
    d.text((tx, ty), char, font=font, fill=color, stroke_width=max(1, h // 110), stroke_fill=color)
    return img


def shadow(layer, blur, offset, alpha=110):
    a = layer.split()[3].point(lambda v: v * alpha // 255)
    sh = Image.new("RGBA", layer.size, (0, 0, 0, 0))
    sh.putalpha(a)
    sh = sh.filter(ImageFilter.GaussianBlur(blur))
    out = Image.new("RGBA", layer.size, (0, 0, 0, 0))
    out.paste(sh, offset, sh)
    return out


def foreground(n, scale):
    """Dua ubin di tengah kanvas n x n; [scale] = tinggi ubin relatif kanvas."""
    canvas = Image.new("RGBA", (n, n), (0, 0, 0, 0))
    th = int(n * scale)
    tw = int(th * 0.76)
    back = tile(tw, th, "發", GREEN).rotate(14, resample=Image.BICUBIC, expand=True)
    front = tile(tw, th, "中", RED).rotate(-7, resample=Image.BICUBIC, expand=True)
    layer = Image.new("RGBA", (n, n), (0, 0, 0, 0))
    cx, cy = n // 2, n // 2
    layer.alpha_composite(back, (cx - back.width // 2 + int(tw * 0.30), cy - back.height // 2 - int(th * 0.08)))
    layer.alpha_composite(front, (cx - front.width // 2 - int(tw * 0.18), cy - front.height // 2 + int(th * 0.05)))
    canvas.alpha_composite(shadow(layer, n // 60, (n // 90, n // 45)))
    canvas.alpha_composite(layer)
    return canvas


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    big = N * S
    bg = background(N).resize((big, big), Image.BICUBIC)
    # ikon penuh: ubin lebih besar (dipotong lingkaran/kotak oleh launcher lama)
    full = bg.convert("RGBA")
    full.alpha_composite(foreground(big, 0.50))
    full.resize((N, N), Image.LANCZOS).convert("RGB").save(OUT / "icon.png")
    # adaptive: isi harus di zona aman (66% tengah), jadi ubin lebih kecil
    foreground(big, 0.40).resize((N, N), Image.LANCZOS).save(OUT / "icon_fg.png")
    background(N).save(OUT / "icon_bg.png")
    # pratinjau: bentuk lingkaran seperti di launcher Samsung
    prev = bg.convert("RGBA")
    prev.alpha_composite(foreground(big, 0.40))
    prev = prev.resize((N, N), Image.LANCZOS)
    m = Image.new("L", (N, N), 0)
    ImageDraw.Draw(m).ellipse((N * 0.06, N * 0.06, N * 0.94, N * 0.94), fill=255)
    sheet = Image.new("RGB", (N * 2, N), (245, 245, 245))
    sheet.paste(full.resize((N, N), Image.LANCZOS).convert("RGB"), (0, 0))
    sheet.paste(prev, (N, 0), m)
    sheet.resize((N, N // 2), Image.LANCZOS).save(OUT.parent.parent / "build" / "icon_preview.png")


if __name__ == "__main__":
    main()
