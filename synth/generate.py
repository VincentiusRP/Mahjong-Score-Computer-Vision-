"""Langkah 2: buat dataset sintetis format YOLO dari crop tile.

Setiap gambar: 13-18 tile (tangan + kadang kong/bunga) disusun berjajar 1-2 baris
di atas latar acak, lalu diberi variasi kamera (miring, perspektif), cahaya,
bayangan, silau, blur, noise, dan kompresi JPG. Label kotak dihitung otomatis.
Sebagian gambar diputar 90/180/270 derajat, diberi benda pengecoh di latar
(slot meja, kain, tepi meja), dan ~6% tanpa tile sama sekali (contoh negatif).

Pakai:
  python synth/generate.py --n 6000            # dataset penuh
  python synth/generate.py --n 12 --out data/preview --workers 1
Hasil: <out>/images/{train,val}, <out>/labels/{train,val}, <out>/data.yaml
"""
import argparse
import glob
import os
import sys
from multiprocessing import Pool

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from classes import CLASS_ID, CLASSES, class_of  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SUITS = ["m", "s", "p"]
HONORS = ["east", "south", "west", "north", "white", "green", "red"]
MAIN_TILES = [f"{n}{s}" for s in SUITS for n in range(1, 10)] + HONORS
BONUS_TILES = [f"flower{i}" for i in range(1, 5)] + [f"season{i}" for i in range(1, 5)]

# warna punggung/badan tile (BGR) untuk simulasi ketebalan tile
SIDE_COLORS = [(205, 222, 232), (60, 140, 40), (150, 110, 30), (40, 170, 210), (190, 205, 215)]

TILES = {}   # nama -> BGRA, diisi di init_worker
BGS = []     # foto latar asli


# --------------------------------------------------------------------------- data

def imread(path, flags=cv2.IMREAD_COLOR):
    return cv2.imdecode(np.fromfile(path, dtype=np.uint8), flags)


def init_worker(tile_dir, bg_dir):
    for p in glob.glob(os.path.join(tile_dir, "*.png")):
        t = imread(p, cv2.IMREAD_UNCHANGED)
        ys, xs = np.nonzero(t[:, :, 3] > 128)  # potong rapat ke wajah tile
        TILES[os.path.splitext(os.path.basename(p))[0]] = t[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    for p in glob.glob(os.path.join(bg_dir, "*.jpg")) + glob.glob(os.path.join(bg_dir, "*.png")):
        BGS.append(imread(p))
    missing = [t for t in MAIN_TILES + BONUS_TILES if t not in TILES]
    if missing:
        raise SystemExit(f"Crop tile belum lengkap, tidak ada: {missing}. Jalankan crop_tiles.py dulu.")


# --------------------------------------------------------------------------- tangan

def sample_hand(rng):
    """Kembalikan list grup tile, mis. [['1m','2m','3m'], ['east']*3, ...]."""
    count = {t: 0 for t in MAIN_TILES}

    def take(tiles):
        if all(count[t] + tiles.count(t) <= 4 for t in set(tiles)):
            for t in tiles:
                count[t] += 1
            return True
        return False

    groups = []
    if rng.random() < 0.55:  # tangan terstruktur: 4 set + 1 pasang (kadang 7 pasang)
        if rng.random() < 0.1:
            while len(groups) < 7:
                t = MAIN_TILES[rng.integers(len(MAIN_TILES))]
                if take([t, t]):
                    groups.append([t, t])
        else:
            while len(groups) < 4:
                r = rng.random()
                if r < 0.45:
                    s, n = SUITS[rng.integers(3)], rng.integers(1, 8)
                    g = [f"{n + i}{s}" for i in range(3)]
                else:
                    t = MAIN_TILES[rng.integers(len(MAIN_TILES))]
                    g = [t] * (4 if r > 0.92 else 3)  # kadang kong
                if take(g):
                    groups.append(g)
            while True:
                t = MAIN_TILES[rng.integers(len(MAIN_TILES))]
                if take([t, t]):
                    groups.append([t, t])
                    break
    else:  # acak: 14 tile dari 136, supaya semua kelas seimbang
        pool = [t for t in MAIN_TILES for _ in range(4)]
        idx = rng.choice(len(pool), size=14, replace=False)
        hand = [pool[i] for i in idx]
        if rng.random() < 0.6:
            hand.sort(key=lambda t: MAIN_TILES.index(t))
        cuts = sorted(rng.choice(np.arange(1, 14), size=rng.integers(0, 5), replace=False))
        groups = [list(g) for g in np.split(np.array(hand, dtype=object), cuts) if len(g)]
        groups = [[str(t) for t in g] for g in groups]
    if rng.random() < 0.6:
        rng.shuffle(groups)
    if rng.random() < 0.35:  # bunga/musim
        k = rng.integers(1, 5)
        bonus = list(rng.choice(BONUS_TILES, size=k, replace=False))
        groups.insert(0 if rng.random() < 0.5 else len(groups), [str(b) for b in bonus])
    return groups


# --------------------------------------------------------------------------- render tile

def render_tile(name, h_px, rng, side):
    """Tile siap tempel: (BGRA, 4 titik sudut wajah tile dalam koordinat lokal)."""
    t = TILES[name]
    w_px = max(4, round(t.shape[1] * h_px / t.shape[0]))
    t = cv2.resize(t, (w_px, h_px), interpolation=cv2.INTER_AREA).astype(np.float32)
    t[:, :, :3] *= rng.uniform(0.88, 1.08)  # variasi terang per tile
    quad = np.array([[0, 0], [w_px, 0], [w_px, h_px], [0, h_px]], np.float32)
    if side is not None:  # ketebalan tile terlihat di bawah wajah
        sh, color = side
        sh = max(2, int(sh * h_px))
        band_a = cv2.resize(t[:, :, 3], (w_px, sh), interpolation=cv2.INTER_AREA)
        shade = np.linspace(1.0, 0.65, sh, dtype=np.float32)[:, None, None]
        band = np.dstack([np.ones((sh, w_px, 3), np.float32) * np.array(color, np.float32) * shade, band_a])
        t = np.vstack([t, band])
    # rotasi kecil, kadang tile diletakkan menyamping (90 derajat)
    ang = rng.uniform(-3, 3) + (90 if rng.random() < 0.03 else 0)
    h, w = t.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), ang, 1.0)
    cos, sin = abs(M[0, 0]), abs(M[0, 1])
    nw, nh = int(w * cos + h * sin) + 2, int(w * sin + h * cos) + 2
    M[0, 2] += nw / 2 - w / 2
    M[1, 2] += nh / 2 - h / 2
    t = cv2.warpAffine(t, M, (nw, nh), flags=cv2.INTER_LINEAR, borderValue=(0, 0, 0, 0))
    quad = cv2.transform(quad[None], M)[0]
    return np.clip(t, 0, 255), quad


# --------------------------------------------------------------------------- latar

def fractal_noise(h, w, rng, octaves=4):
    out = np.zeros((h, w), np.float32)
    amp, total = 1.0, 0.0
    for o in range(octaves):
        s = 2 ** (o + 2)
        small = rng.standard_normal((s * h // max(h, w) + 2, s * w // max(h, w) + 2)).astype(np.float32)
        out += amp * cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC)
        total += amp
        amp *= 0.5
    return out / total


def make_background(h, w, rng):
    if BGS and rng.random() < 0.4:  # potongan meja asli
        src = BGS[rng.integers(len(BGS))]
        if rng.random() < 0.5:
            src = cv2.flip(src, int(rng.integers(-1, 2)))
        return cv2.resize(src, (w, h), interpolation=cv2.INTER_LINEAR).astype(np.float32)
    hsv_choices = [
        (60, 140, 110), (105, 150, 110), (0, 0, 120), (15, 120, 120), (20, 60, 200),
        (0, 0, 40), (0, 0, 225), (175, 150, 120), (10, 150, 60),
    ]
    hh, ss, vv = hsv_choices[rng.integers(len(hsv_choices))]
    base = np.array([[[(hh + rng.integers(-6, 7)) % 180,
                       np.clip(ss + rng.integers(-30, 31), 0, 255),
                       np.clip(vv + rng.integers(-40, 41), 0, 255)]]], np.uint8)
    color = cv2.cvtColor(base, cv2.COLOR_HSV2BGR).astype(np.float32)[0, 0]
    img = np.ones((h, w, 3), np.float32) * color
    tex = fractal_noise(h, w, rng) * rng.uniform(5, 25)
    if rng.random() < 0.3:  # serat kayu
        xs = np.linspace(0, rng.uniform(20, 80), w, dtype=np.float32)[None, :]
        tex += np.sin(xs + fractal_noise(h, w, rng) * 4) * rng.uniform(8, 20)
    img += tex[:, :, None]
    img += rng.standard_normal((h, w, 1)).astype(np.float32) * rng.uniform(1, 6)  # bintik halus
    return np.clip(img, 0, 255)


def add_distractors(img, rng):
    """Benda bukan-tile di latar: lubang/slot meja, kain/baju, garis tepi meja."""
    h, w = img.shape[:2]
    for _ in range(rng.integers(1, 6)):
        kind = rng.random()
        cx, cy = rng.uniform(0, w), rng.uniform(0, h)
        if kind < 0.45:  # slot gelap persegi (seperti lubang meja otomatis)
            s = rng.uniform(0.02, 0.1) * w
            rect = ((cx, cy), (s * rng.uniform(0.6, 1.6), s * rng.uniform(0.4, 1.2)), rng.uniform(0, 180))
            box = cv2.boxPoints(rect).astype(np.int32)
            v = rng.uniform(20, 70)
            cv2.fillPoly(img, [box], (v, v * rng.uniform(0.95, 1.1), v * rng.uniform(0.95, 1.15)))
            inner = cv2.boxPoints((rect[0], (rect[1][0] * 0.5, rect[1][1] * 0.5), rect[2])).astype(np.int32)
            cv2.fillPoly(img, [inner], (v * 0.4,) * 3)
            if rng.random() < 0.5:  # bingkai garis tipis di sekitarnya
                big = cv2.boxPoints((rect[0], (rect[1][0] * 3, rect[1][1] * 2), rect[2])).astype(np.int32)
                cv2.polylines(img, [big], True, (v * 0.6,) * 3, max(1, int(w * 0.002)))
        elif kind < 0.75:  # kain / baju / kursi: poligon besar bertekstur
            pts = (np.array([cx, cy]) + rng.uniform(-0.25, 0.25, (rng.integers(4, 8), 2)) * [w, h]).astype(np.int32)
            m = np.zeros((h, w), np.float32)
            cv2.fillPoly(m, [cv2.convexHull(pts)], 1.0)
            col = np.array(rng.uniform(30, 235, 3), np.float32)
            tex = fractal_noise(h, w, rng)[:, :, None] * rng.uniform(10, 40)
            if rng.random() < 0.4:  # tulisan/logo gelap di kain
                lp = (np.array([cx, cy]) + rng.uniform(-0.05, 0.05, (4, 2)) * [w, h]).astype(np.int32)
                cv2.fillPoly(m, [cv2.convexHull(lp)], 0.3)
            img[:] = img * (1 - m[:, :, None]) + (col + tex) * m[:, :, None]
        else:  # tepi meja: pita warna lain di salah satu sisi
            band = np.zeros((h, w), np.float32)
            ang = rng.uniform(0, np.pi)
            yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
            d = (xx - cx) * np.cos(ang) + (yy - cy) * np.sin(ang)
            band[d > 0] = 1.0
            col = np.array(rng.uniform(40, 200, 3), np.float32)
            tex = fractal_noise(h, w, rng)[:, :, None] * rng.uniform(5, 20)
            img[:] = img * (1 - band[:, :, None]) + (col + tex) * band[:, :, None]
    return img


def rotate_sample(img, labels, k):
    """Putar gambar k x 90 derajat berlawanan jarum jam, beserta labelnya."""
    for _ in range(k):
        img = np.rot90(img)
        labels = [(c, y, 1 - x, bh, bw) for c, x, y, bw, bh in labels]
    return np.ascontiguousarray(img), labels


# --------------------------------------------------------------------------- komposisi

def alpha_paste(dst, src, x, y):
    h, w = src.shape[:2]
    H, W = dst.shape[:2]
    x0, y0, x1, y1 = max(x, 0), max(y, 0), min(x + w, W), min(y + h, H)
    if x0 >= x1 or y0 >= y1:
        return
    s = src[y0 - y:y1 - y, x0 - x:x1 - x]
    a = s[:, :, 3:4] / 255.0
    dst[y0:y1, x0:x1] = s[:, :, :3] * a + dst[y0:y1, x0:x1] * (1 - a)


def compose(rng, out_w, out_h):
    CW, CH = int(out_w * 1.5), int(out_h * 1.5)  # kanvas lebih besar, nanti dipotong perspektif
    canvas = make_background(CH, CW, rng)
    if rng.random() < 0.6:
        canvas = add_distractors(canvas, rng)
    negative = rng.random() < 0.06  # gambar tanpa tile sama sekali
    groups = sample_hand(rng)
    n_tiles = sum(len(g) for g in groups)

    # pembagian baris
    if n_tiles > 8 and rng.random() < 0.3:
        split = max(1, len(groups) // 2 + rng.integers(-1, 2))
        rows = [groups[:split], groups[split:]]
        rows = [r for r in rows if r]
    else:
        rows = [groups]

    side = (rng.uniform(0.08, 0.3), SIDE_COLORS[rng.integers(len(SIDE_COLORS))]) if rng.random() < 0.4 else None
    gap = rng.uniform(0.0, 0.06)
    group_gap = rng.uniform(0.15, 0.6) if rng.random() < 0.45 else gap
    widest = max(sum(len(g) for g in r) for r in rows)
    n_groups = max(len(r) for r in rows)
    units = widest * (0.77 + gap) + (n_groups - 1) * group_gap * 0.77
    h_px = int(rng.uniform(0.5, 0.85) * out_w / units)
    h_px = min(h_px, int(0.8 * out_h / (len(rows) * (1.6 + (side[0] if side else 0)))))
    h_px = max(h_px, 24)

    rendered = [[[render_tile(t, h_px, rng, side) for t in g] for g in r] for r in rows]
    row_gap = int(h_px * rng.uniform(0.2, 0.8))
    row_heights = [max(img.shape[0] for g in r for img, _ in g) for r in rendered]
    total_h = sum(row_heights) + row_gap * (len(rows) - 1)
    cy0 = CH // 2 - total_h // 2 + int(rng.uniform(-0.1, 0.1) * out_h)

    shadow = np.zeros((CH, CW), np.float32)
    sdx, sdy = int(h_px * rng.uniform(-0.12, 0.12)), int(h_px * rng.uniform(0.02, 0.15))
    placed = []  # (nama, quad global)
    y = cy0
    for r_names, r_imgs, rh in zip(rows, rendered, row_heights):
        widths = [[img.shape[1] for img, _ in g] for g in r_imgs]
        row_w = sum(sum(w) for w in widths) + gap * h_px * 0.77 * (sum(len(w) for w in widths) - len(widths)) \
            + group_gap * h_px * 0.77 * (len(widths) - 1)
        x = CW / 2 - row_w / 2 + rng.uniform(-0.08, 0.08) * out_w
        for gi, (g_names, g_imgs) in enumerate(zip(r_names, r_imgs)):
            for ti, (name, (img, quad)) in enumerate(zip(g_names, g_imgs)):
                ix, iy = int(x), int(y + (rh - img.shape[0]) + rng.uniform(-0.03, 0.03) * h_px)
                a = img[:, :, 3] / 255.0
                sx0, sy0 = ix + sdx, iy + sdy
                hh, ww = a.shape
                if 0 <= sx0 and 0 <= sy0 and sx0 + ww <= CW and sy0 + hh <= CH:
                    shadow[sy0:sy0 + hh, sx0:sx0 + ww] = np.maximum(shadow[sy0:sy0 + hh, sx0:sx0 + ww], a)
                placed.append((name, img, ix, iy, quad + np.array([ix, iy], np.float32)))
                x += img.shape[1] + (gap * h_px * 0.77 if ti < len(g_imgs) - 1 else 0)
            x += group_gap * h_px * 0.77
        y += rh + row_gap

    if negative:
        placed = []
        shadow[:] = 0
    k = int(h_px * 0.25) | 1
    shadow = cv2.GaussianBlur(shadow, (k, k), 0) * rng.uniform(0.25, 0.6)
    canvas *= (1 - shadow)[:, :, None]
    for name, img, ix, iy, _ in placed:
        alpha_paste(canvas, img, ix, iy)

    # kamera: rotasi, skala, perspektif -> potong ke ukuran output
    cx, cy = CW / 2, CH / 2
    ang = np.deg2rad(rng.uniform(-10, 10))
    sc = rng.uniform(0.95, 1.08)
    hw, hh = out_w / 2 / sc, out_h / 2 / sc
    src = np.array([[-hw, -hh], [hw, -hh], [hw, hh], [-hw, hh]], np.float32)
    R = np.array([[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]], np.float32)
    src = src @ R.T + np.array([cx, cy], np.float32)
    p = rng.uniform(0, 0.12)  # kekuatan perspektif
    src += rng.uniform(-p, p, size=(4, 2)).astype(np.float32) * np.array([out_w, out_h], np.float32)
    if rng.random() < 0.5:  # kamera condong (atas tampak lebih kecil), seperti foto dari posisi duduk
        tilt = rng.uniform(0, 0.15) * out_w
        src[0, 0] -= tilt
        src[1, 0] += tilt
    dst = np.array([[0, 0], [out_w, 0], [out_w, out_h], [0, out_h]], np.float32)
    Hm = cv2.getPerspectiveTransform(src, dst)
    out = cv2.warpPerspective(canvas, Hm, (out_w, out_h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)

    labels = []
    for name, _, _, _, quad in placed:
        q = cv2.perspectiveTransform(quad[None], Hm)[0]
        x0, y0 = q.min(0)
        x1, y1 = q.max(0)
        full = (x1 - x0) * (y1 - y0)
        cx0, cy0_, cx1, cy1 = max(x0, 0), max(y0, 0), min(x1, out_w), min(y1, out_h)
        if cx1 <= cx0 or cy1 <= cy0_ or (cx1 - cx0) * (cy1 - cy0_) < 0.6 * full:
            continue
        labels.append((CLASS_ID[class_of(name)], (cx0 + cx1) / 2 / out_w, (cy0_ + cy1) / 2 / out_h,
                       (cx1 - cx0) / out_w, (cy1 - cy0_) / out_h))
    return photometric(out, rng), labels


# --------------------------------------------------------------------------- efek foto

def photometric(img, rng):
    h, w = img.shape[:2]
    if rng.random() < 0.3:  # bayangan besar (tangan/HP menutupi cahaya)
        m = np.zeros((h, w), np.float32)
        pts = (rng.uniform(0, 1, (rng.integers(3, 7), 2)) * [w, h]).astype(np.int32)
        cv2.fillPoly(m, [cv2.convexHull(pts)], 1.0)
        k = int(min(h, w) * 0.1) | 1
        m = cv2.GaussianBlur(m, (k, k), 0)
        img *= (1 - m * rng.uniform(0.2, 0.55))[:, :, None]
    if rng.random() < 0.3:  # silau / pantulan lampu
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        cx, cy, r = rng.uniform(0, w), rng.uniform(0, h), rng.uniform(0.03, 0.2) * w
        blob = np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * r * r))
        img += (blob * rng.uniform(60, 200))[:, :, None]
    # gradasi cahaya
    g = np.linspace(rng.uniform(0.75, 1.15), rng.uniform(0.75, 1.15), w if rng.random() < 0.5 else h, dtype=np.float32)
    img *= g[None, :, None] if g.shape[0] == w else g[:, None, None]
    # kontras, terang, suhu warna, gamma
    img = img * rng.uniform(0.75, 1.25) + rng.uniform(-30, 30)
    img *= np.array([rng.uniform(0.85, 1.15), 1.0, rng.uniform(0.85, 1.15)], np.float32)
    img = np.clip(img, 0, 255)
    img = 255 * (img / 255) ** rng.uniform(0.75, 1.35)
    if rng.random() < 0.35:
        k = int(rng.choice([3, 5, 7]))
        img = cv2.GaussianBlur(img, (k, k), 0)
    elif rng.random() < 0.15:  # blur gerak
        k = int(rng.integers(5, 15))
        kern = np.zeros((k, k), np.float32)
        kern[k // 2] = 1
        kern = cv2.warpAffine(kern, cv2.getRotationMatrix2D((k / 2, k / 2), rng.uniform(0, 180), 1), (k, k))
        img = cv2.filter2D(img, -1, kern / max(kern.sum(), 1e-6))
    if rng.random() < 0.2:  # resolusi rendah
        f = rng.uniform(0.35, 0.7)
        img = cv2.resize(cv2.resize(img, None, fx=f, fy=f, interpolation=cv2.INTER_AREA), (w, h))
    if rng.random() < 0.5:
        img += rng.standard_normal(img.shape).astype(np.float32) * rng.uniform(2, 9)
    img = np.clip(img, 0, 255).astype(np.uint8)
    q = int(rng.integers(45, 96))
    return cv2.imdecode(cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, q])[1], cv2.IMREAD_COLOR)


# --------------------------------------------------------------------------- main

def make_one(job):
    i, split, out_dir, seed = job
    rng = np.random.default_rng(seed + i)
    w, h = (1280, 960) if rng.random() < 0.7 else (960, 1280)
    img, labels = compose(rng, w, h)
    # foto bisa diambil dari arah mana saja: deretan tile tegak/menyamping/terbalik
    k = int(rng.choice(4, p=[0.45, 0.22, 0.11, 0.22]))
    img, labels = rotate_sample(img, labels, k)
    stem = f"syn_{i:06d}"
    cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 92])[1].tofile(
        os.path.join(out_dir, "images", split, stem + ".jpg"))
    with open(os.path.join(out_dir, "labels", split, stem + ".txt"), "w") as f:
        for c, x, y, bw, bh in labels:
            f.write(f"{c} {x:.6f} {y:.6f} {bw:.6f} {bh:.6f}\n")
    return len(labels)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=6000, help="jumlah gambar")
    ap.add_argument("--val", type=float, default=0.1, help="porsi validasi")
    ap.add_argument("--out", default=os.path.join(ROOT, "data", "synthetic_v2"))
    ap.add_argument("--tiles", default=os.path.join(ROOT, "data", "tiles"))
    ap.add_argument("--backgrounds", default=os.path.join(ROOT, "data", "backgrounds"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    a = ap.parse_args()

    out = os.path.abspath(a.out)
    for s in ("train", "val"):
        os.makedirs(os.path.join(out, "images", s), exist_ok=True)
        os.makedirs(os.path.join(out, "labels", s), exist_ok=True)
    n_val = int(a.n * a.val)
    jobs = [(i, "val" if i < n_val else "train", out, a.seed * 10_000_000) for i in range(a.n)]

    if a.workers == 1:
        init_worker(a.tiles, a.backgrounds)
        counts = [make_one(j) for j in jobs]
    else:
        with Pool(a.workers, initializer=init_worker, initargs=(a.tiles, a.backgrounds)) as pool:
            counts = []
            for k, c in enumerate(pool.imap_unordered(make_one, jobs, chunksize=8)):
                counts.append(c)
                if (k + 1) % 500 == 0:
                    print(f"  {k + 1}/{a.n} gambar")

    with open(os.path.join(out, "data.yaml"), "w", encoding="utf-8") as f:
        f.write(f"path: {out.replace(os.sep, '/')}\ntrain: images/train\nval: images/val\nnames:\n")
        for i, name in enumerate(CLASSES):
            f.write(f"  {i}: {name}\n")
    print(f"Selesai: {a.n} gambar ({n_val} val), rata-rata {np.mean(counts):.1f} tile/gambar -> {out}")


if __name__ == "__main__":
    main()
