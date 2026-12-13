"""Langkah 1: potong tile dari setiap foto referensi.

Untuk tiap foto: cari area tile (putih di atas latar gelap), luruskan rotasinya,
lalu simpan sebagai PNG dengan latar transparan di data/tiles/<nama>.png.

Pakai:  python synth/crop_tiles.py
"""
import glob
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from classes import PHOTO_NAMES  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "Dataset mahjong")
OUT = os.path.join(ROOT, "data", "tiles")
OUT_H = 400  # tinggi tile hasil crop (px)


def read_upright(path):
    """Baca JPG dengan orientasi EXIF diterapkan."""
    data = np.fromfile(path, dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR)  # IMREAD_COLOR menerapkan EXIF


def tile_mask(img):
    """Mask biner area tile: terang dan saturasi rendah, komponen terbesar."""
    small = cv2.resize(img, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)
    otsu, _ = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    # tile putih ~200+, latar meja < 140; Otsu bisa terlalu rendah kalau
    # cahaya latar tidak rata, jadi beri batas bawah
    _, m = cv2.threshold(gray, max(otsu, 150), 255, cv2.THRESH_BINARY)
    # tutup lubang dari gambar merah/hijau/hitam di permukaan tile
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((25, 25), np.uint8))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m)
    H, W = m.shape
    best, best_area = None, 0
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        touches_border = x <= 1 or y <= 1 or x + w >= W - 1 or y + h >= H - 1
        if touches_border:  # latar terang di pinggir foto, bukan tile
            continue
        if area > best_area:
            best, best_area = i, area
    if best is None:
        raise RuntimeError("tile tidak ditemukan")
    m = (lab == best).astype(np.uint8) * 255
    # isi semua lubang di dalam kontur luar
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    filled = np.zeros_like(m)
    cv2.drawContours(filled, cnts, -1, 255, -1)
    return cv2.resize(filled, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_LINEAR)


def crop_tile(img):
    mask = tile_mask(img)
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cnt = max(cnts, key=cv2.contourArea)
    (cx, cy), (w, h), angle = cv2.minAreaRect(cnt)
    # Rotasi `angle + k*90` membuat rect sejajar sumbu; k ganjil menukar w dan h.
    # Foto diambil dengan tile kurang lebih tegak, jadi pilih rotasi terkecil
    # yang menghasilkan tile berdiri (portrait).
    cands = []
    for k in range(-3, 4):
        a = angle + k * 90
        ww, hh = (h, w) if k % 2 else (w, h)
        if hh >= ww:
            cands.append((abs(a), a, ww, hh))
    _, angle, w, h = min(cands)
    M = cv2.getRotationMatrix2D((cx, cy), angle, 1.0)
    rot = cv2.warpAffine(img, M, (img.shape[1], img.shape[0]), flags=cv2.INTER_CUBIC)
    rmask = cv2.warpAffine(mask, M, (img.shape[1], img.shape[0]), flags=cv2.INTER_LINEAR)
    pad = 4
    x0, y0 = int(cx - w / 2) - pad, int(cy - h / 2) - pad
    x1, y1 = int(cx + w / 2) + pad, int(cy + h / 2) + pad
    x0, y0 = max(x0, 0), max(y0, 0)
    tile = rot[y0:y1, x0:x1]
    alpha = rmask[y0:y1, x0:x1]
    alpha = cv2.GaussianBlur(alpha, (5, 5), 0)  # tepi halus
    rgba = np.dstack([tile, alpha])
    scale = OUT_H / rgba.shape[0]
    return cv2.resize(rgba, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)


def empty_table(img):
    """Potongan meja yang bersih dari tile dan bayangannya: pita di atas dan
    di bawah tile. Dipakai generator sebagai latar asli."""
    small = cv2.resize(img, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
    mask = cv2.resize(tile_mask(img), (small.shape[1], small.shape[0]))
    ys, xs = np.nonzero(mask)
    th = ys.max() - ys.min()
    y0 = max(ys.min() - int(0.4 * th), 0)   # sisakan jarak dari tile
    y1 = ys.max() + int(0.8 * th)           # bayangan jatuh ke bawah
    H = small.shape[0]
    bands = []
    if y0 > 0.2 * H:
        bands.append(small[:y0])
    if H - y1 > 0.2 * H:
        bands.append(small[y1:])
    return bands


def main():
    files = sorted(glob.glob(os.path.join(SRC, "*.jpg")))
    if len(files) != len(PHOTO_NAMES):
        print(f"PERINGATAN: ada {len(files)} foto, tapi PHOTO_NAMES berisi "
              f"{len(PHOTO_NAMES)} nama. Cek urutan di classes.py.")
    os.makedirs(OUT, exist_ok=True)
    bg_dir = os.path.join(ROOT, "data", "backgrounds")
    os.makedirs(bg_dir, exist_ok=True)
    for path, name in zip(files, PHOTO_NAMES):
        img = read_upright(path)
        rgba = crop_tile(img)
        out = os.path.join(OUT, f"{name}.png")
        cv2.imencode(".png", rgba)[1].tofile(out)
        for j, band in enumerate(empty_table(img)):
            cv2.imencode(".jpg", band)[1].tofile(os.path.join(bg_dir, f"meja_{name}_{j}.jpg"))
        print(f"{os.path.basename(path)} -> {name}.png  {rgba.shape[1]}x{rgba.shape[0]}")


if __name__ == "__main__":
    main()
