"""Dataset classifier tile: crop persegi tiap tile dari gambar sintetis deteksi (1280x960).

Tahap 2 pipeline: YOLO mencari kotak di 640 px, lalu tiap tile di-crop dari foto resolusi penuh
dan diklasifikasi ulang (detail angka 二/三 hilang di 640 px).

Crop = persegi berpusat di kotak, sisi = sisi terpanjang kotak x CROP_PAD (sama dengan crop_square()
yang dipakai saat inferensi), dengan jitter kecil saat train supaya tahan kotak detektor yang meleset.

Pakai:  .venv\\Scripts\\python synth\\make_crops.py [--src data/synthetic_v2] [--out data/crops] [--size 128]
Hasil: <out>/{train,val}/<kelas>/*.jpg  (format ImageFolder untuk YOLO classify)
"""
import argparse
import glob
import os
import sys
from multiprocessing import Pool

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from classes import CLASSES  # noqa: E402

CROP_PAD = 1.15


def crop_square(img, cx, cy, side, size):
    """Crop persegi (piksel) berpusat di (cx, cy); tepi gambar diisi replikasi."""
    h, w = img.shape[:2]
    half = side / 2
    M = np.array([[size / side, 0, -(cx - half) * size / side],
                  [0, size / side, -(cy - half) * size / side]], np.float32)
    return cv2.warpAffine(img, M, (size, size), flags=cv2.INTER_AREA if side > size else cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_REPLICATE)


def work(job):
    img_path, split, out, size, seed = job
    rng = np.random.default_rng(seed)
    lbl = img_path.replace(os.sep + "images" + os.sep, os.sep + "labels" + os.sep)[:-4] + ".txt"
    if not os.path.exists(lbl):
        return 0
    rows = [l.split() for l in open(lbl) if l.strip()]
    if not rows:
        return 0
    img = cv2.imdecode(np.fromfile(img_path, np.uint8), cv2.IMREAD_COLOR)
    H, W = img.shape[:2]
    stem = os.path.splitext(os.path.basename(img_path))[0]
    n = 0
    for k, r in enumerate(rows):
        c = int(r[0])
        cx, cy, bw, bh = float(r[1]) * W, float(r[2]) * H, float(r[3]) * W, float(r[4]) * H
        if min(bw, bh) < 12:
            continue
        side = max(bw, bh) * CROP_PAD
        if split == "train":  # kotak detektor tidak pernah pas
            cx += rng.uniform(-0.06, 0.06) * bw
            cy += rng.uniform(-0.06, 0.06) * bh
            side *= rng.uniform(0.92, 1.12)
        crop = crop_square(img, cx, cy, side, size)
        d = os.path.join(out, split, CLASSES[c])
        cv2.imencode(".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, 92])[1].tofile(os.path.join(d, f"{stem}_{k:02d}.jpg"))
        n += 1
    return n


def main():
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=os.path.join(root, "data", "synthetic_v2"))
    ap.add_argument("--out", default=os.path.join(root, "data", "crops"))
    ap.add_argument("--size", type=int, default=128)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    a = ap.parse_args()
    jobs = []
    for split in ("train", "val"):
        for c in CLASSES:
            os.makedirs(os.path.join(a.out, split, c), exist_ok=True)
        for i, p in enumerate(sorted(glob.glob(os.path.join(a.src, "images", split, "*.jpg")))):
            jobs.append((p, split, a.out, a.size, i))
    with Pool(a.workers) as pool:
        total = sum(pool.imap_unordered(work, jobs, chunksize=32))
    print(f"Selesai: {total} crop -> {a.out}")


if __name__ == "__main__":
    main()
