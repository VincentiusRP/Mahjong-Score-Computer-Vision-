"""Strip deretan ubin sintetis untuk melatih classifier classical (HOG/SIFT/ORB + SVM).

Meniru keluaran classic.detect.row_strip(): deretan ubin yang sudah diluruskan jadi strip mendatar
setinggi STRIP_H px. Karena dibuat sendiri, posisi tiap sela antar ubin diketahui pasti, jadi dari
satu strip kita dapat:
  - crop ubin yang benar (label = kelas ubin), dan
  - crop "bukan ubin" (kelas `junk`): jendela yang meleset setengah ubin, terlalu sempit,
    atau mencakup dua ubin. Kelas ini dipakai dynamic programming di detect.py untuk memilih
    potongan deretan yang paling masuk akal.

Variasi: ukuran ubin mengecil/membesar sepanjang deretan (perspektif), ketebalan ubin di atas/bawah,
celah antar ubin, tepi ubin membulat (sela tampak sebagai garis abu-abu), latar meja, cahaya, blur, JPG.

Pakai:  .venv\\Scripts\\python -m classic.synth_strips --n 4000 [--out data/classic_strips]
Hasil: <out>/<split>/strip_XXXXXX.jpg + .json (kelas dan batas tiap ubin)
"""
import argparse
import json
import os
from multiprocessing import Pool

import cv2
import numpy as np

from synth import generate as G
from synth.classes import class_of

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STRIP_H = 160


def face(name, fh, rng):
    """Wajah ubin BGR float (tanpa alpha) setinggi fh, dengan tepi sedikit gelap (tepi membulat)."""
    t = G.TILES[name]
    fw = max(8, round(t.shape[1] * fh / t.shape[0]))
    t = cv2.resize(t, (fw, fh), interpolation=cv2.INTER_AREA).astype(np.float32)
    rgb, a = t[:, :, :3], t[:, :, 3:4] / 255.0
    rgb = rgb * rng.uniform(0.9, 1.06)
    # tepi membulat: gelap di 3-6% tepi
    e = max(2, int(fh * rng.uniform(0.02, 0.05)))
    yy, xx = np.mgrid[0:fh, 0:fw].astype(np.float32)
    d = np.minimum.reduce([xx, fw - 1 - xx, yy, fh - 1 - yy]) / e
    shade = 1 - rng.uniform(0.1, 0.35) * np.clip(1 - d, 0, 1)
    return rgb * shade[:, :, None], a, fw


def make_strip(rng, n_min=13, n_max=18):
    names = [t for g in G.sample_hand(rng) for t in g]
    while len(names) < n_min:
        names.append(G.MAIN_TILES[rng.integers(len(G.MAIN_TILES))])
    names = names[:n_max]
    n = len(names)

    H = STRIP_H
    fh0 = int(H * rng.uniform(0.76, 0.92))       # tinggi wajah ubin terbesar
    s0, s1 = 1.0, rng.uniform(0.72, 1.0)          # perspektif: skala ubin pertama -> terakhir
    if rng.random() < 0.5:
        s0, s1 = s1, s0
    side_frac = rng.uniform(0.03, 0.16) if rng.random() < 0.85 else 0.0
    side_top = rng.random() < 0.3
    side_col = np.array(G.SIDE_COLORS[0 if rng.random() < 0.6 else rng.integers(len(G.SIDE_COLORS))], np.float32)
    gap = rng.uniform(0.0, 0.035)

    tiles = []
    for i, nm in enumerate(names):
        sc = s0 + (s1 - s0) * i / max(1, n - 1)
        fh = max(20, int(fh0 * sc))
        rgb, a, fw = face(nm, fh, rng)
        tiles.append((nm, rgb, a, fw, fh))
    total_w = sum(t[3] for t in tiles) + int(sum(gap * t[4] for t in tiles[:-1]))
    pad_x = int(H * rng.uniform(0.0, 0.05))
    W = total_w + 2 * pad_x

    bg = G.make_background(H * 3, W, rng)[H:2 * H]
    canvas = bg.copy()
    bounds = []
    x = pad_x
    yc = H / 2 + rng.uniform(-0.04, 0.04) * H
    for i, (nm, rgb, a, fw, fh) in enumerate(tiles):
        sh = int(side_frac * fh)
        tot = fh + sh
        y0 = int(round(yc - tot / 2 + rng.uniform(-0.015, 0.015) * H))
        fy0 = y0 + (sh if side_top else 0)
        sy0 = y0 if side_top else y0 + fh
        # ketebalan ubin: pita warna dengan gradasi
        if sh > 0:
            grad = np.linspace(0.95, 0.7, sh, dtype=np.float32)
            if side_top:
                grad = grad[::-1]
            band = side_col[None, None, :] * grad[:, None, None] * rng.uniform(0.9, 1.05)
            band = np.repeat(band, fw, axis=1)
            ys, ye = max(0, sy0), min(H, sy0 + sh)
            if ye > ys:
                canvas[ys:ye, x:x + fw] = band[ys - sy0:ye - sy0]
        ys, ye = max(0, fy0), min(H, fy0 + fh)
        if ye > ys:
            aa = a[ys - fy0:ye - fy0]
            canvas[ys:ye, x:x + fw] = rgb[ys - fy0:ye - fy0] * aa + canvas[ys:ye, x:x + fw] * (1 - aa)
        bounds.append((x, x + fw))
        x += fw + int(gap * fh)
        # sela: garis bayangan tipis
        if i < n - 1 and rng.random() < 0.7:
            gx = x - int(gap * fh) // 2 - (0 if gap * fh >= 1 else 0)
            lo, hi = max(0, y0), min(H, y0 + tot)
            canvas[lo:hi, max(0, gx - 1):gx + 1] *= rng.uniform(0.55, 0.85)

    img = G.photometric(canvas, rng)
    labels = [class_of(nm) for nm in names]
    return img, labels, bounds


def work(job):
    i, split, out, seed = job
    rng = np.random.default_rng(seed + i)
    img, labels, bounds = make_strip(rng)
    stem = os.path.join(out, split, f"strip_{i:06d}")
    cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 92])[1].tofile(stem + ".jpg")
    with open(stem + ".json", "w") as f:
        json.dump({"labels": labels, "bounds": [[int(a), int(b)] for a, b in bounds]}, f)
    return len(labels)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=4000)
    ap.add_argument("--val", type=float, default=0.1)
    ap.add_argument("--out", default=os.path.join(ROOT, "data", "classic_strips"))
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--workers", type=int, default=3)
    a = ap.parse_args()
    for s in ("train", "val"):
        os.makedirs(os.path.join(a.out, s), exist_ok=True)
    n_val = int(a.n * a.val)
    jobs = [(i, "val" if i < n_val else "train", a.out, a.seed * 10_000_000) for i in range(a.n)]
    tiles, bgs = os.path.join(ROOT, "data", "tiles"), os.path.join(ROOT, "data", "backgrounds")
    if a.workers == 1:
        G.init_worker(tiles, bgs)
        total = sum(work(j) for j in jobs)
    else:
        with Pool(a.workers, initializer=G.init_worker, initargs=(tiles, bgs)) as pool:
            total = sum(pool.imap_unordered(work, jobs, chunksize=16))
    print(f"{a.n} strip, {total} ubin -> {a.out}")


if __name__ == "__main__":
    main()
