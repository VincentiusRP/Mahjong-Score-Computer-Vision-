"""Latih model classical dari strip sintetis (classic/synth_strips.py).

Dua model linear SVM (scikit-learn LinearSVC), keduanya cukup disimpan sebagai matriks bobot sehingga
prediksinya di Dart hanya perkalian titik:
  1. seg  : fitur cepat (HOG + Canny + warna) -> "ubin utuh" vs "potongan meleset" (junk).
            Dipakai dynamic programming di detect.py untuk memotong deretan jadi ubin.
  2. tile : fitur lengkap (HOG + Canny + warna + SIFT-BoVW + ORB-BoVW) -> 35 kelas ubin.

Pakai:  .venv\\Scripts\\python -m classic.train_classic [--strips data/classic_strips] [--out runs/classic]
Hasil: <out>/model.npz (dipakai Python) dan <out>/model.json (dipakai aplikasi Dart).
"""
import argparse
import glob
import json
import os
import time
from multiprocessing import Pool

import cv2
import numpy as np
from sklearn.cluster import MiniBatchKMeans
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from classic import features as F
from synth.classes import CLASSES

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


# ----------------------------------------------------------------------------- crop dari strip

def seg_crop(strip, a, b):
    W = strip.shape[1]
    a, b = int(round(max(0, a))), int(round(min(W, b)))
    if b - a < 6:
        return None
    return strip[:, a:b]


def strip_samples(path, rng):
    """Return list (crop, kelas ubin atau None untuk junk)."""
    strip = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
    meta = json.load(open(path[:-4] + ".json"))
    bounds, labels = meta["bounds"], meta["labels"]
    out = []
    n = len(bounds)
    for i, ((a, b), lab) in enumerate(zip(bounds, labels)):
        w = b - a
        # positif seg: batas rapat (+-3%); crop tile: jitter lebih lebar (+-8%) agar tahan geser
        c = seg_crop(strip, a + rng.uniform(-0.03, 0.03) * w, b + rng.uniform(-0.03, 0.03) * w)
        if c is not None:
            out.append((c, ("seg", lab)))
        c = seg_crop(strip, a + rng.uniform(-0.08, 0.08) * w, b + rng.uniform(-0.08, 0.08) * w)
        if c is not None:
            out.append((c, ("tile", lab)))
        # junk: satu per ubin, jenis acak
        r = rng.random()
        if r < 0.3:  # geser sedikit 12-30% (agar batas DP presisi)
            f = rng.uniform(0.12, 0.3) * (1 if rng.random() < 0.5 else -1)
            g = rng.uniform(-0.04, 0.04)
            ja, jb = a + (f + g) * w, b + f * w
        elif r < 0.55:  # geser 30-70% lebar ubin
            f = rng.uniform(0.3, 0.7) * (1 if rng.random() < 0.5 else -1)
            ja, jb = a + f * w, b + f * w
        elif r < 0.7:  # terlalu sempit
            q = rng.uniform(0.3, 0.65)
            off = rng.uniform(0, 1 - q) * w
            ja, jb = a + off, a + off + q * w
        elif r < 0.9 and i + 1 < n:  # dua ubin / 1.5 ubin
            ja = a + rng.uniform(-0.05, 0.4) * w
            jb = bounds[i + 1][1] + rng.uniform(-0.4, 0.05) * w
        else:  # di ujung deretan: sebagian latar
            if i == 0:
                ja, jb = a - rng.uniform(0.3, 0.7) * w, a + rng.uniform(0.2, 0.6) * w
            else:
                ja, jb = b - rng.uniform(0.2, 0.6) * w, b + rng.uniform(0.3, 0.7) * w
        c = seg_crop(strip, ja, jb)
        if c is not None and c.shape[1] > 0.25 * strip.shape[0]:
            out.append((c, None))
    return out


# ----------------------------------------------------------------------------- ekstraksi paralel
# Hemat memori: descriptor SIFT/ORB mentah tidak pernah dikumpulkan semua. Tahap 1 mengambil
# descriptor dari sebagian kecil strip untuk k-means; tahap 2 langsung mengubah tiap crop jadi
# vektor fitur pendek (histogram kata visual) di dalam worker.

def job_desc(args):
    path, seed = args
    rng = np.random.default_rng(seed)
    sd, od = [], []
    for crop, lab in strip_samples(path, rng):
        if lab is not None:
            sd.append(F.sift_descriptors(crop)[:20])
            od.append(F.orb_descriptors(crop)[:20])
    return np.concatenate(sd) if sd else np.zeros((0, 128), np.float32), \
        np.concatenate(od) if od else np.zeros((0, 32), np.uint8)


_VOCAB = {}


def init_vocab(sift_vocab, orb_vocab):
    _VOCAB["sift"], _VOCAB["orb"] = sift_vocab, orb_vocab


def job_feat(args):
    """Return (X_seg, y_seg, X_tile, y_tile) satu strip, float32."""
    path, seed = args
    rng = np.random.default_rng(seed)
    xs, ys, xt, yt = [], [], [], []
    for crop, lab in strip_samples(path, rng):
        if lab is None:
            # model seg harus kenal juga potongan terbalik (deretan bisa terbalik 180 derajat)
            if rng.random() < 0.5:
                crop = cv2.rotate(crop, cv2.ROTATE_180)
            xs.append(F.fast_features(crop)); ys.append(0)
        elif lab[0] == "seg":
            if rng.random() < 0.5:
                crop = cv2.rotate(crop, cv2.ROTATE_180)
            xs.append(F.fast_features(crop)); ys.append(1)
        else:
            # ubin bulatan/bambu sering diletakkan terbalik satu-satu di meja: latih kedua arah.
            # karakter & honor tetap tegak supaya arah strip tetap bisa diputuskan.
            if lab[1][-1] in "ps" and rng.random() < 0.5:
                crop = cv2.rotate(crop, cv2.ROTATE_180)
            xt.append(F.full_features(crop, _VOCAB["sift"], _VOCAB["orb"]))
            yt.append(CLASSES.index(lab[1]))
    return (np.array(xs, np.float32), np.array(ys, np.int8),
            np.array(xt, np.float32), np.array(yt, np.int16))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--strips", default=os.path.join(ROOT, "data", "classic_strips"))
    ap.add_argument("--out", default=os.path.join(ROOT, "runs", "classic"))
    ap.add_argument("--max-strips", type=int, default=2500, help="strip latih maksimum (RAM)")
    ap.add_argument("--vocab-strips", type=int, default=300)
    ap.add_argument("--k-sift", type=int, default=150)
    ap.add_argument("--k-orb", type=int, default=100)
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()

    paths = {}
    for split in ("train", "val"):
        ps = sorted(glob.glob(os.path.join(a.strips, split, "*.jpg")))
        if a.max_strips:
            ps = ps[:a.max_strips if split == "train" else max(1, a.max_strips // 9)]
        paths[split] = ps

    # ---- tahap 1: kosakata visual (k-means) dari sebagian strip latih
    jobs = [(p, i) for i, p in enumerate(paths["train"][:a.vocab_strips])]
    with Pool(a.workers) as pool:
        res = pool.map(job_desc, jobs, chunksize=8)
    sift_s = np.concatenate([r[0] for r in res])
    orb_s = np.concatenate([r[1] for r in res])
    del res
    print(f"k-means SIFT pada {len(sift_s)} descriptor, ORB pada {len(orb_s)}", flush=True)
    sift_vocab = MiniBatchKMeans(a.k_sift, random_state=0, batch_size=4096, n_init=3).fit(sift_s) \
        .cluster_centers_.astype(np.float32)
    orb_bits = np.unpackbits(orb_s, axis=1).astype(np.float32)
    orb_centers = MiniBatchKMeans(a.k_orb, random_state=0, batch_size=4096, n_init=3).fit(orb_bits).cluster_centers_
    orb_vocab = np.packbits((orb_centers > 0.5).astype(np.uint8), axis=1)
    del sift_s, orb_s, orb_bits
    print(f"kosakata selesai ({time.time() - t0:.0f} s)", flush=True)

    # ---- tahap 2: fitur
    def extract(split):
        jobs = [(p, i + (0 if split == "train" else 10 ** 7)) for i, p in enumerate(paths[split])]
        Xs, ys, Xt, yt = [], [], [], []
        with Pool(a.workers, initializer=init_vocab, initargs=(sift_vocab, orb_vocab)) as pool:
            for xs_, ys_, xt_, yt_ in pool.imap(job_feat, jobs, chunksize=8):
                Xs.append(xs_); ys.append(ys_); Xt.append(xt_); yt.append(yt_)
        out = (np.concatenate(Xs), np.concatenate(ys).astype(np.int64),
               np.concatenate(Xt), np.concatenate(yt).astype(np.int64))
        print(f"{split}: {len(paths[split])} strip, seg {out[0].shape}, tile {out[2].shape} "
              f"({time.time() - t0:.0f} s)", flush=True)
        return out

    Xs_tr, ys_tr, Xt_tr, yt_tr = extract("train")
    Xs_va, ys_va, Xt_va, yt_va = extract("val")

    def fit(X, y, Xv, yv, C, name):
        sc = StandardScaler().fit(X)
        clf = LinearSVC(C=C, dual=False, max_iter=3000, tol=1e-3).fit(sc.transform(X), y)
        acc_tr = (clf.predict(sc.transform(X)) == y).mean()
        acc_va = (clf.predict(sc.transform(Xv)) == yv).mean()
        print(f"{name} C={C}: train {acc_tr:.4f} val {acc_va:.4f} ({time.time() - t0:.0f} s)", flush=True)
        return sc, clf, acc_va

    seg = max((fit(Xs_tr, ys_tr, Xs_va, ys_va, C, "seg") for C in (0.01, 0.05)), key=lambda r: r[2])
    tile = max((fit(Xt_tr, yt_tr, Xt_va, yt_va, C, "tile") for C in (0.005, 0.02)), key=lambda r: r[2])

    def pack(sc, clf):
        W = clf.coef_.astype(np.float32)
        b = clf.intercept_.astype(np.float32)
        # gabungkan standarisasi ke bobot: w.(x-m)/s + b = (w/s).x + (b - w.m/s)
        Wf = W / sc.scale_.astype(np.float32)[None]
        bf = b - (Wf * sc.mean_.astype(np.float32)[None]).sum(1)
        return Wf.astype(np.float32), bf.astype(np.float32)

    seg_W, seg_b = pack(seg[0], seg[1])
    tile_W, tile_b = pack(tile[0], tile[1])
    np.savez(os.path.join(a.out, "model.npz"), seg_W=seg_W, seg_b=seg_b, tile_W=tile_W, tile_b=tile_b,
             sift_vocab=sift_vocab, orb_vocab=orb_vocab, classes=np.array(CLASSES))
    with open(os.path.join(a.out, "model.json"), "w") as f:
        json.dump({
            "classes": list(CLASSES),
            "seg": {"W": seg_W.round(6).tolist(), "b": seg_b.round(6).tolist()},
            "tile": {"W": tile_W.round(6).tolist(), "b": tile_b.round(6).tolist()},
            "sift_vocab": sift_vocab.round(4).tolist(),
            "orb_vocab": orb_vocab.tolist(),
        }, f)
    print(f"tersimpan di {a.out} ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
