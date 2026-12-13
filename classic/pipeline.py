"""Pipeline classical lengkap: foto -> daftar ubin (kelas + alternatif) untuk mesin skor.

  1. detect.find_row        : grayscale + top-hat + threshold + morphology + kontur -> deretan ubin
  2. detect.row_strip       : luruskan deretan jadi strip (warpAffine dari foto resolusi penuh)
  3. segment()              : dynamic programming memotong strip jadi ubin; skor tiap potongan dari
                              SVM "seg" (HOG + Canny + warna): ubin utuh vs potongan meleset
  4. classify()             : SVM "tile" (HOG + Canny + warna + SIFT-BoVW + ORB-BoVW) untuk tiap ubin,
                              dicoba dua arah (strip bisa terbalik 180 derajat), pilih arah yang skornya
                              lebih tinggi
  5. repair.best_valid      : kalau tebakan utama bukan tangan menang, ganti 1-2 ubin dengan alternatif

Pakai di kode:  hand = read_hand(img, Model.load("runs/classic/model.npz"))
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from classic import detect as D
from classic import features as F


@dataclass
class Model:
    seg_W: np.ndarray
    seg_b: np.ndarray
    tile_W: np.ndarray
    tile_b: np.ndarray
    sift_vocab: np.ndarray
    orb_vocab: np.ndarray
    classes: list

    @staticmethod
    def load(path):
        z = np.load(path)
        return Model(z["seg_W"], z["seg_b"], z["tile_W"], z["tile_b"], z["sift_vocab"], z["orb_vocab"],
                     [str(c) for c in z["classes"]])

    def seg_score(self, crop):
        """> 0: mirip satu ubin utuh; < 0: potongan meleset."""
        return float(self.seg_W[0] @ F.fast_features(crop) + self.seg_b[0])

    def tile_scores(self, crop):
        return self.tile_W @ F.full_features(crop, self.sift_vocab, self.orb_vocab) + self.tile_b


@dataclass
class HandResult:
    codes: list                     # kelas terpilih per ubin, urut sepanjang deretan
    options: list                   # per ubin: [(indeks kelas, log-prob)] urut turun
    quads: list                     # per ubin: 4 titik sudut di foto asli
    bounds: list = field(default_factory=list)
    strip: np.ndarray | None = None
    flipped: bool = False


def segment(strip, smask, model: Model, step=None, w_min=0.45, w_max=1.0, max_step=0.15, smooth=4.0):
    """Potong strip jadi ubin. Return list batas x (n+1 nilai)."""
    H, W = strip.shape[:2]
    step = step or max(4, H // 20)
    cols = (smask > 0).mean(0) > 0.4
    xs = np.nonzero(cols)[0]
    x0, x1 = (int(xs[0]), int(xs[-1]) + 1) if len(xs) else (0, W)
    lo_x, hi_x = max(0, x0 - int(0.1 * H)), min(W, x1 + int(0.1 * H))
    nodes = list(range(lo_x, hi_x + 1, step))
    if nodes[-1] != hi_x:
        nodes.append(hi_x)
    N = len(nodes)
    wmin, wmax = w_min * H, w_max * H
    cache = {}

    def seg(i, j):
        key = (i, j)
        if key not in cache:
            cache[key] = model.seg_score(strip[:, nodes[i]:nodes[j]])
        return cache[key]

    start_ok = [nodes[i] <= x0 + 0.3 * H for i in range(N)]
    end_ok = [nodes[i] >= x1 - 0.3 * H for i in range(N)]
    NEG = -1e18
    best, back = {}, {}
    for i in range(N):
        if not start_ok[i]:
            continue
        for j in range(i + 1, N):
            w = nodes[j] - nodes[i]
            if w < wmin:
                continue
            if w > wmax:
                break
            sc = seg(i, j)
            if sc > best.get((j, i), NEG):
                best[(j, i)] = sc
                back[(j, i)] = None
    for j in range(N):
        for i in range(j):
            key = (j, i)
            if key not in best:
                continue
            w1 = nodes[j] - nodes[i]
            for k in range(j + 1, N):
                w2 = nodes[k] - nodes[j]
                if w2 < wmin:
                    continue
                if w2 > wmax:
                    break
                r = abs(np.log(w2 / w1))
                if r > max_step:
                    continue
                sc = best[key] + seg(j, k) - smooth * r
                if sc > best.get((k, j), NEG):
                    best[(k, j)] = sc
                    back[(k, j)] = key
    ends = [(sc, key) for key, sc in best.items() if end_ok[key[0]]]
    if not ends:
        return [x0, x1]
    _, key = max(ends)
    path = [nodes[key[0]]]
    while key is not None:
        prev = back[key]
        path.append(nodes[key[1]])
        key = prev
    return refine(strip, path[::-1], model, step)


def refine(strip, bounds, model: Model, radius, fine=2, passes=2):
    """Haluskan tiap batas (grid DP kasar) dengan coordinate ascent piksel-halus pada skor seg."""
    W = strip.shape[1]
    b = list(bounds)
    n = len(b)
    for _ in range(passes):
        for k in range(n):
            lo = b[k - 1] + 6 if k > 0 else 0
            hi = b[k + 1] - 6 if k + 1 < n else W
            best_x, best_s = b[k], None
            for x in range(b[k] - radius, b[k] + radius + 1, fine):
                if x < lo or x > hi:
                    continue
                s = 0.0
                if k > 0:
                    s += model.seg_score(strip[:, b[k - 1]:x])
                if k + 1 < n:
                    s += model.seg_score(strip[:, x:b[k + 1]])
                if best_s is None or s > best_s:
                    best_x, best_s = x, s
            b[k] = best_x
    return b


def log_softmax(z, t=1.0):
    z = z * t
    z = z - z.max()
    return z - np.log(np.exp(z).sum())


def classify(strip, bounds, model: Model, temp=3.0, top=5):
    """Return (options per ubin, flipped). Coba strip normal dan terbalik 180 derajat."""
    W = strip.shape[1]

    def variants(a, b):
        # test-time augmentation: batas asli + geser +-4% lebar ubin
        d = 0.04 * (b - a)
        out = []
        for s in (0.0, -d, d):
            x0, x1 = int(round(max(0, a + s))), int(round(min(W, b + s)))
            out.append(strip[:, x0:x1])
        return out

    up, down = [], []
    for a, b in zip(bounds, bounds[1:]):
        vs = variants(a, b)
        up.append(np.mean([model.tile_scores(c) for c in vs], 0))
        down.append(np.mean([model.tile_scores(cv2.rotate(c, cv2.ROTATE_180)) for c in vs], 0))
    s_up = sum(float(log_softmax(s, temp).max()) for s in up)
    s_down = sum(float(log_softmax(s, temp).max()) for s in down)
    flipped = s_down > s_up
    scores = down if flipped else up
    options = []
    for s in scores:
        lp = log_softmax(s, temp)
        order = np.argsort(-lp)[:top]
        options.append([(int(i), float(lp[i])) for i in order])
    return options, flipped


def read_hand(img, model: Model, use_repair=True, keep_debug=False) -> HandResult:
    from repair import best_valid

    H0, W0 = img.shape[:2]
    scale = D.WORK / max(H0, W0)
    small = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    rect, mask = D.find_row(small)
    if rect is None:
        return HandResult([], [], [])
    strip, A, smask = D.row_strip(img, mask, rect, scale)
    bounds = segment(strip, smask, model)
    options, flipped = classify(strip, bounds, model)
    names = {i: c for i, c in enumerate(model.classes)}
    chosen = best_valid(options, names) if use_repair else None
    if chosen is None:
        chosen = [o[0][0] for o in options]
    sh = strip.shape[0]
    quads = [np.array([[a, 0], [b, 0], [b, sh], [a, sh]], np.float64) @ A[:, :2].T + A[:, 2]
             for a, b in zip(bounds, bounds[1:])]
    return HandResult([model.classes[c] for c in chosen], options, quads, bounds,
                      strip if keep_debug else None, flipped)
