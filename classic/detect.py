"""Deteksi ubin tanpa deep learning (classical computer vision).

Langkah:
  1. Perkecil foto (sisi panjang WORK px), ubah ke grayscale dan HSV.
  2. Mask ubin: piksel terang + saturasi rendah (wajah ubin putih), ambang dari Otsu.
  3. Morphology close supaya gambar di permukaan ubin tidak bikin lubang dan ubin yang berdempetan
     menyatu jadi satu blob deretan.
  4. Kontur -> minAreaRect. Pilih blob yang paling mirip deretan ubin: memanjang, padat,
     tidak menempel tepi foto.
  5. Luruskan deretan (warpAffine) jadi strip mendatar.
  6. Pecah strip jadi ubin: di sela ubin ada garis gelap tegak lurus deretan. Profil kolom dari
     edge (Sobel) + kegelapan, lalu cari jumlah ubin n dan posisi sela yang paling cocok
     (pitch hampir sama, tiap sela digeser sedikit ke puncak edge terdekat).

Hasil: list Tile (quad 4 titik di foto asli + crop ubin tegak) urut sepanjang deretan.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

WORK = 1280          # sisi panjang foto kerja
STRIP_H = 160        # tinggi strip deretan setelah diluruskan (px)
TILE_RATIO = 0.78    # lebar/tinggi wajah ubin (diukur dari data/tiles)
MIN_TILES, MAX_TILES = 13, 18


@dataclass
class Tile:
    quad: np.ndarray      # 4x2, koordinat foto asli (tl, tr, br, bl)
    crop: np.ndarray      # BGR, ubin tegak (lebar < tinggi)


@dataclass
class RowResult:
    tiles: list
    rect: tuple | None = None      # minAreaRect di koordinat foto kerja
    strip: np.ndarray | None = None
    seams: list | None = None
    mask: np.ndarray | None = None
    scale: float = 1.0


def _prep(bgr):
    """Grayscale (blur), top-hat putih, dan mask saturasi rendah. Dihitung sekali per foto."""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)
    # Top-hat putih: gray - opening(gray). Benda terang yang lebih sempit dari kernel (deretan ubin)
    # tetap, area terang yang luas (silau di meja, lantai, dinding) hilang.
    big = int(max(bgr.shape[:2]) * 0.16) | 1
    small = cv2.resize(gray, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
    bg = cv2.morphologyEx(small, cv2.MORPH_OPEN,
                          cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (big // 4 | 1, big // 4 | 1)))
    bg = cv2.resize(cv2.blur(bg, (5, 5)), (gray.shape[1], gray.shape[0]), interpolation=cv2.INTER_LINEAR)
    top = cv2.subtract(gray, bg)
    low_sat = hsv[:, :, 1] < 80
    return gray, top, low_sat


def tile_mask(bgr: np.ndarray, thr: int | None = None, prep=None) -> np.ndarray:
    """Mask ubin: terang (gray >= thr), lebih terang dari sekitarnya (top-hat), saturasi rendah.

    thr None -> ambang Otsu dari top-hat (dipakai untuk visualisasi saja).
    """
    gray, top, low_sat = prep or _prep(bgr)
    if thr is None:
        otsu, _ = cv2.threshold(top, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        bright = (top >= max(otsu, 40)) & (gray >= 120)
    else:
        bright = (gray >= thr) & (top >= 25)
    m = (bright & low_sat).astype(np.uint8) * 255
    # simbol berwarna di ubin (merah/hijau/biru) juga bagian ubin: isi lewat close
    k = max(5, int(round(min(bgr.shape[:2]) / 120)) | 1)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (k, k)))
    return m


def _row_score(cnt, shape):
    """Seberapa mirip kontur ini dengan deretan ubin: memanjang dan padat (hampir persegi panjang)."""
    H, W = shape
    rect = cv2.minAreaRect(cnt)
    (cx, cy), (rw, rh), ang = rect
    long_, short = max(rw, rh), min(rw, rh)
    if short < 8:
        return None
    aspect = long_ / short
    n_est = aspect / TILE_RATIO
    if n_est < MIN_TILES * 0.6 or n_est > MAX_TILES * 1.5:
        return None
    fill = cv2.contourArea(cnt) / (rw * rh + 1e-6)
    if fill < 0.72:
        return None
    x, y, w, h = cv2.boundingRect(cnt)
    border = x <= 2 or y <= 2 or x + w >= W - 2 or y + h >= H - 2
    return rect, long_ * short * fill ** 4 * (0.8 if border else 1.0)


THRESHOLDS = tuple(range(130, 236, 10))


def find_row(bgr: np.ndarray):
    """Cari deretan ubin dengan beberapa ambang kecerahan (ide mirip MSER).

    Di ambang rendah deretan bisa menyatu dengan meja/pantulan (tidak padat), di ambang tinggi deretan
    berdiri sendiri. Kontur terbaik dari semua ambang dipilih. Return (rect, mask) atau (None, mask).
    """
    prep = _prep(bgr)
    best, best_mask = None, None
    for t in THRESHOLDS:
        mask = tile_mask(bgr, t, prep)
        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for c in cnts:
            s = _row_score(c, mask.shape)
            if s and (best is None or s[1] > best[1]):
                best, best_mask = s, mask
    if best is None:
        return None, tile_mask(bgr, None, prep)
    return best[0], best_mask


def rect_frame(rect):
    """Pusat, sumbu panjang (satuan), sumbu pendek, panjang, tinggi dari minAreaRect.

    Arah sumbu panjang dibakukan: ke kanan, atau ke bawah untuk deretan tegak.
    """
    (cx, cy), (rw, rh), ang = rect
    a = np.deg2rad(ang)
    u = np.array([np.cos(a), np.sin(a)])
    v = np.array([-np.sin(a), np.cos(a)])
    if rh > rw:
        u, v, rw, rh = v, -u, rh, rw
    if (u[0] if abs(u[0]) >= abs(u[1]) else u[1]) < 0:
        u, v = -u, -v
    return np.array([cx, cy]), u, v, rw, rh


def straighten(bgr, rect, strip_h=STRIP_H, pad=0.06):
    """Strip mendatar dari deretan. Return (strip, matriks strip->foto kerja)."""
    c, u, v, L, Hh = rect_frame(rect)
    L, Hh = L * (1 + pad * 0.3), Hh * (1 + pad)
    s = strip_h / Hh
    out_w = int(round(L * s))
    # titik foto = c + (x - out_w/2)/s * u + (y - strip_h/2)/s * v
    A = np.array([[u[0] / s, v[0] / s, 0], [u[1] / s, v[1] / s, 0]], np.float64)
    A[:, 2] = c - A[:, 0] * out_w / 2 - A[:, 1] * strip_h / 2
    strip = cv2.warpAffine(bgr, A, (out_w, strip_h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                           borderMode=cv2.BORDER_REPLICATE)
    return strip, A


def seam_profile(strip, bands=4, k=None, slack=2):
    """Skor per kolom: tinggi di garis sela antar ubin.

    Sela = garis gelap sempit (lebih gelap dari piksel +-k di kiri-kanannya) yang menyambung dari atas
    sampai bawah ubin. Tinggi strip dibagi beberapa pita; skor kolom = nilai terkecil dari semua pita
    (tiap pita boleh bergeser +-slack px karena sela bisa sedikit miring). Simbol hanya mengisi
    sebagian pita, jadi skornya rendah; sela mengisi semua pita.
    """
    g = cv2.cvtColor(strip, cv2.COLOR_BGR2GRAY).astype(np.float32)
    g = cv2.GaussianBlur(g, (3, 3), 0)
    h, w = g.shape
    k = k or max(3, h // 40)
    pad = np.pad(g, ((0, 0), (k, k)), mode="edge")
    ridge = np.clip(0.5 * (pad[:, :-2 * k] + pad[:, 2 * k:]) - g, 0, None)
    # tambah edge tegak (Sobel x) dua sisi garis
    edges = []
    ys = np.linspace(0.06 * h, 0.94 * h, bands + 1).astype(int)
    out = None
    for a, b in zip(ys, ys[1:]):
        band = np.median(ridge[a:b], axis=0)
        band = cv2.dilate(band[None], np.ones((1, 2 * slack + 1), np.float32))[0]
        out = band if out is None else np.minimum(out, band)
    return out


def seam_candidates(prof, x0, x1, min_dist=3):
    """Puncak lokal profil di antara ujung deretan (kandidat sela)."""
    q = prof[x0:x1]
    peaks = [i for i in range(1, len(q) - 1) if q[i] >= q[i - 1] and q[i] > q[i + 1]]
    peaks.sort(key=lambda i: -q[i])
    keep = []
    for i in peaks:
        if all(abs(i - k) >= min_dist for k in keep):
            keep.append(i)
    return sorted(x0 + i for i in keep)


def split_strip(strip, smask, w_min=0.42, w_max=1.0, max_step=0.16, gain=0.8):
    """Cari batas ubin di strip dengan dynamic programming.

    Node = ujung kiri, kandidat sela (puncak profil), ujung kanan. Lintasan memilih sela sehingga:
      - lebar tiap ubin di [w_min, w_max] x tinggi strip,
      - lebar ubin berurutan berubah pelan (perspektif): |log(w2/w1)| <= max_step,
      - total skor sela (kekuatan puncak - gain x median) maksimum.
    Return list x batas (n+1 nilai).
    """
    W, h = strip.shape[1], strip.shape[0]
    prof = seam_profile(strip)
    cols = (smask > 0).mean(0) > 0.4
    xs = np.nonzero(cols)[0]
    x0, x1 = (int(xs[0]), int(xs[-1]) + 1) if len(xs) else (0, W)
    cand = seam_candidates(prof, x0, x1)
    base = float(np.median(prof[cand])) + 1e-6 if cand else 1.0
    nodes = [x0] + cand + [x1]
    val = [0.0] + [min(prof[c] / base, 4.0) - gain for c in cand] + [0.0]
    N = len(nodes)
    lo, hi = w_min * h, w_max * h
    NEG = -1e18
    # best[(j, i)] = skor terbaik lintasan yang berakhir di ... -> i -> j (i = node sebelum j)
    best = {}
    back = {}
    for j in range(1, N):
        w = nodes[j] - nodes[0]
        if lo <= w <= hi:
            best[(j, 0)] = val[j]
            back[(j, 0)] = None
    for j in range(1, N):
        for i in range(j):
            key = (j, i)
            if key not in best:
                continue
            w1 = nodes[j] - nodes[i]
            for k in range(j + 1, N):
                w2 = nodes[k] - nodes[j]
                if w2 < lo:
                    continue
                if w2 > hi:
                    break
                if k < N - 1 and abs(np.log(w2 / w1)) > max_step:
                    continue
                if k == N - 1 and abs(np.log(w2 / w1)) > max_step * 2.5:  # ujung kanan kurang presisi
                    continue
                sc = best[key] + val[k] - 0.5 * abs(np.log(w2 / w1)) * 10
                nk = (k, j)
                if sc > best.get(nk, NEG):
                    best[nk] = sc
                    back[nk] = key
    ends = [(sc, key) for key, sc in best.items() if key[0] == N - 1]
    if not ends:
        return [x0, x1]
    _, key = max(ends)
    path = []
    while key is not None:
        path.append(nodes[key[0]])
        prev = back[key]
        if prev is None:
            path.append(nodes[key[1]])
        key = prev
    return path[::-1]


def row_strip(bgr_full, mask, rect, scale, strip_h=STRIP_H):
    """Strip deretan dari foto resolusi penuh + mask ubin di koordinat strip.

    A memetakan koordinat strip -> koordinat foto asli.
    """
    (cx, cy), (rw, rh), ang = rect
    rect_full = ((cx / scale, cy / scale), (rw / scale, rh / scale), ang)
    strip, A = straighten(bgr_full, rect_full, strip_h)
    A_work = A * scale  # strip -> foto kerja
    smask = cv2.warpAffine(mask, A_work, (strip.shape[1], strip.shape[0]),
                           flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP)
    return strip, A, smask


def detect(bgr_full: np.ndarray, crop_h: int = 64, keep_debug=False) -> RowResult:
    H0, W0 = bgr_full.shape[:2]
    scale = WORK / max(H0, W0)
    bgr = cv2.resize(bgr_full, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    rect, mask = find_row(bgr)
    if rect is None:
        return RowResult([], mask=mask if keep_debug else None, scale=scale)
    strip, A, smask = row_strip(bgr_full, mask, rect, scale)
    bounds = split_strip(strip, smask)
    tiles = []
    sh = strip.shape[0]
    for a, b in zip(bounds, bounds[1:]):
        pts = np.array([[a, 0], [b, 0], [b, sh], [a, sh]], np.float64)
        quad = pts @ A[:, :2].T + A[:, 2]
        tiles.append(Tile(quad=quad, crop=warp_quad(bgr_full, quad, crop_h)))
    return RowResult(tiles, rect=rect, strip=strip if keep_debug else None, seams=bounds,
                     mask=mask if keep_debug else None, scale=scale)


def warp_quad(img, quad, out_h=64, ratio=TILE_RATIO):
    """Ambil ubin dari foto resolusi penuh, diluruskan jadi tegak out_w x out_h."""
    out_w = int(round(out_h * ratio))
    dst = np.array([[0, 0], [out_w, 0], [out_w, out_h], [0, out_h]], np.float32)
    M = cv2.getPerspectiveTransform(quad.astype(np.float32), dst)
    return cv2.warpPerspective(img, M, (out_w, out_h), flags=cv2.INTER_AREA, borderMode=cv2.BORDER_REPLICATE)


def imread(path):
    return cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_COLOR)
