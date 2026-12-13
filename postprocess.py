"""Pasca-proses deteksi tile: dari kotak mentah YOLO ke daftar tile satu tangan.

Versi Python ini acuan untuk port Dart di aplikasi Flutter (scorer/lib/src/postprocess.dart).
Langkah:
  1. Buang kotak dengan confidence < conf.
  2. NMS tanpa melihat kelas (agnostic): satu tile fisik hanya boleh punya satu kotak.
  3. Cari garis deretan tile (RANSAC kecil di titik tengah kotak), buang kotak yang jauh dari garis,
     misalnya tile lain di pojok foto.
  4. Sepanjang garis: buang kotak yang menumpuk dengan tetangganya (tile yang sama terdeteksi dua kali),
     dan potong bagian deretan yang terpisah celah besar dari kelompok utama.
Hasil diurutkan sepanjang deretan.
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass

import numpy as np


@dataclass
class Det:
    x1: float
    y1: float
    x2: float
    y2: float
    conf: float
    cls: int

    @property
    def center(self):
        return np.array([(self.x1 + self.x2) / 2, (self.y1 + self.y2) / 2])

    @property
    def short_side(self):
        return min(self.x2 - self.x1, self.y2 - self.y1)


def iou(a: Det, b: Det) -> float:
    ix = max(0.0, min(a.x2, b.x2) - max(a.x1, b.x1))
    iy = max(0.0, min(a.y2, b.y2) - max(a.y1, b.y1))
    inter = ix * iy
    union = (a.x2 - a.x1) * (a.y2 - a.y1) + (b.x2 - b.x1) * (b.y2 - b.y1) - inter
    return inter / union if union > 0 else 0.0


def agnostic_nms(dets: list[Det], iou_thr: float) -> list[Det]:
    keep: list[Det] = []
    for d in sorted(dets, key=lambda d: -d.conf):
        if all(iou(d, k) < iou_thr for k in keep):
            keep.append(d)
    return keep


def fit_row(dets: list[Det]):
    """Garis deretan: pasangan titik tengah dengan inlier terbanyak (jarak tegak lurus < 0.5 tile).

    Return (titik, arah satuan, toleransi) atau None kalau kurang dari 2 kotak.
    """
    if len(dets) < 2:
        return None
    c = np.array([d.center for d in dets])
    tile = float(np.median([d.short_side for d in dets]))
    tol = 0.5 * tile
    best = None
    for i, j in itertools.combinations(range(len(dets)), 2):
        v = c[j] - c[i]
        n = np.linalg.norm(v)
        if n < 1e-6:
            continue
        u = v / n
        dist = np.abs((c - c[i]) @ np.array([-u[1], u[0]]))
        inl = dist < tol
        score = (int(inl.sum()), sum(d.conf for d, k in zip(dets, inl) if k))
        if best is None or score > best[0]:
            best = (score, inl)
    inl = best[1]
    # Garis akhir: PCA di semua inlier (lebih stabil dari satu pasangan).
    p = c[inl]
    mean = p.mean(0)
    u = np.linalg.svd(p - mean)[2][0]
    # Arah baku supaya urutan stabil: ke kanan, atau ke bawah untuk deretan vertikal.
    if (u[0] if abs(u[0]) >= abs(u[1]) else u[1]) < 0:
        u = -u
    return mean, u, tol


def postprocess(dets: list[Det], conf: float = 0.3, iou_thr: float = 0.5,
                overlap_thr: float = 0.5, gap_tiles: float = 2.5) -> list[Det]:
    dets = [d for d in dets if d.conf >= conf]
    dets = agnostic_nms(dets, iou_thr)
    row = fit_row(dets)
    if row is None:
        return dets
    mean, u, tol = row
    normal = np.array([-u[1], u[0]])
    dets = [d for d in dets if abs((d.center - mean) @ normal) < tol]

    # Proyeksikan tiap kotak ke garis: interval [lo, hi] sepanjang deretan.
    def span(d: Det):
        xs = np.array([[d.x1, d.y1], [d.x2, d.y1], [d.x1, d.y2], [d.x2, d.y2]]) - mean
        t = xs @ u
        # Kotak axis-aligned lebih lebar dari tile miring; pakai lebar tile asli di sekitar pusat.
        mid = (d.center - mean) @ u
        half = 0.5 * (t.max() - t.min())
        return mid, half

    spans = sorted(((*span(d), d) for d in dets), key=lambda s: s[0])

    # Tumpukan: dua kotak yang intervalnya beririsan > overlap_thr dari yang lebih kecil -> simpan yang conf-nya tinggi.
    kept: list[tuple[float, float, Det]] = []
    for s in sorted(spans, key=lambda s: -s[2].conf):
        ok = True
        for k in kept:
            inter = min(s[0] + s[1], k[0] + k[1]) - max(s[0] - s[1], k[0] - k[1])
            if inter > overlap_thr * 2 * min(s[1], k[1]):
                ok = False
                break
        if ok:
            kept.append(s)
    kept.sort(key=lambda s: s[0])
    if not kept:
        return []

    # Potong di celah besar, simpan kelompok terbesar.
    step = float(np.median([2 * s[1] for s in kept]))
    groups = [[kept[0]]]
    for prev, cur in zip(kept, kept[1:]):
        if cur[0] - prev[0] > gap_tiles * step:
            groups.append([])
        groups[-1].append(cur)
    best = max(groups, key=len)
    return [s[2] for s in best]


def from_ultralytics(result) -> list[Det]:
    b = result.boxes
    xyxy = b.xyxy.cpu().numpy()
    return [Det(*map(float, xyxy[i]), float(b.conf[i]), int(b.cls[i])) for i in range(len(xyxy))]
