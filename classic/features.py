"""Fitur classical untuk satu crop ubin (BGR, sudah tegak).

Semua fitur dihitung dari crop yang di-resize ke ukuran tetap, supaya bisa diulang persis di Dart
(opencv_dart) di aplikasi:

  fast_features (dipakai untuk memotong deretan, harus cepat):
    - HOG (Histogram of Oriented Gradients) pada grayscale 48x72: arah edge per sel 8x8 px.
    - Kepadatan edge Canny per sel grid 4x6.
    - Histogram warna HSV: porsi piksel merah / hijau / biru / gelap per sel grid 3x4.
  full_features (untuk menebak jenis ubin) = fast_features +
    - SIFT bag-of-visual-words: keypoint + descriptor SIFT (128 dim) -> kata visual terdekat dari
      kosakata k-means -> histogram (dinormalisasi).
    - ORB bag-of-visual-words: descriptor biner ORB (256 bit) -> kata terdekat (jarak Hamming).

Kosakata (vocab) dibuat di train_classic.py dari crop latih dan disimpan bersama model.
"""
from __future__ import annotations

import cv2
import numpy as np

HOG_W, HOG_H = 48, 72
KP_W, KP_H = 96, 144          # ukuran crop untuk SIFT/ORB (lebih besar supaya keypoint cukup)
EDGE_GRID = (4, 6)            # (kolom, baris)
COLOR_GRID = (3, 4)

HOG_CELL, HOG_BINS = 8, 9
_SIFT = cv2.SIFT_create(nfeatures=60, contrastThreshold=0.03)
_ORB = cv2.ORB_create(nfeatures=80, scaleFactor=1.2, nlevels=4, edgeThreshold=12, patchSize=12, fastThreshold=12)


def _grid_mean(m: np.ndarray, grid) -> np.ndarray:
    gx, gy = grid
    h, w = m.shape
    out = np.empty(gx * gy, np.float32)
    k = 0
    for j in range(gy):
        for i in range(gx):
            out[k] = m[j * h // gy:(j + 1) * h // gy, i * w // gx:(i + 1) * w // gx].mean()
            k += 1
    return out


def gray_of(crop_bgr):
    return cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)


def hog(g: np.ndarray) -> np.ndarray:
    """HOG (Dalal-Triggs) dari grayscale uint8.

    Gradien [-1, 0, 1] (Sobel ksize=1), arah tak bertanda 0-180 derajat dalam 9 bin (interpolasi linear
    antar bin), sel 8x8 px, blok 2x2 sel bergeser 1 sel, normalisasi L2-Hys (L2, potong 0.2, L2 lagi).
    Ditulis manual (bukan cv2.HOGDescriptor) supaya bisa diulang persis di Dart.
    """
    f = g.astype(np.float32)
    gx = cv2.Sobel(f, cv2.CV_32F, 1, 0, ksize=1)
    gy = cv2.Sobel(f, cv2.CV_32F, 0, 1, ksize=1)
    mag = np.sqrt(gx * gx + gy * gy)
    ang = np.rad2deg(np.arctan2(gy, gx)) % 180.0
    pos = ang / (180.0 / HOG_BINS) - 0.5
    b0 = np.floor(pos).astype(np.int32)
    w1 = pos - b0
    b0 %= HOG_BINS
    b1 = (b0 + 1) % HOG_BINS
    h, w = g.shape
    cy, cx = h // HOG_CELL, w // HOG_CELL
    H8, W8 = cy * HOG_CELL, cx * HOG_CELL
    ys, xs = np.mgrid[0:H8, 0:W8]
    ci = ((ys // HOG_CELL) * cx + xs // HOG_CELL) * HOG_BINS
    m, w1c = mag[:H8, :W8], w1[:H8, :W8]
    n = cy * cx * HOG_BINS
    cell = (np.bincount((ci + b0[:H8, :W8]).ravel(), (m * (1 - w1c)).ravel(), n)
            + np.bincount((ci + b1[:H8, :W8]).ravel(), (m * w1c).ravel(), n)).astype(np.float32)
    cell = cell.reshape(cy, cx, HOG_BINS)
    # blok 2x2 sel (urutan isi: sel (0,0), (0,1), (1,0), (1,1), masing-masing 9 bin)
    blk = np.concatenate([cell[:-1, :-1], cell[:-1, 1:], cell[1:, :-1], cell[1:, 1:]], axis=2)
    blk = blk / np.sqrt((blk * blk).sum(2, keepdims=True) + 1e-6)
    blk = np.minimum(blk, 0.2)
    blk = blk / np.sqrt((blk * blk).sum(2, keepdims=True) + 1e-6)
    return blk.reshape(-1).astype(np.float32)


def hog_feature(crop_bgr) -> np.ndarray:
    g = cv2.resize(gray_of(crop_bgr), (HOG_W, HOG_H), interpolation=cv2.INTER_AREA)
    return hog(g)


def edge_feature(crop_bgr) -> np.ndarray:
    g = cv2.resize(gray_of(crop_bgr), (HOG_W, HOG_H), interpolation=cv2.INTER_AREA)
    e = cv2.Canny(g, 60, 140)
    return _grid_mean((e > 0).astype(np.float32), EDGE_GRID)


def color_feature(crop_bgr) -> np.ndarray:
    small = cv2.resize(crop_bgr, (HOG_W, HOG_H), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[:, :, 0].astype(np.int16), hsv[:, :, 1], hsv[:, :, 2]
    colored = (s > 70) & (v > 50)
    red = colored & ((h < 10) | (h > 165))
    green = colored & (h > 35) & (h < 95)
    blue = colored & (h >= 95) & (h < 135)
    dark = (v < 80) & ~colored
    return np.concatenate([_grid_mean(m.astype(np.float32), COLOR_GRID) for m in (red, green, blue, dark)])


def fast_features(crop_bgr) -> np.ndarray:
    return np.concatenate([hog_feature(crop_bgr), edge_feature(crop_bgr), color_feature(crop_bgr)])


# ----------------------------------------------------------------------------- keypoint (SIFT / ORB)

def kp_gray(crop_bgr):
    g = cv2.resize(gray_of(crop_bgr), (KP_W, KP_H), interpolation=cv2.INTER_AREA)
    return cv2.equalizeHist(g)


def sift_descriptors(crop_bgr) -> np.ndarray:
    _, d = _SIFT.detectAndCompute(kp_gray(crop_bgr), None)
    return d if d is not None else np.zeros((0, 128), np.float32)


def orb_descriptors(crop_bgr) -> np.ndarray:
    _, d = _ORB.detectAndCompute(kp_gray(crop_bgr), None)
    return d if d is not None else np.zeros((0, 32), np.uint8)


def bow_sift(desc: np.ndarray, vocab: np.ndarray) -> np.ndarray:
    """Histogram kata visual SIFT (vocab: K x 128 float32), akar + normalisasi L2."""
    hist = np.zeros(len(vocab), np.float32)
    if len(desc):
        d2 = (desc ** 2).sum(1)[:, None] - 2 * desc @ vocab.T + (vocab ** 2).sum(1)[None]
        np.add.at(hist, d2.argmin(1), 1.0)
    hist = np.sqrt(hist)
    n = np.linalg.norm(hist)
    return hist / n if n > 0 else hist


_POP = np.array([bin(i).count("1") for i in range(256)], np.uint8)


def bow_orb(desc: np.ndarray, vocab_bits: np.ndarray) -> np.ndarray:
    """Histogram kata visual ORB (vocab_bits: K x 32 uint8), jarak Hamming."""
    hist = np.zeros(len(vocab_bits), np.float32)
    if len(desc):
        x = np.bitwise_xor(desc[:, None, :], vocab_bits[None, :, :])
        dist = _POP[x].sum(2)
        np.add.at(hist, dist.argmin(1), 1.0)
    hist = np.sqrt(hist)
    n = np.linalg.norm(hist)
    return hist / n if n > 0 else hist


def full_features(crop_bgr, sift_vocab, orb_vocab) -> np.ndarray:
    return np.concatenate([
        fast_features(crop_bgr),
        bow_sift(sift_descriptors(crop_bgr), sift_vocab),
        bow_orb(orb_descriptors(crop_bgr), orb_vocab),
    ])
