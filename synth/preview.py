"""Cek hasil generator: gambar kotak label di atas beberapa gambar, simpan jadi 1 lembar.

Pakai:  python synth/preview.py data/synthetic_v2 --n 6 --save preview.jpg
"""
import argparse
import glob
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from classes import CLASSES  # noqa: E402


def draw(img_path, label_path):
    img = cv2.imdecode(np.fromfile(img_path, np.uint8), cv2.IMREAD_COLOR)
    h, w = img.shape[:2]
    if os.path.exists(label_path):
        for line in open(label_path):
            c, x, y, bw, bh = line.split()
            x, y, bw, bh = float(x) * w, float(y) * h, float(bw) * w, float(bh) * h
            p0, p1 = (int(x - bw / 2), int(y - bh / 2)), (int(x + bw / 2), int(y + bh / 2))
            cv2.rectangle(img, p0, p1, (0, 0, 255), 2)
            cv2.putText(img, CLASSES[int(c)], (p0[0] + 2, p0[1] + 22), cv2.FONT_HERSHEY_SIMPLEX,
                        0.8, (0, 0, 255), 2, cv2.LINE_AA)
    s = 640 / max(h, w)
    img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    canvas = np.full((640, 640, 3), 255, np.uint8)
    canvas[:img.shape[0], :img.shape[1]] = img
    return canvas


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset")
    ap.add_argument("--split", default="train")
    ap.add_argument("--n", type=int, default=6)
    ap.add_argument("--save", default="preview.jpg")
    a = ap.parse_args()
    imgs = sorted(glob.glob(os.path.join(a.dataset, "images", a.split, "*.jpg")))[:a.n]
    tiles = [draw(p, p.replace(os.sep + "images" + os.sep, os.sep + "labels" + os.sep)
                  .replace("/images/", "/labels/").rsplit(".", 1)[0] + ".txt") for p in imgs]
    while len(tiles) % 3:
        tiles.append(np.full((640, 640, 3), 255, np.uint8))
    rows = [np.hstack(tiles[i:i + 3]) for i in range(0, len(tiles), 3)]
    cv2.imencode(".jpg", np.vstack(rows))[1].tofile(a.save)
    print(f"disimpan: {a.save}")


if __name__ == "__main__":
    main()
