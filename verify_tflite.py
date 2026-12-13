"""Jalankan pipeline lengkap pakai file TFLite (persis seperti di aplikasi) dan nilai terhadap kunci jawaban.

Pakai:  .venv-export\\Scripts\\python verify_tflite.py [--fp16]
Ini juga acuan pra-proses untuk Flutter:
  Detektor : letterbox ke 640x640 (pad abu 114, di tengah), RGB, float 0..1, NHWC.
             Keluaran [1, 39, 8400]: cx, cy, w, h (piksel input 640) + 35 skor kelas (sudah sigmoid).
  Classifier: crop persegi dari foto ASLI (sisi = sisi terpanjang kotak x 1.15), resize 128x128,
             RGB, float 0..1, NHWC. Keluaran [1, 35] probabilitas; urutan kelas di classes.json.
"""
import argparse
import json
import math
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from postprocess import Det, postprocess
from repair import best_valid
from synth.make_crops import CROP_PAD, crop_square

ROOT = Path(__file__).parent
DET_CLASSES = ['1m', '2m', '3m', '4m', '5m', '6m', '7m', '8m', '9m',
               '1s', '2s', '3s', '4s', '5s', '6s', '7s', '8s', '9s',
               '1p', '2p', '3p', '4p', '5p', '6p', '7p', '8p', '9p',
               'east', 'south', 'west', 'north', 'white', 'green', 'red', 'bunga']


def load(path):
    try:
        from ai_edge_litert.interpreter import Interpreter
    except ImportError:
        from tensorflow.lite import Interpreter
    it = Interpreter(model_path=str(path))
    it.allocate_tensors()
    return it


def run(it, x):
    it.set_tensor(it.get_input_details()[0]["index"], x)
    it.invoke()
    return it.get_tensor(it.get_output_details()[0]["index"])


def letterbox(img, size=640):
    h, w = img.shape[:2]
    r = size / max(h, w)
    nw, nh = round(w * r), round(h * r)
    out = np.full((size, size, 3), 114, np.uint8)
    px, py = (size - nw) // 2, (size - nh) // 2
    out[py:py + nh, px:px + nw] = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    return out, r, px, py


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fp16", action="store_true", help="tidak dipakai: fp16 onnx2tf tidak jalan di CPU TFLite")
    a = ap.parse_args()
    suf = "float16" if a.fp16 else "float32"
    det = load(ROOT / f"runs/mahjong_y11n_v2/weights/tflite/best_{suf}.tflite")
    cls = load(ROOT / f"runs/tile_cls/weights/tflite/best_{suf}.tflite")
    cls_names = json.loads((ROOT / "runs/tile_cls/weights/tflite/classes.json").read_text())
    to_det = [DET_CLASSES.index(n) for n in cls_names]
    print("detektor in", det.get_input_details()[0]["shape"], "out", det.get_output_details()[0]["shape"])
    print("classifier in", cls.get_input_details()[0]["shape"], "out", cls.get_output_details()[0]["shape"])

    truth = {k: v for k, v in json.loads((ROOT / "data/real_test/answer_truth.json").read_text(encoding="utf-8")).items()
             if not k.startswith("_")}
    exact = ok_total = 0
    for fn, gt in truth.items():
        img = cv2.imdecode(np.fromfile(str(ROOT / "Answer" / fn), np.uint8), cv2.IMREAD_COLOR)
        lb, r, px, py = letterbox(img)
        out = run(det, (lb[:, :, ::-1].astype(np.float32) / 255)[None])[0]
        if out.shape[0] != 39:
            out = out.T
        scores = out[4:]
        best = scores.argmax(0)
        conf = scores.max(0)
        raw = []
        for k in np.nonzero(conf >= 0.05)[0]:
            cx, cy, w, h = out[:4, k]
            x1, y1 = (cx - w / 2 - px) / r, (cy - h / 2 - py) / r
            x2, y2 = (cx + w / 2 - px) / r, (cy + h / 2 - py) / r
            raw.append(Det(float(x1), float(y1), float(x2), float(y2), float(conf[k]), int(best[k])))
        kept = postprocess(raw)
        options = []
        for d in kept:
            crop = crop_square(img, (d.x1 + d.x2) / 2, (d.y1 + d.y2) / 2, max(d.x2 - d.x1, d.y2 - d.y1) * CROP_PAD, 128)
            p = run(cls, (crop[:, :, ::-1].astype(np.float32) / 255)[None])[0]
            order = p.argsort()[::-1][:5]
            options.append([(to_det[i], math.log(max(float(p[i]), 1e-9))) for i in order if p[i] >= 1e-3]
                           or [(to_det[order[0]], 0.0)])
        chosen = best_valid(options, DET_CLASSES) or [o[0][0] for o in options]
        pred = [DET_CLASSES[c] for c in chosen]
        ok = sum((Counter(pred) & Counter(gt)).values())
        ok_total += ok
        exact += ok == len(gt) == len(pred)
        print(f"{fn}: {len(pred)} tile, benar {ok}/{len(gt)}  {' '.join(pred)}")
    n = sum(len(v) for v in truth.values())
    print(f"\nTFLite {suf}: tile benar {ok_total}/{n} ({ok_total / n:.1%}), tangan tepat {exact}/{len(truth)}")


if __name__ == "__main__":
    main()
