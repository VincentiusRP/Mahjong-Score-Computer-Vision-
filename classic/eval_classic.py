"""Nilai pipeline classical di 13 foto asli (Answer/) terhadap data/real_test/answer_truth.json.

Pakai:  .venv\\Scripts\\python -m classic.eval_classic [--model runs/classic/model.npz] [--save runs/classic_eval]
Penilaian sama dengan eval_real.py: multiset ubin (urutan diabaikan), ubin benar / lebih / kurang,
dan apakah seluruh tangan tepat. Dilaporkan tanpa dan dengan perbaikan tangan (repair).
"""
import argparse
import json
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from classic.detect import imread
from classic.pipeline import Model, read_hand

ROOT = Path(__file__).resolve().parent.parent


def score(pred, gt):
    p, g = Counter(pred), Counter(gt)
    ok = sum((p & g).values())
    return ok, len(pred) - ok, len(gt) - ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(ROOT / "runs/classic/model.npz"))
    ap.add_argument("--save", default="")
    a = ap.parse_args()
    model = Model.load(a.model)
    truth = {k: v for k, v in json.loads((ROOT / "data/real_test/answer_truth.json").read_text("utf-8")).items()
             if not k.startswith("_")}
    if a.save:
        Path(a.save).mkdir(parents=True, exist_ok=True)
    tot = {"raw": [0, 0, 0, 0], "repair": [0, 0, 0, 0]}
    n_gt = 0
    for name, gt in truth.items():
        img = imread(ROOT / "Answer" / name)
        t = time.time()
        r = read_hand(img, model, use_repair=True, keep_debug=bool(a.save))
        dt = time.time() - t
        raw = [model.classes[o[0][0]] for o in r.options]
        n_gt += len(gt)
        line = f"{name:26s} {len(raw):2d}/{len(gt):2d} ubin"
        for key, pred in (("raw", raw), ("repair", r.codes)):
            ok, fp, fn = score(pred, gt)
            exact = ok == len(gt) and fp == 0
            tot[key][0] += ok
            tot[key][1] += fp
            tot[key][2] += fn
            tot[key][3] += exact
            line += f" | {key}: benar {ok:2d} lebih {fp} kurang {fn} {'TEPAT' if exact else ''}"
        print(line + f" ({dt:.1f} s)", flush=True)
        if a.save and r.strip is not None:
            s = r.strip.copy()
            for x in r.bounds:
                cv2.line(s, (int(x), 0), (int(x), s.shape[0]), (0, 0, 255), 2)
            labels = r.codes
            for (x0, x1), c in zip(zip(r.bounds, r.bounds[1:]), labels):
                cv2.putText(s, c, (int(x0) + 4, s.shape[0] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)
            cv2.imwrite(str(Path(a.save) / name), s)
    for key, (ok, fp, fn, ex) in tot.items():
        print(f"{key:7s}: ubin benar {ok}/{n_gt}, lebih {fp}, kurang {fn}, tangan tepat {ex}/{len(truth)}")


if __name__ == "__main__":
    main()
