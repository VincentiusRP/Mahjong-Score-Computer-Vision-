"""Cek detektor classical di foto Answer/: jumlah ubin vs kunci jawaban + gambar debug.

Pakai:  .venv\\Scripts\\python -m classic.debug_detect [--out runs/classic_debug]
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from classic.detect import detect, imread

ROOT = Path(__file__).resolve().parent.parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "runs/classic_debug"))
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    truth = {k: v for k, v in json.loads((ROOT / "data/real_test/answer_truth.json").read_text("utf-8")).items()
             if not k.startswith("_")}
    ok = 0
    for name, gt in truth.items():
        img = imread(ROOT / "Answer" / name)
        r = detect(img, keep_debug=True)
        n = len(r.tiles)
        ok += n == len(gt)
        print(f"{name:28s} ubin {n:2d} / {len(gt):2d} {'OK' if n == len(gt) else 'SALAH'}")
        vis = cv2.resize(img, None, fx=r.scale, fy=r.scale)
        for t in r.tiles:
            cv2.polylines(vis, [np.int32(t.quad * r.scale)], True, (0, 0, 255), 2)
        cv2.imwrite(str(out / name), vis)
        if r.strip is not None:
            s = r.strip.copy()
            for x in r.seams:
                cv2.line(s, (int(x), 0), (int(x), s.shape[0]), (0, 0, 255), 1)
            cv2.imwrite(str(out / ("strip_" + name)), s)
            crops = np.hstack([t.crop for t in r.tiles]) if r.tiles else None
            if crops is not None:
                cv2.imwrite(str(out / ("crops_" + name)), crops)
    print(f"jumlah ubin tepat: {ok}/{len(truth)}")


if __name__ == "__main__":
    main()
