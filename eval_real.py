"""Nilai model di foto asli (Answer/) terhadap kunci jawaban data/real_test/answer_truth.json.

Pakai:  .venv\\Scripts\\python eval_real.py [--model runs/mahjong_y11n_v2/weights/best.pt] [--save]
Penilaian per foto pakai multiset (urutan diabaikan): tile benar, tile lebih (FP), tile kurang (FN),
dan apakah seluruh tangan tepat.
"""
import argparse
import json
from collections import Counter
from pathlib import Path

import cv2
from ultralytics import YOLO

from postprocess import Det, agnostic_nms, from_ultralytics, postprocess
from repair import best_valid, is_valid_hand, repair
from synth.make_crops import CROP_PAD, crop_square

import math


def classify_tiles(cls_model, img, dets, det_names, top=5, min_p=1e-3):
    """Tahap 2: crop tiap kotak dari foto resolusi penuh, klasifikasi ulang.

    Return options per tile: [(indeks kelas detektor, log prob)], urut turun.
    """
    if not dets:
        return []
    size = cls_model.args.get("imgsz", 128) if hasattr(cls_model, "args") else 128
    crops = [crop_square(img, (d.x1 + d.x2) / 2, (d.y1 + d.y2) / 2,
                         max(d.x2 - d.x1, d.y2 - d.y1) * CROP_PAD, size) for d in dets]
    name_to_det = {n: i for i, n in det_names.items()}
    out = []
    for r in cls_model.predict(crops, imgsz=size, device=0, verbose=False):
        p = r.probs.data.cpu().numpy()
        order = p.argsort()[::-1][:top]
        out.append([(name_to_det[r.names[int(i)]], math.log(float(p[i]))) for i in order if p[i] >= min_p] or
                   [(name_to_det[r.names[int(order[0])]], 0.0)])
    return out


def two_stage(cls_model, img, raw, det_names, conf, use_repair=True):
    kept = postprocess(raw, conf=conf)
    options = classify_tiles(cls_model, img, kept, det_names)
    chosen = best_valid(options, det_names) if use_repair else None
    if chosen is None:
        chosen = [o[0][0] for o in options]
    return [Det(d.x1, d.y1, d.x2, d.y2, d.conf, c) for d, c in zip(kept, chosen)]

ROOT = Path(__file__).parent


def score(pred: list[str], gt: list[str]):
    p, g = Counter(pred), Counter(gt)
    ok = sum((p & g).values())
    return ok, len(pred) - ok, len(gt) - ok, p - g, g - p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(ROOT / "runs/mahjong_y11n_v2/weights/best.pt"))
    ap.add_argument("--images", default=str(ROOT / "Answer"))
    ap.add_argument("--truth", default=str(ROOT / "data/real_test/answer_truth.json"))
    ap.add_argument("--conf", type=float, default=0.3)
    ap.add_argument("--cls-model", default=str(ROOT / "runs/tile_cls/weights/best.pt"))
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--save", action="store_true", help="simpan gambar hasil postprocess ke runs/real_eval")
    a = ap.parse_args()

    truth = {k: v for k, v in json.loads(Path(a.truth).read_text(encoding="utf-8")).items() if not k.startswith("_")}
    bad = [k for k, v in truth.items() if not is_valid_hand(v)]
    assert not bad, f"kunci jawaban bukan tangan valid: {bad}"
    model = YOLO(a.model)
    names = model.names
    variants = {
        "baseline (NMS per kelas)": lambda d: [x for x in d if x.conf >= a.conf],
        "agnostic NMS": lambda d: agnostic_nms([x for x in d if x.conf >= a.conf], 0.5),
        "agnostic + filter deretan": lambda d: postprocess(d, conf=a.conf),
        "+ perbaikan tangan valid": lambda d: repair(postprocess(d, conf=a.conf), d, names),
    }
    if Path(a.cls_model).exists():
        cls_model = YOLO(a.cls_model)
        variants["2 tahap (classifier)"] = lambda d: two_stage(cls_model, cur["img"], d, names, a.conf, False)
        variants["2 tahap + perbaikan"] = lambda d: two_stage(cls_model, cur["img"], d, names, a.conf, True)
    cur = {}
    totals = {v: [0, 0, 0, 0] for v in variants}
    out_dir = ROOT / "runs" / "real_eval"
    if a.save:
        out_dir.mkdir(parents=True, exist_ok=True)

    for r in model.predict(a.images, conf=0.05, iou=0.5, imgsz=a.imgsz, device=0, stream=True, verbose=False):
        fn = Path(r.path).name
        if fn not in truth:
            continue
        raw = from_ultralytics(r)
        cur["img"] = r.orig_img
        print(f"\n{fn}")
        for v, f in variants.items():
            dets = f(raw)
            pred = [names[d.cls] for d in dets]
            ok, fp, fneg, extra, missing = score(pred, truth[fn])
            t = totals[v]
            t[0] += ok; t[1] += fp; t[2] += fneg; t[3] += (fp == 0 and fneg == 0)
            msg = "TEPAT" if fp == fneg == 0 else f"lebih {dict(extra)} kurang {dict(missing)}"
            print(f"  {v:28s} {len(pred):2d} tile  {msg}")
            if a.save and v == list(variants)[-1]:
                img = r.orig_img.copy()
                for d in dets:
                    cv2.rectangle(img, (int(d.x1), int(d.y1)), (int(d.x2), int(d.y2)), (0, 200, 0), 6)
                    cv2.putText(img, names[d.cls], (int(d.x1), int(d.y1) - 10), cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 0, 255), 5)
                cv2.imwrite(str(out_dir / fn), img)

    n_gt = sum(len(v) for v in truth.values())
    print(f"\nRingkasan ({len(truth)} foto, {n_gt} tile):")
    for v, (ok, fp, fneg, exact) in totals.items():
        prec = ok / max(1, ok + fp)
        print(f"  {v:28s} benar {ok}/{n_gt} (recall {ok / n_gt:.1%}), precision {prec:.1%}, "
              f"tangan tepat {exact}/{len(truth)}")


if __name__ == "__main__":
    main()
