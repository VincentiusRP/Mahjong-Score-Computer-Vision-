"""Train YOLO tile detector di dataset sintetis, lalu export ke TFLite untuk Flutter.

Pakai:  .venv\\Scripts\\python train.py [--epochs 100] [--model yolo11n.pt] [--batch 16]
Fine-tune: .venv\\Scripts\\python train.py --model runs/mahjong_y11n/weights/best.pt \\
           --data data/synthetic_v2/data.yaml --epochs 40 --lr0 0.002 --warmup 1 --name mahjong_y11n_v2
"""
import argparse
from pathlib import Path

from ultralytics import YOLO

ROOT = Path(__file__).parent
DATA = ROOT / "data" / "synthetic_v2" / "data.yaml"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="yolo11n.pt")  # nano: cukup ringan untuk HP
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=16)  # aman untuk VRAM 6 GB
    ap.add_argument("--name", default="mahjong_y11n")
    ap.add_argument("--data", default=str(DATA))
    ap.add_argument("--lr0", type=float, default=0.01)  # fine-tune dari best.pt: pakai ~0.002
    ap.add_argument("--warmup", type=float, default=3.0)
    ap.add_argument("--workers", type=int, default=2)  # RAM 11.7 GB: 4 worker sempat bikin low RAM
    ap.add_argument("--export", action="store_true", help="export TFLite setelah training")
    args = ap.parse_args()

    model = YOLO(args.model)
    model.train(
        data=args.data,
        lr0=args.lr0,
        warmup_epochs=args.warmup,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=0,
        workers=args.workers,
        project=str(ROOT / "runs"),
        name=args.name,
        patience=20,
        # Tile punya orientasi & simetri spesifik: jangan flip (angka/huruf jadi terbalik).
        fliplr=0.0,
        flipud=0.0,
        degrees=5.0,
        hsv_h=0.01,
        mosaic=1.0,
        close_mosaic=10,
        cache=False,  # RAM 11.7 GB tidak cukup untuk cache 6000 gambar
        plots=True,
    )

    if args.export:
        best = ROOT / "runs" / args.name / "weights" / "best.pt"
        YOLO(str(best)).export(format="tflite", imgsz=args.imgsz)


if __name__ == "__main__":
    main()
