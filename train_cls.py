"""Train classifier tile (tahap 2) di crop sintetis dari synth/make_crops.py.

Pakai:  .venv\\Scripts\\python train_cls.py [--epochs 20] [--imgsz 128]
"""
import argparse
from pathlib import Path

from ultralytics import YOLO

ROOT = Path(__file__).parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="yolo11n-cls.pt")
    ap.add_argument("--data", default=str(ROOT / "data" / "crops"))
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--imgsz", type=int, default=128)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--name", default="tile_cls")
    a = ap.parse_args()
    YOLO(a.model).train(
        data=a.data,
        epochs=a.epochs,
        imgsz=a.imgsz,
        batch=a.batch,
        workers=a.workers,
        device=0,
        project=str(ROOT / "runs"),
        name=a.name,
        exist_ok=True,
        patience=6,
        fliplr=0.0,  # angka/karakter tidak boleh dicerminkan
        flipud=0.0,
        scale=0.1,  # RandomResizedCrop luas 0.9..1: jangan potong pola tile
        erasing=0.1,
        hsv_h=0.01,
        cache=False,
        plots=True,
    )


if __name__ == "__main__":
    main()
