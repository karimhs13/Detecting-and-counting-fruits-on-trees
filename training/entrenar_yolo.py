"""Entrena YOLO11l-seg con la receta de `weights/best.pt`.

    python entrenar_yolo.py <data.yaml> <carpeta_runs> <nombre> [--modelo yolo11l-seg.pt] [--lote 2] [--rapido]

Sin fotos reservadas, la época no se elige por validación: se usa `last.pt` (en el entrenamiento de 160 fotos la
última época quedó a 0,23 de mAP de la mejor, dentro del ruido).
"""

import argparse
from pathlib import Path

from ultralytics import YOLO

RECETA = dict(imgsz=1280, epochs=120, optimizer="auto", patience=0, seed=0, deterministic=False, max_det=300,
              cos_lr=True, close_mosaic=15, hsv_h=0.01, hsv_s=0.6, hsv_v=0.5, degrees=10.0, translate=0.1,
              scale=0.5, shear=2.0, fliplr=0.5, flipud=0.0, mosaic=1.0, mixup=0.0, copy_paste=0.0,
              overlap_mask=True, mask_ratio=4, plots=True, val=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("runs", type=Path)
    parser.add_argument("nombre")
    parser.add_argument("--modelo", default="yolo11l-seg.pt", help="pesos de partida, p. ej. yolo26l-seg.pt")
    parser.add_argument("--lote", type=int, default=2)
    parser.add_argument("--rapido", action="store_true", help="1 época a 320 px: solo comprueba que arranca")
    args = parser.parse_args()
    receta = RECETA | (dict(imgsz=320, epochs=1, close_mosaic=0, plots=False) if args.rapido else {})
    YOLO(args.modelo).train(data=str(args.data), batch=args.lote, device=0, workers=4,
                                 project=str(args.runs), name=args.nombre, exist_ok=False, **receta)
    print("TERMINADO", args.runs / args.nombre / "weights" / "last.pt", flush=True)


if __name__ == "__main__":
    main()
