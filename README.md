# Detección y segmentación de frutos en árboles

Dada una foto de un árbol, devuelve por cada fruto visible una máscara de instancia, la especie (naranja, manzana, pera o limón) y una confianza.

## Método

1. **YOLO11l-seg** a 2048 px sobre la foto y sobre su volteo horizontal; las máscaras que coinciden (IoU > 0,6) se fusionan.
2. **Refinador de máscaras**: U-Net con codificador ConvNeXt-tiny que corrige cada máscara sobre un recorte de 128 px.
3. **Confianza** = score × estabilidad⁴, siendo la estabilidad el IoU entre las máscaras del recorte normal y volteado.
4. **Voto de especie** por imagen (se asume una especie por árbol; `--no-vote` lo desactiva).

AP de máscara (COCO, IoU 0,50 a 0,95) en validación: **52,21**, entrenando con 160 fotos y validando en 40 que comparten árboles con ellas. Los pesos incluidos se reentrenaron con las 200 fotos, así que no tienen validación propia.

## Uso

Con Python 3.12:

```bash
python -m pip install -r requirements.txt
python main.py detect --input <carpeta> --output predicciones.json --device cpu   # o cuda, mps
```

La carpeta de entrada contiene `images/` e `images.json`:

```json
{"images": [{"id": 1, "file_name": "arbol.jpg", "width": 1280, "height": 960}]}
```

La salida es una lista de detecciones con `image_id`, `category_id` (1 naranja, 2 manzana, 3 pera, 4 limón), `score` y `segmentation` (COCO RLE comprimido).

## Estructura

- `main.py`: línea de órdenes.
- `src/`: detector, pipeline y refinador (incluye sus funciones de entrenamiento).
- `training/`: entrenamiento de YOLO y conversión de máscaras COCO a etiquetas YOLO. El dataset no se incluye.
- `weights/`: pesos entrenados.
- `tests/`: `python -m unittest discover -s tests`

## Créditos

[Ultralytics YOLO11](https://github.com/ultralytics/ultralytics) (AGPL-3.0), ConvNeXt-tiny de [torchvision](https://pytorch.org/vision/stable/models/convnext.html) y [pycocotools](https://github.com/ppwwyyxx/cocoapi).
