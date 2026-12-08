"""Pipeline: YOLO11l (foto normal y volteada, fusionadas) → refinador de máscaras → confianza.

La pasada volteada vale +0,69 AP en validación (52,21 frente a 51,52) y, sin pasar las máscaras por RLE, cabe en
el tiempo en T4."""

from time import perf_counter

import numpy as np
import torch
from pycocotools import mask as mask_utils

from src import refinador as R
from src.detector import IMAGE_SIZE, MAX_DETECTIONS, NUM_SPECIES, FruitDetector

FUSION_IOU = 0.6          # a partir de este solape, dos máscaras de pasadas distintas son el mismo fruto
STABILITY_POWER = 4


def mask_iou_matrix(masks):
    """IoU entre todas las máscaras booleanas (N, H, W) sin codificarlas: solo mide los pares cuyas cajas se tocan."""
    boxes = np.array([R.caja_mascara(m) for m in masks], dtype=np.int64)   # x, y, w, h
    x0, y0 = boxes[:, 0], boxes[:, 1]
    x1, y1 = x0 + boxes[:, 2], y0 + boxes[:, 3]
    areas = np.array([np.count_nonzero(m[y:y + h, x:x + w]) for m, (x, y, w, h) in zip(masks, boxes)])
    touch = (np.maximum(x0[:, None], x0) < np.minimum(x1[:, None], x1)) & \
            (np.maximum(y0[:, None], y0) < np.minimum(y1[:, None], y1))
    iou = np.eye(len(masks))
    for a, b in zip(*np.nonzero(np.triu(touch, 1))):
        window = np.s_[max(y0[a], y0[b]):min(y1[a], y1[b]), max(x0[a], x0[b]):min(x1[a], x1[b])]
        inter = np.count_nonzero(masks[a][window] & masks[b][window])
        iou[a, b] = iou[b, a] = inter / max(areas[a] + areas[b] - inter, 1)
    return iou


def merge_passes(passes, species_vote=True):
    """Agrupa las máscaras que solapan. Se queda la de más confianza; el score del grupo es la suma del
    mejor score de cada pasada entre el número de pasadas, así que premia que las pasadas coincidan.
    Cada detección lleva su máscara como RLE en "segmentation" o como array booleano en "mask"."""
    pooled = sorted(((det, source) for source, dets in enumerate(passes) for det in dets),
                    key=lambda item: -item[0]["score"])
    if len(passes) == 1 or not pooled:
        return [det for det, _ in pooled]
    if "mask" in pooled[0][0]:
        iou = mask_iou_matrix([det["mask"] for det, _ in pooled])
    else:
        rles = [R.rle_bytes(det["segmentation"]) for det, _ in pooled]
        iou = mask_utils.iou(rles, rles, [0] * len(rles))
    free = np.ones(len(pooled), bool)
    merged = []
    for k, (det, _) in enumerate(pooled):
        if not free[k]:
            continue
        group = np.union1d(np.flatnonzero(free & (iou[k] > FUSION_IOU)), [k])
        free[group] = False
        best = {}
        for j in group:
            other, source = pooled[j]
            best[source] = max(best.get(source, 0), other["score"])
        merged.append(dict(det, score=float(sum(best.values()) / len(passes))))
    merged.sort(key=lambda det: -det["score"])
    if species_vote:
        votes = np.zeros(NUM_SPECIES + 1)
        for det in merged:
            votes[det["category_id"]] += det["score"]
        merged = [dict(det, category_id=int(votes.argmax())) for det in merged]
    return merged[:MAX_DETECTIONS]


def mask_stability(a, b):
    """IoU por detección entre dos pilas de máscaras binarias (N, L, L)."""
    return (a & b).sum((1, 2)) / np.maximum((a | b).sum((1, 2)), 1)


class FruitPipeline:
    """Se usa igual que FruitDetector: pipeline(ruta) devuelve (máscara, categoría, score)."""

    def __init__(self, weights, refiner_weights, device="cuda", imgsz=IMAGE_SIZE, species_vote=True):
        self.detector = FruitDetector(weights, device, imgsz, species_vote=species_vote)
        self.device, self.imgsz = self.detector.device, self.detector.imgsz
        self.refiner = R.cargar_refinador(refiner_weights, self.device)
        self.seconds = {"leer": 0.0, "yolo": 0.0, "refinar": 0.0}   # para ver dónde va el tiempo

    def _refine(self, rgb, masks):
        """Máscaras nuevas (media del recorte normal y volteado) y estabilidad, sin pasar por RLE."""
        model = self.refiner
        boxes, crops, crop_masks = R.recortes_imagen(rgb, masks, model.lado, model.contexto, model.lado_min)
        normal = R.predecir(model, crops, crop_masks, self.device)
        flipped = R.predecir(model, crops[:, :, ::-1], crop_masks[:, :, ::-1], self.device)[:, :, ::-1]
        refined = R.mascaras_refinadas(masks, boxes, (normal + flipped) / 2, *rgb.shape[:2])
        return refined, mask_stability(normal >= 0.5, flipped >= 0.5)

    def _tick(self, stage, started):
        now = perf_counter()
        self.seconds[stage] += now - started
        return now

    @torch.inference_mode()
    def __call__(self, image_path):
        t = perf_counter()
        rgb = R.leer_rgb(image_path)
        bgr = np.ascontiguousarray(rgb[:, :, ::-1])
        t = self._tick("leer", t)
        normal = self.detector(bgr)
        # Pasada con la foto volteada; sus máscaras se devuelven a la orientación original.
        flipped = [(np.ascontiguousarray(mask[:, ::-1]), category, score)
                   for mask, category, score in self.detector(np.ascontiguousarray(bgr[:, ::-1]))]
        as_dicts = lambda dets: [{"mask": m, "category_id": c, "score": s} for m, c, s in dets]
        merged = merge_passes([as_dicts(normal), as_dicts(flipped)], self.detector.species_vote)
        t = self._tick("yolo", t)
        if not merged:
            return []
        masks = [det["mask"] for det in merged]
        categories = [det["category_id"] for det in merged]
        scores = [det["score"] for det in merged]
        refined, stability = self._refine(rgb, masks)
        self._tick("refinar", t)
        # Confianza: score × estabilidad^4 (el refinador duda si el recorte volteado da otra máscara).
        return [(mask, category, float(score * value ** STABILITY_POWER))
                for mask, category, score, value in zip(refined, categories, scores, stability)]
