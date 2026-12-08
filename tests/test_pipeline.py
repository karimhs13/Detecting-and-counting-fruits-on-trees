"""Regresiones de la fusión de las dos pasadas de YOLO."""

from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pycocotools import mask as mask_utils
import torch

from src import refinador as R
from src.pipeline import mask_iou_matrix, merge_passes
from src.refinador import codificar


def detection(x, score, category=1):
    mask = np.zeros((20, 40), bool)
    mask[5:15, x:x + 10] = True
    return {"category_id": category, "score": score, "segmentation": codificar(mask)}


class TestMerge(unittest.TestCase):
    def test_agreement_averages_and_single_hits_are_halved(self):
        merged = merge_passes([[detection(0, 0.8), detection(25, 0.6)], [detection(0, 0.4, 2)]])
        self.assertEqual([round(d["score"], 3) for d in merged], [0.6, 0.3])
        self.assertEqual({d["category_id"] for d in merged}, {1})

    def test_one_pass_is_unchanged(self):
        dets = [detection(0, 0.8), detection(1, 0.7)]
        self.assertEqual(merge_passes([dets]), dets)


class TestMergeArrays(unittest.TestCase):
    """La fusión con máscaras en memoria (pipeline) debe dar lo mismo que con RLE (experimentos)."""

    def test_same_as_rle(self):
        rng = np.random.default_rng(1)
        passes = []
        for _ in range(2):
            dets = []
            for _ in range(12):
                m = np.zeros((60, 80), bool)
                y, x = rng.integers(0, 50), rng.integers(0, 70)
                m[y:y + rng.integers(2, 12), x:x + rng.integers(2, 12)] = True
                dets.append({"mask": m, "category_id": int(rng.integers(1, 5)), "score": float(rng.random())})
            passes.append(dets)
        masks = [d["mask"] for p in passes for d in p]
        rles = [codificar(m) for m in masks]
        np.testing.assert_allclose(mask_iou_matrix(masks),
                                   mask_utils.iou([R.rle_bytes(r) for r in rles], [R.rle_bytes(r) for r in rles],
                                                  [0] * len(rles)))
        with_rle = [[{k: v for k, v in d.items() if k != "mask"} | {"segmentation": codificar(d["mask"])} for d in p]
                    for p in passes]
        a, b = merge_passes(passes), merge_passes(with_rle)
        self.assertEqual([(d["category_id"], d["score"]) for d in a], [(d["category_id"], d["score"]) for d in b])
        self.assertEqual([codificar(d["mask"]) for d in a], [d["segmentation"] for d in b])


class TestRefineWithoutRle(unittest.TestCase):
    """El camino del pipeline (arrays) debe dar lo mismo que el anterior (RLE + componer)."""

    def test_same_masks_as_rle_path(self):
        rng = np.random.default_rng(0)
        rgb = rng.integers(0, 255, (90, 120, 3), dtype=np.uint8)
        masks = []
        for y, x, h, w in [(0, 0, 8, 12), (40, 50, 20, 30), (85, 110, 5, 10), (30, 5, 3, 3)]:
            m = np.zeros((90, 120), bool)
            m[y:y + h, x:x + w] = True
            masks.append(m)
        masks[1][45:48, 90:100] = True   # un segundo trozo separado
        torch.manual_seed(0)
        model = R.RefinadorUNet(False, "resnet18").eval()
        rles = [codificar(m) for m in masks]

        cajas, imgs, recortes = R.recortes_imagen(rgb, rles)
        cajas2, imgs2, recortes2 = R.recortes_imagen(rgb, masks)
        np.testing.assert_array_equal(cajas, cajas2)
        np.testing.assert_array_equal(imgs, imgs2)
        np.testing.assert_array_equal(recortes, recortes2)

        probs = R.predecir(model, imgs, recortes, "cpu")
        probs[3] = 0   # el refinador borra esta: se conserva la de YOLO
        antes = R.componer([{"segmentation": r} for r in rles], cajas, probs, 90, 120)
        despues = R.mascaras_refinadas(masks, cajas, probs, 90, 120)
        for a, b in zip(antes, despues):
            np.testing.assert_array_equal(mask_utils.decode(R.rle_bytes(a["segmentation"])).astype(bool), b)
        self.assertEqual(despues[3].tolist(), masks[3].tolist())


if __name__ == "__main__":
    unittest.main()
