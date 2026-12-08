"""Refinador de máscaras: una red pequeña corrige la máscara de cada detección de YOLO.

La red ve un recorte cuadrado alrededor de la detección (RGB + máscara de YOLO) y devuelve
la máscara de los píxeles visibles del fruto central. La especie y la confianza no cambian.

Flujo por imagen:
    cajas, imgs, mascaras = recortes_imagen(imagen, rles)
    probs = predecir(modelo, imgs, mascaras, dispositivo)
    detecciones_nuevas = componer(detecciones, cajas, probs, alto, ancho)
"""

import time

import cv2
import numpy as np
import torch
from pycocotools import mask as mask_utils
from torch import nn
import torch.nn.functional as F
import torchvision

LADO = 128        # lado en píxeles del recorte que ve la red
CONTEXTO = 2.0    # lado del recorte = CONTEXTO × lado mayor de la caja de la máscara
LADO_MIN = 24     # px de la foto original: el 50 % de los frutos mide menos de 13 px de lado
MEDIA = (0.485, 0.456, 0.406)   # normalización de ImageNet, la del codificador preentrenado
DESVIACION = (0.229, 0.224, 0.225)


# ---------------------------------------------------------------- RLE e imágenes

def rle_bytes(rle):
    """pycocotools necesita `counts` en bytes; el JSON los guarda como texto."""
    counts = rle["counts"]
    return {"size": list(rle["size"]), "counts": counts.encode("ascii") if isinstance(counts, str) else counts}


def rle_texto(rle):
    counts = rle["counts"]
    return {"size": list(rle["size"]), "counts": counts.decode("ascii") if isinstance(counts, bytes) else counts}


def codificar(mascara):
    return rle_texto(mask_utils.encode(np.asfortranarray(mascara.astype(np.uint8))))


def leer_rgb(ruta):
    imagen = cv2.imread(str(ruta), cv2.IMREAD_COLOR)
    if imagen is None:
        raise FileNotFoundError(f"No se puede leer {ruta}")
    return cv2.cvtColor(imagen, cv2.COLOR_BGR2RGB)


# ---------------------------------------------------------------- Geometría del recorte

def caja_recorte(caja_xywh, contexto=CONTEXTO, lado_min=LADO_MIN, desplazamiento=(0.0, 0.0)):
    """Cuadrado (x0, y0, lado) en píxeles enteros centrado en la caja de la máscara."""
    x, y, w, h = (float(v) for v in caja_xywh)
    lado = max(int(round(contexto * max(w, h))), lado_min)
    cx = x + w / 2 + desplazamiento[0] * lado
    cy = y + h / 2 + desplazamiento[1] * lado
    return int(round(cx - lado / 2)), int(round(cy - lado / 2)), lado


def recortar(arr, x0, y0, lado):
    """Recorte cuadrado; lo que cae fuera de la foto se rellena con ceros."""
    alto, ancho = arr.shape[:2]
    salida = np.zeros((lado, lado) + arr.shape[2:], arr.dtype)
    xa, ya, xb, yb = max(x0, 0), max(y0, 0), min(x0 + lado, ancho), min(y0 + lado, alto)
    if xa < xb and ya < yb:
        salida[ya - y0:yb - y0, xa - x0:xb - x0] = arr[ya:yb, xa:xb]
    return salida


def redimensionar(arr, lado):
    # INTER_AREA al reducir evita el aliasing; al ampliar, bilineal. Ambos usan centros de píxel,
    # así que ida y vuelta conservan la posición (lo comprueba refinador_1_prueba_sin_red).
    interpolacion = cv2.INTER_AREA if arr.shape[0] > lado else cv2.INTER_LINEAR
    return cv2.resize(arr, (lado, lado), interpolation=interpolacion)


def preparar_recorte(imagen, mascara, caja, lado_red=LADO):
    """Recorte RGB uint8 y máscara float32 (suave tras reescalar) a lado_red × lado_red."""
    x0, y0, lado = caja
    img = redimensionar(recortar(imagen, x0, y0, lado), lado_red)
    m = redimensionar(recortar(mascara, x0, y0, lado).astype(np.float32), lado_red)
    return img, m


def prob_en_caja(prob, caja, ref):
    """Probabilidad del recorte `caja` sobre la rejilla (en píxeles de la foto) del recorte `ref`; 0 fuera de `caja`."""
    x0, y0, lado = caja
    xr, yr, lado_ref = ref
    p = redimensionar(prob.astype(np.float32), lado)
    salida = np.zeros((lado_ref, lado_ref), np.float32)
    xa, ya, xb, yb = max(x0, xr), max(y0, yr), min(x0 + lado, xr + lado_ref), min(y0 + lado, yr + lado_ref)
    if xa < xb and ya < yb:
        salida[ya - yr:yb - yr, xa - xr:xb - xr] = p[ya - y0:yb - y0, xa - x0:xb - x0]
    return salida


def pegar(prob, caja, alto, ancho, umbral=0.5):
    """Devuelve la probabilidad del recorte a la foto original y la binariza."""
    x0, y0, lado = caja
    p = prob_en_caja(prob, caja, caja) >= umbral
    salida = np.zeros((alto, ancho), np.uint8)
    xa, ya, xb, yb = max(x0, 0), max(y0, 0), min(x0 + lado, ancho), min(y0 + lado, alto)
    if xa < xb and ya < yb:
        salida[ya:yb, xa:xb] = p[ya - y0:yb - y0, xa - x0:xb - x0]
    return salida


def caja_mascara(mascara):
    """Caja (x, y, ancho, alto) de una máscara: RLE (dict) o array booleano/uint8 de la foto entera."""
    if isinstance(mascara, dict):
        return mask_utils.toBbox(rle_bytes(mascara))
    return cv2.boundingRect(np.ascontiguousarray(mascara).view(np.uint8))


def recortes_imagen(imagen, mascaras, lado_red=LADO, contexto=CONTEXTO, lado_min=LADO_MIN, desplazamiento=(0.0, 0.0)):
    """Cajas (N, 3), recortes RGB (N, L, L, 3) y máscaras (N, L, L) de todas las detecciones.

    `mascaras`: RLE (dict) o arrays de la foto entera. Con arrays no se decodifica nada: es lo que usa el pipeline.
    """
    cajas, imgs, recortes_m = [], [], []
    for mascara in mascaras:
        if isinstance(mascara, dict):
            mascara = mask_utils.decode(rle_bytes(mascara))
        caja = caja_recorte(caja_mascara(mascara), contexto, lado_min, desplazamiento)
        img, m = preparar_recorte(imagen, mascara, caja, lado_red)
        cajas.append(caja)
        imgs.append(img)
        recortes_m.append(m)
    if not cajas:
        return (np.zeros((0, 3), int), np.zeros((0, lado_red, lado_red, 3), np.uint8),
                np.zeros((0, lado_red, lado_red), np.float32))
    return np.array(cajas), np.stack(imgs), np.stack(recortes_m)


def mascaras_refinadas(originales, cajas, probs, alto, ancho, umbral=0.5):
    """Máscaras booleanas de la foto entera; si la nueva queda vacía, conserva la original."""
    salida = []
    for original, caja, prob in zip(originales, cajas, probs):
        nueva = pegar(prob, caja, alto, ancho, umbral).view(bool)
        salida.append(nueva if nueva.any() else original)
    return salida


def componer(detecciones, cajas, probs, alto, ancho, umbral=0.5):
    """Detecciones con la máscara nueva; si la nueva queda vacía, conserva la original."""
    salida = []
    for deteccion, caja, prob in zip(detecciones, cajas, probs):
        mascara = pegar(prob, caja, alto, ancho, umbral)
        segmentacion = codificar(mascara) if mascara.any() else deteccion["segmentation"]
        salida.append(dict(deteccion, segmentation=segmentacion))
    return salida


# ---------------------------------------------------------------- Red

def _bloque(entrada, salida):
    return nn.Sequential(
        nn.Conv2d(entrada, salida, 3, padding=1, bias=False), nn.BatchNorm2d(salida), nn.ReLU(inplace=True),
        nn.Conv2d(salida, salida, 3, padding=1, bias=False), nn.BatchNorm2d(salida), nn.ReLU(inplace=True))


class _Sube(nn.Module):
    def __init__(self, entrada, atajo, salida):
        super().__init__()
        self.bloque = _bloque(entrada + atajo, salida)

    def forward(self, x, atajo):
        x = F.interpolate(x, size=atajo.shape[-2:], mode="bilinear", align_corners=False)
        return self.bloque(torch.cat([x, atajo], 1))


class RefinadorUNet(nn.Module):
    """U-Net con codificador ResNet-18 (ImageNet) hasta 1/16 y un atajo a resolución completa.

    Entrada: (N, 4, L, L) en [0, 1] = RGB + máscara de YOLO. Salida: logits (N, 1, L, L).
    El atajo a resolución completa lleva la máscara de entrada sin reducir, para que el borde
    fino no dependa solo de las capas a 1/2 y 1/4.
    """

    def __init__(self, preentrenado=True, codificador="resnet18", ancho_fino=32, residual=False, compuerta=False):
        super().__init__()
        if compuerta and not residual:
            raise ValueError("La compuerta escala la corrección: necesita residual=True")
        # resnet18 y resnet34 tienen los mismos canales por etapa (64, 128, 256).
        if codificador not in ("resnet18", "resnet34", "convnext_tiny"):
            raise ValueError(f"Codificador no soportado: {codificador}")
        pesos = "IMAGENET1K_V1" if preentrenado else None
        base = getattr(torchvision.models, codificador)(weights=pesos)
        es_convnext = codificador == "convnext_tiny"
        original = base.features[0][0] if es_convnext else base.conv1
        conv1 = (nn.Conv2d(4, 96, 4, 4) if es_convnext else nn.Conv2d(4, 64, 7, 2, 3, bias=False))
        with torch.no_grad():
            conv1.weight[:, :3] = original.weight
            conv1.weight[:, 3:] = original.weight.mean(1, keepdim=True)
            if es_convnext:
                conv1.bias.copy_(original.bias)
        if es_convnext:   # no tiene etapa a 1/2: la pone una convolución propia
            base.features[0][0] = conv1
            self.capa0 = nn.Sequential(
                nn.Conv2d(4, 64, 3, 2, 1, bias=False), nn.BatchNorm2d(64), nn.ReLU(inplace=True))
            self.capa1 = base.features[0:2]   # 1/4, 96
            self.capa2 = base.features[2:4]   # 1/8, 192
            self.capa3 = base.features[4:6]   # 1/16, 384
            c1, c2, c3 = 96, 192, 384
        else:
            self.capa0 = nn.Sequential(conv1, base.bn1, base.relu)   # 1/2, 64
            self.capa1 = nn.Sequential(base.maxpool, base.layer1)     # 1/4, 64
            self.capa2 = base.layer2                                  # 1/8, 128
            self.capa3 = base.layer3                                  # 1/16, 256
            c1, c2, c3 = 64, 128, 256
        self.es_convnext = es_convnext
        self.tallo = _bloque(4, ancho_fino)                           # 1/1
        self.sube3 = _Sube(c3, c2, 128)
        self.sube2 = _Sube(128, c1, 64)
        self.sube1 = _Sube(64, 64, 64)
        self.sube0 = _Sube(64, ancho_fino, ancho_fino)
        self.salida = nn.Conv2d(ancho_fino, 1, 1)
        # Residual: logits = alfa · máscara de YOLO + corrección. Con la corrección a cero al empezar, la red
        # devuelve la entrada y solo aprende a cambiar lo que está mal (sin esto, estropea máscaras buenas).
        self.residual, self.usa_compuerta = residual, compuerta
        if residual:
            self.alfa = nn.Parameter(torch.tensor(4.0))
            nn.init.zeros_(self.salida.weight)
            nn.init.zeros_(self.salida.bias)
        if compuerta:   # por fruto: cuánto aplicar la corrección (0 = dejar la de YOLO); empieza en 0,5
            self.compuerta = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(c3, 64),
                                           nn.ReLU(inplace=True), nn.Linear(64, 1))
        self.lado, self.contexto, self.lado_min = LADO, CONTEXTO, LADO_MIN
        self.register_buffer("media", torch.tensor(MEDIA).view(1, 3, 1, 1))
        self.register_buffer("desviacion", torch.tensor(DESVIACION).view(1, 3, 1, 1))

    def forward(self, x, rasgos=False):
        """Logits (N, 1, L, L); con rasgos=True, también los rasgos del decodificador a 1/4 (N, 64, L/4, L/4)."""
        x = torch.cat([(x[:, :3] - self.media) / self.desviacion, (x[:, 3:] - 0.5) * 2], 1)
        t = self.tallo(x)
        c0 = self.capa0(x)
        c1 = self.capa1(x if self.es_convnext else c0)
        c2 = self.capa2(c1)
        c3 = self.capa3(c2)
        y = self.sube3(c3, c2)
        cuarto = self.sube2(y, c1)
        y = self.sube1(cuarto, c0)
        y = self.sube0(y, t)
        logits = self.salida(y)
        if self.usa_compuerta:
            logits = logits * torch.sigmoid(self.compuerta(c3))[:, :, None, None]
        if self.residual:
            logits = logits + self.alfa * x[:, 3:]   # x[:, 3:] = máscara de YOLO en [-1, 1]
        return (logits, cuarto) if rasgos else logits


def a_tensor(imgs, mascaras, dispositivo):
    """Recortes numpy → tensor (N, 4, L, L) en [0, 1]."""
    img = torch.from_numpy(np.ascontiguousarray(imgs)).to(dispositivo).permute(0, 3, 1, 2).float() / 255
    m = torch.from_numpy(np.ascontiguousarray(mascaras, dtype=np.float32)).to(dispositivo)[:, None]
    return torch.cat([img, m], 1)


@torch.inference_mode()
def predecir(modelo, imgs, mascaras, dispositivo, lote=128):
    """Probabilidades (N, L, L) de la red para todos los recortes, por lotes."""
    # float16 en CUDA: la RTX 2060 de la evaluación lo acelera con sus tensor cores.
    en_cuda = str(dispositivo).startswith("cuda")
    salidas = []
    for i in range(0, len(imgs), lote):
        with torch.autocast("cuda", dtype=torch.float16, enabled=en_cuda):
            logits = modelo(a_tensor(imgs[i:i + lote], mascaras[i:i + lote], dispositivo))
        salidas.append(torch.sigmoid(logits.float()).squeeze(1).cpu().numpy())
    return np.concatenate(salidas) if salidas else np.zeros_like(mascaras)


# ---------------------------------------------------------------- Calidad de la máscara

class CabezalCalidad(nn.Module):
    """Predice el IoU de la máscara refinada con su fruto (0 si no hay fruto), al estilo de Mask Scoring R-CNN.

    Sustituye a score × estabilidad^4 como confianza. Ve los rasgos del decodificador del refinador a 1/4
    (dónde y cómo de nítido es el borde), tres mapas (probabilidad media, máscara de YOLO y desacuerdo entre
    el recorte normal y el volteado) y N_ESCALARES números por detección (ver `pasar_con_calidad`).
    """

    N_ESCALARES = 6

    def __init__(self, canales=64):
        super().__init__()
        self.convs = nn.Sequential(
            nn.Conv2d(canales + 3, 128, 3, padding=1, bias=False), nn.BatchNorm2d(128), nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, 3, 2, 1, bias=False), nn.BatchNorm2d(128), nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, 3, 2, 1, bias=False), nn.BatchNorm2d(128), nn.ReLU(inplace=True))
        self.mlp = nn.Sequential(nn.Linear(256 + self.N_ESCALARES, 128), nn.ReLU(inplace=True), nn.Linear(128, 1))

    def forward(self, mapas, escalares):
        y = self.convs(mapas)
        return self.mlp(torch.cat([y.mean((2, 3)), y.amax((2, 3)), escalares], 1)).squeeze(1)   # logit del IoU


def pasar_con_calidad(modelo, x, scores, lados):
    """Pasada normal y volteada del refinador sobre x (N, 4, L, L) y entradas del cabezal de calidad.

    `scores` (confianza de YOLO) y `lados` (lado mayor de la caja en píxeles de la foto) son de cada detección.
    Devuelve (probabilidad media (N, L, L), mapas, escalares, estabilidad); mapas y escalares en float32.
    """
    logits_n, rasgos = modelo(x, rasgos=True)
    pn = torch.sigmoid(logits_n.float())
    ph = torch.sigmoid(modelo(x.flip(3)).float()).flip(3)
    p = (pn + ph) / 2
    dentro = p >= 0.5
    m = x[:, 3:].float()
    mapas = torch.cat([rasgos.float(), F.adaptive_avg_pool2d(torch.cat([p, m, (pn - ph).abs()], 1),
                                                             rasgos.shape[-2:])], 1)
    estabilidad = _iou_binaria(pn >= 0.5, ph >= 0.5)
    como_tensor = lambda v: torch.as_tensor(v, dtype=torch.float32, device=x.device).reshape(-1)
    escalares = torch.stack([
        estabilidad,
        (p * dentro).sum((1, 2, 3)) / dentro.sum((1, 2, 3)).clamp(min=1),   # seguridad media dentro
        _iou_binaria(m >= 0.5, dentro),                                       # acuerdo con YOLO
        dentro.float().mean((1, 2, 3)),                                       # fracción del recorte
        torch.log(como_tensor(scores).clamp(min=1e-4)) / 7,
        torch.log(como_tensor(lados).clamp(min=1)) / 6], 1)
    return p.squeeze(1), mapas, escalares, estabilidad


@torch.inference_mode()
def predecir_con_calidad(modelo, cabezal, imgs, mascaras, scores, lados, dispositivo, lote=128):
    """(probabilidad media normal/volteado (N, L, L), IoU predicho (N,), estabilidad (N,)) por lotes."""
    en_cuda = str(dispositivo).startswith("cuda")
    salidas = []
    for i in range(0, len(imgs), lote):
        x = a_tensor(imgs[i:i + lote], mascaras[i:i + lote], dispositivo)
        with torch.autocast("cuda", dtype=torch.float16, enabled=en_cuda):
            p, mapas, escalares, estabilidad = pasar_con_calidad(modelo, x, scores[i:i + lote], lados[i:i + lote])
        iou = torch.sigmoid(cabezal(mapas, escalares))   # fuera de autocast: el cabezal va en float32
        salidas.append([v.cpu().numpy() for v in (p, iou, estabilidad)])
    if not salidas:
        return np.zeros_like(mascaras), np.zeros(0), np.zeros(0)
    return tuple(np.concatenate(v) for v in zip(*salidas))


def guardar_cabezal(cabezal, ruta, **extra):
    torch.save({"cabezal": cabezal.state_dict(), "n_escalares": cabezal.N_ESCALARES, **extra}, ruta)


def cargar_cabezal(ruta, dispositivo):
    datos = torch.load(ruta, map_location="cpu", weights_only=False)
    if datos["n_escalares"] != CabezalCalidad.N_ESCALARES:
        raise ValueError(f"{ruta}: el cabezal espera {datos['n_escalares']} escalares")
    cabezal = CabezalCalidad()
    cabezal.load_state_dict(datos["cabezal"])
    return cabezal.to(dispositivo).eval()


def guardar_refinador(modelo, ruta, codificador="resnet18", ancho_fino=32, **extra):
    torch.save({"modelo": modelo.state_dict(), "codificador": codificador, "ancho_fino": ancho_fino,
                "lado": modelo.lado, "contexto": modelo.contexto, "lado_min": modelo.lado_min,
                "residual": modelo.residual, "compuerta": modelo.usa_compuerta, **extra}, ruta)


def cargar_refinador(ruta, dispositivo):
    datos = torch.load(ruta, map_location="cpu", weights_only=False)
    modelo = RefinadorUNet(False, datos.get("codificador", "resnet18"), datos.get("ancho_fino", 32),
                           datos.get("residual", False), datos.get("compuerta", False))
    modelo.load_state_dict(datos["modelo"])
    # Geometría con la que se entrenó: quien recorte para este modelo debe usarla.
    modelo.lado, modelo.contexto, modelo.lado_min = datos["lado"], datos["contexto"], datos["lado_min"]
    return modelo.to(dispositivo).eval()


# ---------------------------------------------------------------- Emparejar con las anotaciones

def emparejar(rles_pred, rles_gt):
    """Para cada predicción: índice de la anotación con más IoU y ese IoU (-1 y 0 si no hay)."""
    if not rles_pred or not rles_gt:
        return np.full(len(rles_pred), -1), np.zeros(len(rles_pred))
    # IoU real con todas, también las iscrowd: quien llame decide qué hacer con ellas.
    iou = np.asarray(mask_utils.iou([rle_bytes(r) for r in rles_pred], [rle_bytes(r) for r in rles_gt],
                                    [0] * len(rles_gt)))
    mejor = iou.argmax(1)
    return mejor, iou[np.arange(len(rles_pred)), mejor]


def refinar_variantes(modelo, imagen, detecciones, mezclas, dispositivo, umbral=0.5):
    """{nombre: detecciones refinadas} para cada peso de la máscara de YOLO en `mezclas`.

    mezcla 1.0 = ida y vuelta sin red; 0.0 = solo la red. La red se ejecuta una vez por imagen.
    """
    cajas, imgs, mascaras = recortes_imagen(imagen, [d["segmentation"] for d in detecciones],
                                            modelo.lado, modelo.contexto)
    probs = predecir(modelo, imgs, mascaras, dispositivo)
    alto, ancho = imagen.shape[:2]
    return {nombre: componer(detecciones, cajas, (1 - m) * probs + m * mascaras, alto, ancho, umbral)
            for nombre, m in mezclas.items()}


def refinar_pruebas(modelo, imagen, detecciones, dispositivo):
    """Variantes de inferencia sin entrenar: umbrales, volteo horizontal y dos pasadas."""
    alto, ancho = imagen.shape[:2]
    cajas, imgs, mascaras = recortes_imagen(imagen, [d["segmentation"] for d in detecciones],
                                            modelo.lado, modelo.contexto, modelo.lado_min)
    probs = predecir(modelo, imgs, mascaras, dispositivo)
    volteadas = predecir(modelo, imgs[:, :, ::-1], mascaras[:, :, ::-1], dispositivo)[:, :, ::-1]
    media = (probs + volteadas) / 2
    primera = componer(detecciones, cajas, probs, alto, ancho)
    cajas2, imgs2, mascaras2 = recortes_imagen(imagen, [d["segmentation"] for d in primera],
                                               modelo.lado, modelo.contexto, modelo.lado_min)
    return {"red": primera,
            "umbral04": componer(detecciones, cajas, probs, alto, ancho, 0.4),
            "umbral06": componer(detecciones, cajas, probs, alto, ancho, 0.6),
            "volteo": componer(detecciones, cajas, media, alto, ancho),
            "dos_pasadas": componer(primera, cajas2, predecir(modelo, imgs2, mascaras2, dispositivo), alto, ancho)}


def filas_iou(gt, ids, originales, refinadas, score_min=0.05):
    """(área de la anotación, IoU antes, IoU después) por detección emparejada con un fruto.

    `originales` y `refinadas` van en el mismo orden. Las anotaciones solo se usan para medir.
    """
    filas = []
    for i in ids:
        anotaciones = gt.loadAnns(gt.getAnnIds(imgIds=i))
        rles_gt = [rle_bytes(gt.annToRLE(a)) for a in anotaciones]
        indices = [k for k, p in enumerate(originales) if p["image_id"] == i and p["score"] >= score_min]
        mejor, iou_antes = emparejar([originales[k]["segmentation"] for k in indices], rles_gt)
        for k, j, v in zip(indices, mejor, iou_antes):
            if v >= 0.1 and not anotaciones[j]["iscrowd"]:
                despues = mask_utils.iou([rle_bytes(refinadas[k]["segmentation"])], [rles_gt[j]], [0])[0][0]
                filas.append((anotaciones[j]["area"], v, despues))
    return np.array(filas).reshape(-1, 3)


def imprimir_tabla_iou(filas):
    print(f"{'tamaño':<22}{'n':>6}{'IoU antes':>11}{'IoU después':>13}{'suben':>8}{'bajan':>8}")
    for nombre, a, b in [("pequeño (<32²)", 0, 32 ** 2), ("mediano (32²–96²)", 32 ** 2, 96 ** 2),
                         ("grande (>96²)", 96 ** 2, 1e9), ("todos", 0, 1e9)]:
        sel = filas[(filas[:, 0] >= a) & (filas[:, 0] < b)]
        if len(sel):
            delta = sel[:, 2] - sel[:, 1]
            print(f"{nombre:<22}{len(sel):>6}{sel[:, 1].mean():>11.3f}{sel[:, 2].mean():>13.3f}"
                  f"{(delta > 0.02).mean():>8.0%}{(delta < -0.02).mean():>8.0%}")


# ---------------------------------------------------------------- Entrenamiento

def ejemplos_entrenamiento(gt, ids, predicciones, iou_min=0.3, con_estropeadas=True):
    """Pares (máscara de entrada, anotación objetivo) de las fotos `ids`.

    Entrada de YOLO: cada detección con IoU >= iou_min con un fruto no iscrowd.
    Entrada None: la anotación, que DatosRefinador estropea al vuelo.
    """
    por_imagen = {}
    for p in predicciones:
        por_imagen.setdefault(p["image_id"], []).append(p)
    lista = []
    for i in ids:
        anotaciones = gt.loadAnns(gt.getAnnIds(imgIds=i))
        rles_gt = [rle_bytes(gt.annToRLE(a)) for a in anotaciones]
        dets = por_imagen.get(i, [])
        mejor, iou = emparejar([d["segmentation"] for d in dets], rles_gt)
        for d, j, v in zip(dets, mejor, iou):
            # iscrowd = frutos casi invisibles (mediana 5 px): no sirven de objetivo.
            if v >= iou_min and not anotaciones[j]["iscrowd"]:
                lista.append({"imagen": i, "entrada": rle_bytes(d["segmentation"]), "objetivo": rles_gt[j],
                              "iou": float(v)})
        if con_estropeadas:
            lista += [{"imagen": i, "entrada": None, "objetivo": r, "iou": None}
                      for a, r in zip(anotaciones, rles_gt) if not a["iscrowd"]]
    return lista


def estropear(mascara, rng):
    """Imita los errores de YOLO sobre una ventana alrededor del fruto (uint8 0/1)."""
    tam = max(np.sqrt(mascara.sum()), 2.0)
    m = mascara.astype(np.float32)
    if rng.random() < 0.7:
        # YOLO saca la máscara de prototipos a ≈1/2,5 de la foto cuando infiere a 2048 px.
        f = rng.uniform(1.5, 4.0)
        alto, ancho = m.shape
        peq = cv2.resize(m, (max(1, round(ancho / f)), max(1, round(alto / f))), interpolation=cv2.INTER_AREA)
        m = cv2.resize(peq, (ancho, alto), interpolation=cv2.INTER_LINEAR)
    m = (m >= rng.uniform(0.3, 0.7)).astype(np.uint8)
    if rng.random() < 0.5:
        r = int(rng.integers(1, max(1, round(0.15 * tam)) + 1))
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
        m = cv2.dilate(m, k) if rng.random() < 0.5 else cv2.erode(m, k)
    if rng.random() < 0.3:
        d = max(1, round(0.1 * tam))
        m = np.roll(m, tuple(rng.integers(-d, d + 1, size=2)), (0, 1))
    if rng.random() < 0.3:
        n, etiquetas = cv2.connectedComponents(m)
        if n > 2:   # varios trozos: YOLO suele perder alguno
            m[etiquetas == rng.integers(1, n)] = 0
    return m if m.any() else mascara


def casi_limpia(mascara, rng):
    """Anotación intacta o apenas suavizada (reducida ≤ 1,5×): enseña al refinador a no tocar lo que está bien."""
    if rng.random() < 0.5:
        return mascara
    f = rng.uniform(1.0, 1.5)
    alto, ancho = mascara.shape
    peq = cv2.resize(mascara.astype(np.float32), (max(1, round(ancho / f)), max(1, round(alto / f))),
                     interpolation=cv2.INTER_AREA)
    m = (cv2.resize(peq, (ancho, alto), interpolation=cv2.INTER_LINEAR) >= 0.5).astype(np.uint8)
    return m if m.any() else mascara


class DatosRefinador(torch.utils.data.Dataset):
    """Devuelve (recorte RGB uint8, máscara de entrada, objetivo) a LADO × LADO."""

    def __init__(self, lista, imagenes, entrenar, semilla=0, lado=LADO, contexto=CONTEXTO, fuerte=False,
                 lado_min=LADO_MIN, peso_trozos=0.0, limpias=0.0):
        self.lista, self.imagenes, self.entrenar = lista, imagenes, entrenar
        self.limpias = limpias   # fracción de las entradas sintéticas que van casi limpias en vez de estropeadas
        self.lado, self.contexto, self.fuerte, self.lado_min = lado, contexto, fuerte, lado_min
        # > 0: además devuelve un peso por píxel; los trozos del fruto separados de su pieza principal valen
        # 1 + peso_trozos (las anotaciones de frutos pequeños son ~3 trozos y el refinador se dejaba los sueltos).
        self.peso_trozos = peso_trozos
        self.rng = np.random.default_rng(semilla)

    def __len__(self):
        return len(self.lista)

    def __getitem__(self, k):
        e, rng = self.lista[k], self.rng
        imagen = self.imagenes[e["imagen"]]
        objetivo = mask_utils.decode(e["objetivo"])
        if e["entrada"] is not None:
            entrada = mask_utils.decode(e["entrada"])
        else:
            x, y, w, h = mask_utils.toBbox(e["objetivo"]).astype(int)
            margen = int(0.3 * max(w, h)) + 6
            ya, xa = max(y - margen, 0), max(x - margen, 0)
            yb, xb = min(y + h + 1 + margen, imagen.shape[0]), min(x + w + 1 + margen, imagen.shape[1])
            entrada = np.zeros_like(objetivo)
            alterar = casi_limpia if self.entrenar and rng.random() < self.limpias else estropear
            entrada[ya:yb, xa:xb] = alterar(objetivo[ya:yb, xa:xb], rng)
        caja_xywh = cv2.boundingRect(entrada)
        if self.entrenar:
            amplitud = (0.65, 1.5) if self.fuerte else (0.8, 1.25)
            caja = caja_recorte(caja_xywh, self.contexto * rng.uniform(*amplitud), self.lado_min,
                                rng.uniform(-0.08, 0.08, 2))
        else:
            caja = caja_recorte(caja_xywh, self.contexto, self.lado_min)
        img, m = preparar_recorte(imagen, entrada, caja, self.lado)
        t = redimensionar(recortar(objetivo, caja[0], caja[1], caja[2]).astype(np.float32), self.lado)
        if self.entrenar and self.fuerte:
            if rng.random() < 0.5:   # giro suave, igual para imagen, entrada y objetivo
                giro = cv2.getRotationMatrix2D((self.lado / 2, self.lado / 2), rng.uniform(-25, 25), 1.0)
                tam = (self.lado, self.lado)
                img, m, t = (cv2.warpAffine(np.ascontiguousarray(v), giro, tam) for v in (img, m, t))
            if rng.random() < 0.2:   # desenfoque
                img = cv2.GaussianBlur(np.ascontiguousarray(img), (3, 3), rng.uniform(0.3, 1.2))
            if rng.random() < 0.2:   # ruido
                img = np.clip(img + rng.normal(0, rng.uniform(2, 8), img.shape), 0, 255).astype(np.uint8)
        if self.entrenar and rng.random() < 0.5:
            img, m, t = img[:, ::-1], m[:, ::-1], t[:, ::-1]
        img, m, t = np.ascontiguousarray(img), np.ascontiguousarray(m), np.ascontiguousarray(t)
        if not self.peso_trozos:
            return img, m, t
        n, etiquetas = cv2.connectedComponents((t >= 0.5).astype(np.uint8), connectivity=8)
        peso = np.ones_like(t)
        if n > 2:
            principal = np.bincount(etiquetas.ravel())[1:].argmax() + 1
            peso[(etiquetas > 0) & (etiquetas != principal)] += self.peso_trozos
        return img, m, t, peso


def semilla_por_proceso(_):
    """worker_init_fn: sin esto, todos los procesos de carga repetirían los mismos aumentos."""
    info = torch.utils.data.get_worker_info()
    info.dataset.rng = np.random.default_rng(torch.initial_seed() % 2 ** 32)


def a_lote(img, m, t, dispositivo):
    x = torch.cat([img.to(dispositivo).permute(0, 3, 1, 2).float() / 255, m.to(dispositivo)[:, None]], 1)
    return x, t.to(dispositivo)[:, None]


def color(x):
    """Brillo, contraste y saturación aleatorios por recorte, solo en los canales RGB."""
    n = x.shape[0]
    u = lambda a, b: torch.empty(n, 1, 1, 1, device=x.device).uniform_(a, b)
    rgb = x[:, :3] * u(0.75, 1.25)
    media = rgb.mean((1, 2, 3), keepdim=True)
    rgb = (rgb - media) * u(0.8, 1.2) + media
    gris = rgb.mean(1, keepdim=True)
    rgb = (rgb - gris) * u(0.8, 1.2) + gris
    return torch.cat([rgb.clamp(0, 1), x[:, 3:]], 1)


def perdida(logits, t, peso=None):
    """BCE (con peso por píxel opcional) + Dice por recorte: cada fruto cuenta igual, sea grande o pequeño."""
    logits = logits.float()
    p = torch.sigmoid(logits)
    dice = 1 - (2 * (p * t).sum((1, 2, 3)) + 1) / (p.sum((1, 2, 3)) + t.sum((1, 2, 3)) + 1)
    bce = F.binary_cross_entropy_with_logits(logits, t, weight=peso)
    return bce + dice.mean()


def _lovasz_bisagra(logits, t):
    """Pérdida de Lovász (bisagra) por recorte: optimiza directamente el IoU (Berman et al., 2018)."""
    perdidas = []
    for l, y in zip(logits.flatten(1), t.flatten(1)):
        signos = 2 * y - 1
        errores, orden = torch.sort(1 - l * signos, descending=True)
        y_ord = y[orden]
        total = y_ord.sum()
        interseccion = total - y_ord.cumsum(0)
        union = total + (1 - y_ord).cumsum(0)
        jaccard = 1 - interseccion / union
        jaccard[1:] = jaccard[1:] - jaccard[:-1]
        perdidas.append(torch.dot(F.relu(errores), jaccard))
    return torch.stack(perdidas).mean()


def perdida_lovasz(logits, t):
    """BCE + Lovász: la BCE estabiliza el principio del entrenamiento; Lovász afina el IoU."""
    logits = logits.float()
    return F.binary_cross_entropy_with_logits(logits, t) + _lovasz_bisagra(logits, (t >= 0.5).float())


def _iou_binaria(a, b):
    inter = (a & b).sum((1, 2, 3)).float()
    union = (a | b).sum((1, 2, 3)).float()
    return torch.where(union > 0, inter / union.clamp(min=1), torch.ones_like(union))


@torch.inference_mode()
def vigilar(modelo, carga, dispositivo):
    """IoU con la anotación antes (máscara de entrada) y después (red), medido en el recorte."""
    modelo.eval()
    antes, despues = [], []
    for img, m, t in carga:
        x, t = a_lote(img, m, t, dispositivo)
        objetivo = t >= 0.5
        antes.append(_iou_binaria(x[:, 3:] >= 0.5, objetivo).cpu())
        with torch.autocast("cuda", dtype=torch.float16, enabled=str(dispositivo).startswith("cuda")):
            logits = modelo(x)
        despues.append(_iou_binaria(torch.sigmoid(logits.float()) >= 0.5, objetivo).cpu())
    modelo.train()
    antes, despues = torch.cat(antes), torch.cat(despues)
    delta = despues - antes
    return {"iou_antes": antes.mean().item(), "iou_despues": despues.mean().item(),
            "suben": (delta > 0.02).float().mean().item(), "bajan": (delta < -0.02).float().mean().item()}


def entrenar_refinador(modelo, carga_train, carga_control, dispositivo, epocas, lr, ruta, codificador,
                       bf16=False, al_terminar_epoca=None, fp16=False, ancho_fino=32, funcion_perdida=perdida):
    """Bucle de entrenamiento; guarda el modelo en `ruta` tras cada época y devuelve el historial."""
    optimizador = torch.optim.AdamW(modelo.parameters(), lr=lr, weight_decay=1e-4)
    programa = torch.optim.lr_scheduler.OneCycleLR(optimizador, lr, total_steps=epocas * len(carga_train),
                                                   pct_start=0.1)
    historial = []
    escalador = torch.amp.GradScaler("cuda", enabled=fp16)
    tipo = torch.float16 if fp16 else torch.bfloat16
    modelo.train()
    for epoca in range(1, epocas + 1):
        inicio, suma = time.perf_counter(), 0.0
        for img, m, t, *peso in carga_train:
            x, t = a_lote(img, m, t, dispositivo)
            peso = peso[0].to(dispositivo)[:, None] if peso else None
            with torch.autocast("cuda", dtype=tipo, enabled=bf16 or fp16):
                loss = funcion_perdida(modelo(color(x)), t, peso) if peso is not None \
                    else funcion_perdida(modelo(color(x)), t)
            optimizador.zero_grad(set_to_none=True)
            escalador.scale(loss).backward()
            escala = escalador.get_scale()
            escalador.step(optimizador)
            escalador.update()
            if escalador.get_scale() >= escala:   # si se omitió el paso, no avanzar el programa
                programa.step()
            suma += loss.item()
        fila = {"epoca": epoca, "perdida": suma / len(carga_train), "segundos": time.perf_counter() - inicio}
        if carga_control is not None and len(carga_control.dataset):
            fila |= vigilar(modelo, carga_control, dispositivo)
        historial.append(fila)
        print(" · ".join(f"{k} {v:.3f}" if isinstance(v, float) else f"{k} {v}" for k, v in fila.items()),
              flush=True)
        guardar_refinador(modelo, ruta, codificador, ancho_fino, epoca=epoca)
        if al_terminar_epoca:
            al_terminar_epoca(epoca)
    return historial
