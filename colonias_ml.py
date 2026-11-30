##
# Conteo de colonias con machine learning (Random Forest).
#
# Diagnóstico (Makrai + AGAR): el método clásico pierde colonias por dos razones:
#   1. No mira el borde de la placa (zona del 86 %), porque ahí hay reflejos.
#   2. Cuando varias colonias se tocan, las cuenta como una sola mancha.
# Idea: se detectan "candidatos" (manchas) en casi toda la placa (97 % del radio)
# y un Random Forest predice CUÁNTAS colonias hay en cada mancha:
#   0 = basura (reflejo, texto, polvo), 1 = una colonia, 2 = dos pegadas, ...
# El conteo final es la suma de esas predicciones.
#
# - caracteristicas_colonias(): convierte cada mancha en una lista de números.
# - colonias_por_mancha(): la "respuesta correcta" según las cajas del experto.
# - contar_colonias_ml(): conteo usando el modelo (modelo_colonias.joblib).
# El modelo se entrena con entrenar_colonias.py.
##

import os

import cv2
import numpy as np
from skimage.measure import regionprops

from conteo_ufc import contar_colonias

MARGEN_ML = 0.97  # con el modelo se analiza casi toda la placa
MAXIMO = 4  # 4 significa "4 o más colonias en la mancha"

NOMBRES = [
    "area_rel", "diametro_rel", "circularidad", "solidez", "excentricidad", "eje_menor_rel",
    "brillo_dentro", "brillo_max", "brillo_desv", "amarillo_dentro", "rojo_dentro",
    "brillo_anillo", "oscuro_anillo", "contraste_anillo", "distancia_centro", "picos_distancia",
]

RUTA_MODELO = os.path.join(os.path.dirname(os.path.abspath(__file__)), "modelo_colonias.joblib")
_modelo = None


def caracteristicas_colonias(imagen_bgr, etiquetas, info):
    ##
    # Para cada mancha de "etiquetas" mide 16 características: tamaño y forma,
    # brillo y color respecto al fondo, cómo es el anillo que la rodea (¿hay
    # texto o una pared oscura cerca?) y qué tan lejos está del centro.
    # Devuelve: (matriz de características, lista de etiquetas, centros en la foto original)
    ##
    alto, ancho = etiquetas.shape
    cx, cy, r = info["placa"]
    escala = info["escala"]
    img = cv2.resize(imagen_bgr, (ancho, alto), interpolation=cv2.INTER_AREA)
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)

    def diferencia_con_fondo(canal):  # canal - fondo suavizado (puede ser negativo)
        pequena = cv2.resize(canal, (128, 128), interpolation=cv2.INTER_AREA)
        fondo = cv2.resize(cv2.medianBlur(pequena, 31), (ancho, alto), interpolation=cv2.INTER_LINEAR)
        return canal.astype(np.float32) - fondo.astype(np.float32)

    dif_L = diferencia_con_fondo(lab[:, :, 0])
    dif_a = diferencia_con_fondo(lab[:, :, 1])
    dif_b = diferencia_con_fondo(lab[:, :, 2])

    X, ids, centros = [], [], []
    for p in regionprops(etiquetas):
        y0, x0, y1, x1 = p.bbox
        pad = int(p.equivalent_diameter_area / 2) + 3  # ventana un poco más grande que la mancha
        ya, yb = max(0, y0 - pad), min(alto, y1 + pad)
        xa, xb = max(0, x0 - pad), min(ancho, x1 + pad)
        obj = (etiquetas[ya:yb, xa:xb] == p.label).astype(np.uint8)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * pad + 1, 2 * pad + 1))
        anillo = (cv2.dilate(obj, kernel) > 0) & (obj == 0) & (etiquetas[ya:yb, xa:xb] == 0)
        dentro = obj > 0

        L_in = dif_L[ya:yb, xa:xb][dentro]
        L_ring = dif_L[ya:yb, xa:xb][anillo] if anillo.any() else np.zeros(1)
        distancia = cv2.distanceTransform(obj, cv2.DIST_L2, 3)
        # cuántos "centros" tiene la mancha (dos colonias pegadas tienen dos)
        picos = cv2.dilate(distancia, np.ones((5, 5), np.uint8))
        n_picos = int(((distancia == picos) & (distancia > 0.5 * distancia.max())).sum())

        perimetro = p.perimeter or 1
        yc, xc = p.centroid
        X.append([
            p.area / r ** 2, p.equivalent_diameter_area / r, 4 * np.pi * p.area / perimetro ** 2,
            p.solidity, p.eccentricity, p.axis_minor_length / r,
            float(L_in.mean()), float(L_in.max()), float(L_in.std()),
            float(dif_b[ya:yb, xa:xb][dentro].mean()), float(dif_a[ya:yb, xa:xb][dentro].mean()),
            float(L_ring.mean()), float(np.percentile(-L_ring, 95)), float(L_in.mean() - L_ring.mean()),
            float(np.hypot(xc - cx, yc - cy) / r), min(n_picos, 10),
        ])
        ids.append(p.label)
        centros.append((xc / escala, yc / escala))
    return np.array(X).reshape(-1, len(NOMBRES)), ids, centros


def colonias_por_mancha(etiquetas, info, cajas):
    ##
    # "Respuesta correcta" para entrenar: cuántos centros de cajas del experto
    # caen dentro de cada mancha. También devuelve cuántas colonias del experto
    # no cayeron en ninguna mancha (la app nunca las vio).
    ##
    escala = info["escala"]
    alto, ancho = etiquetas.shape
    cuenta = {}
    perdidas = 0
    for c in cajas:
        x = int((c["x"] + c["width"] / 2) * escala)
        y = int((c["y"] + c["height"] / 2) * escala)
        etiqueta = etiquetas[min(max(y, 0), alto - 1), min(max(x, 0), ancho - 1)]
        if etiqueta == 0:
            perdidas += 1
        else:
            cuenta[etiqueta] = cuenta.get(etiqueta, 0) + 1
    return cuenta, perdidas


def modelo_disponible():
    return os.path.exists(RUTA_MODELO)


def contar_colonias_ml(imagen_bgr, separar=True):
    ##
    # Conteo con el Random Forest. Si no existe modelo_colonias.joblib, devuelve None.
    # Las manchas con 0 colonias se descartan. Si el modelo dice que una mancha tiene
    # k colonias (k >= 2), se parte en k pedazos con K-Means sobre las coordenadas de
    # sus píxeles, para que cada etiqueta sea una colonia (así funcionan los clics de la app).
    # Devuelve (n, etiquetas, info), igual que contar_colonias.
    ##
    global _modelo
    if _modelo is None:
        if not modelo_disponible():
            return None
        import joblib
        _modelo = joblib.load(RUTA_MODELO)

    from sklearn.cluster import KMeans

    n, etiquetas, info = contar_colonias(imagen_bgr, margen_borde=MARGEN_ML, separar=separar)
    info["ml"] = True
    if n == 0:
        return 0, etiquetas, info
    X, ids, _ = caracteristicas_colonias(imagen_bgr, etiquetas, info)
    prediccion = _modelo.predict(X)  # colonias en cada mancha (0, 1, 2, ...)

    nuevas = np.zeros_like(etiquetas)
    siguiente = 1
    for etiqueta, k in zip(ids, prediccion):
        if k < 1:
            continue  # basura: reflejo, texto, polvo
        ys, xs = np.nonzero(etiquetas == etiqueta)
        if k == 1 or len(xs) < 2 * k:
            nuevas[ys, xs] = siguiente
            siguiente += 1
        else:  # varias colonias pegadas: se reparten los píxeles en k grupos
            grupos = KMeans(n_clusters=int(k), n_init=3, random_state=0).fit_predict(np.column_stack([xs, ys]))
            for g in range(int(k)):
                nuevas[ys[grupos == g], xs[grupos == g]] = siguiente
                siguiente += 1
    return siguiente - 1, nuevas, info