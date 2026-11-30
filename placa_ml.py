##
# Reconocimiento "placa de Petri / no placa" con machine learning (Random Forest).
#
# Las reglas fijas (borde circular, marcas oscuras) fallaron con el dataset de Makrai:
# rechazaban placas reales con muchas colonias. Aquí, en vez de fijar umbrales a mano,
# se miden varias características de la foto y un Random Forest aprende, con ejemplos,
# cuáles combinaciones corresponden a una placa.
#
# - caracteristicas_placa(imagen): convierte una foto en una lista de números.
# - probabilidad_placa(imagen): usa el modelo entrenado (modelo_placa.joblib).
# El modelo se entrena con entrenar_placa.py.
##

import os

import cv2
import numpy as np

LADO = 512  # todas las fotos se llevan a este tamaño antes de medir
# (así el modelo no puede "hacer trampa" usando la resolución de la foto)

NOMBRES = [
    "hay_circulo", "radio_relativo", "descentrado", "aspecto",
    "borde_sobre_circulo", "borde_circulos_internos", "borde_diferencia",
    "L_desv_dentro", "a_desv_dentro", "b_desv_dentro", "contraste_dentro_fuera",
    "bordes_dentro", "bordes_fuera", "uniformidad_dentro",
    "oscuro_p99", "claro_p99",
]
# A propósito NO se usa el color promedio del agar (rojo, amarillo, transparente...):
# casi todas las placas de Makrai son de agar sangre, y el modelo aprendería
# "rojo = placa". Se usan solo forma, bordes, uniformidad y contraste.

RUTA_MODELO = os.path.join(os.path.dirname(os.path.abspath(__file__)), "modelo_placa.joblib")
_modelo = None  # se carga una sola vez


def caracteristicas_placa(imagen_bgr):
    ##
    # Mide 17 características de la foto. Todas son números entre ~0 y ~1 (o en
    # unidades de color Lab), para que el modelo pueda compararlas.
    ##
    alto, ancho = imagen_bgr.shape[:2]
    escala = LADO / max(alto, ancho)
    img = cv2.resize(imagen_bgr, None, fx=escala, fy=escala, interpolation=cv2.INTER_AREA)
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32)
    L, a, b = lab[:, :, 0], lab[:, :, 1], lab[:, :, 2]
    gris = lab[:, :, 0].astype(np.uint8)
    h, w = gris.shape
    lado_menor = min(h, w)

    # 1. Buscar el círculo más fuerte del tamaño de una placa (como detectar_placa)
    suave = cv2.medianBlur(gris, 5)
    circulos = cv2.HoughCircles(suave, cv2.HOUGH_GRADIENT, dp=2, minDist=lado_menor,
                                param1=60, param2=40,
                                minRadius=int(0.30 * lado_menor), maxRadius=int(0.52 * lado_menor))
    if circulos is None:  # sin círculo: se usa un círculo centrado para medir lo demás
        hay_circulo = 0
        cx, cy, r = w / 2, h / 2, 0.45 * lado_menor
    else:
        hay_circulo = 1
        cx, cy, r = circulos[0, 0]

    # 2. ¿El círculo cae sobre un borde continuo? (como contraste_borde)
    bordes = cv2.Canny(suave, 30, 90)
    bordes = cv2.dilate(bordes, np.ones((5, 5), np.uint8)) > 0
    angulos = np.linspace(0, 2 * np.pi, 360, endpoint=False)

    def sobre_bordes(radio):
        px = (cx + radio * np.cos(angulos)).astype(int)
        py = (cy + radio * np.sin(angulos)).astype(int)
        dentro = (px >= 0) & (px < w) & (py >= 0) & (py < h)
        return float(bordes[py[dentro], px[dentro]].mean()) if dentro.any() else 0.0

    borde_circulo = sobre_bordes(r)
    borde_internos = float(np.mean([sobre_bordes(r * k) for k in (0.6, 0.7, 0.8)]))

    # 3. Zonas: dentro de la placa (80 % del radio) y fuera del círculo
    yy, xx = np.mgrid[0:h, 0:w]
    distancia = np.hypot(xx - cx, yy - cy)
    dentro = distancia < 0.8 * r
    fuera = distancia > 1.05 * r
    if fuera.sum() < 50:  # la placa ocupa toda la foto
        fuera = distancia > 0.95 * r

    L_in, a_in = L[dentro], a[dentro]
    L_out = L[fuera] if fuera.any() else L_in

    # 4. El agar suele ser uniforme: fracción de píxeles cerca del color típico
    uniformidad = float((np.abs(L_in - np.median(L_in)) < 12).mean())

    # 5. Lo más oscuro y lo más claro respecto al fondo (letras, colonias…)
    pequena = cv2.resize(gris, (64, 64), interpolation=cv2.INTER_AREA)
    fondo = cv2.resize(cv2.medianBlur(pequena, 15), (w, h)).astype(np.float32)
    diferencia = L - fondo
    oscuro = float(np.percentile(-diferencia[dentro], 99))
    claro = float(np.percentile(diferencia[dentro], 99))

    return [
        hay_circulo, r / lado_menor, np.hypot(cx - w / 2, cy - h / 2) / lado_menor, min(h, w) / max(h, w),
        borde_circulo, borde_internos, borde_circulo - borde_internos,
        float(L_in.std()), float(a_in.std()), float(b[dentro].std()), float(abs(L_in.mean() - L_out.mean())),
        float(bordes[dentro].mean()), float(bordes[fuera].mean()) if fuera.any() else 0.0, uniformidad,
        oscuro, claro,
    ]


def probabilidad_placa(imagen_bgr):
    ##
    # Probabilidad (0 a 1) de que la foto sea una placa de Petri, según el modelo.
    # Devuelve None si todavía no existe modelo_placa.joblib (no se ha entrenado).
    ##
    global _modelo
    if _modelo is None:
        if not os.path.exists(RUTA_MODELO):
            return None
        import joblib
        _modelo = joblib.load(RUTA_MODELO)
    x = np.array([caracteristicas_placa(imagen_bgr)])
    return float(_modelo.predict_proba(x)[0, 1])