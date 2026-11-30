##
# Módulo de conteo automático de UFC en fotos de placas de Petri.
# Visión por computadora clásica: detección de la placa, corrección de fondo,
# umbral de Otsu y watershed para separar colonias que se tocan.
##

import cv2
import numpy as np
from scipy import ndimage as ndi
from skimage.feature import peak_local_max
from skimage.segmentation import watershed

from placa_ml import probabilidad_placa

TAMANO_TRABAJO = 1024  # se reduce la imagen para trabajar más rápido


def detectar_placa(gris):
    # Encuentra el círculo de la placa con la transformada de Hough. #
    alto, ancho = gris.shape
    suave = cv2.medianBlur(gris, 7)
    circulos = cv2.HoughCircles(
        suave, cv2.HOUGH_GRADIENT, dp=2, minDist=alto,
        param1=60, param2=40,
        minRadius=int(0.30 * alto), maxRadius=int(0.48 * alto),
    )
    if circulos is None:  # no hay ningún círculo del tamaño de una placa
        return None
    x, y, r = circulos[0, 0]
    return int(x), int(y), int(r)


def contraste_borde(gris, placa):
    ##
    # Mide qué tan "real" es el círculo encontrado. En una placa de Petri el borde
    # se ve como una línea continua: casi todo el contorno del círculo cae sobre un
    # borde de la imagen. En otras fotos (texto, capturas, paisajes) Hough siempre
    # encuentra algún círculo, pero solo pasa por bordes en algunos puntos.
    # Se compara el contorno del círculo con tres círculos más pequeños (60, 70 y 80 %
    # del radio), que en una placa caen sobre el agar. Así, una imagen llena de bordes
    # (ruido, texto, una placa con cientos de colonias) no engaña a la medida.
    # Devuelve: (fracción del borde que cae sobre bordes) - (lo mismo en los círculos internos).
    # Placas reales (AGAR y Makrai): 0.26 a 1.00; otras imágenes: 0.01 a 0.41.
    ##
    alto, ancho = gris.shape
    cx, cy, r = placa
    bordes = cv2.Canny(cv2.medianBlur(gris, 7), 30, 90)
    bordes = cv2.dilate(bordes, np.ones((7, 7), np.uint8)) > 0  # tolerancia de unos píxeles
    angulos = np.linspace(0, 2 * np.pi, 360, endpoint=False)

    def fraccion_sobre_bordes(radio):
        px = (cx + radio * np.cos(angulos)).astype(int)
        py = (cy + radio * np.sin(angulos)).astype(int)
        dentro = (px >= 0) & (px < ancho) & (py >= 0) & (py < alto)  # puntos que caen dentro de la foto
        return bordes[py[dentro], px[dentro]].mean()

    internos = np.mean([fraccion_sobre_bordes(r * k) for k in (0.6, 0.7, 0.8)])
    return float(fraccion_sobre_bordes(r) - internos)


def contar_colonias(imagen_bgr, margen_borde=0.86, diam_min_frac=0.01, separar=True,
                        solidez_min=0.97, factor_picos=0.5, usar_color=True, circ_min=0.3, quitar_reflejos=True,
                        factor_umbral=1.0):

    ##
    # Cuenta colonias en la imagen de una placa.
    # Devuelve: (numero_colonias, etiquetas, info) donde `etiquetas` es una imagen
    # en la que cada colonia tiene un número distinto (0 = fondo).
    # factor_umbral: < 1 detecta colonias más tenues (más sensible); > 1 es más
    # estricto. Con 1.0 se obtienen los resultados de la validación.
    ##
    escala = TAMANO_TRABAJO / max(imagen_bgr.shape[:2])
    img = cv2.resize(imagen_bgr, None, fx=escala, fy=escala, interpolation=cv2.INTER_AREA)

    # 1. Canales de Lab: L (brillo) y b (amarillo). Las colonias son más claras
    #    que el agar y, en muchas especies, también más amarillas.
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    brillo = lab[:, :, 0]

    # 2. Placa y máscara (se descarta el borde, donde hay reflejos)
    placa = detectar_placa(brillo)
    if placa is None:
        raise ValueError("No se encontró una placa de Petri en la foto. La placa debe verse completa, "
                         "redonda y ocupando buena parte de la imagen.")
    # ¿Es una placa de Petri? Si ya se entrenó el Random Forest (modelo_placa.joblib),
    # decide el modelo. Si no, se usan las reglas fijas de antes.
    prob_placa = probabilidad_placa(imagen_bgr)
    usar_reglas = prob_placa is None
    if not usar_reglas:
        if prob_placa < 0.5:
            raise ValueError(f"La imagen no parece ser una placa de Petri (probabilidad según el modelo: "
                             f"{prob_placa:.0%}). Sube una foto de la placa completa, tomada desde arriba.")
        confianza = prob_placa
        aviso = prob_placa < 0.7  # el modelo no está muy seguro
    else:
        confianza = contraste_borde(brillo, placa)
        if confianza < 0.2:  # muy por debajo de cualquier placa real: se rechaza
            raise ValueError("La imagen no parece ser una placa de Petri: no se ve el borde circular de la placa. "
                             "Sube una foto de la placa completa, tomada desde arriba.")
        aviso = confianza < 0.5  # zona dudosa: se cuenta, pero se avisa
    cx, cy, r = placa
    mascara = np.zeros_like(brillo)
    cv2.circle(mascara, (cx, cy), int(r * margen_borde), 255, -1)

    # 3. Corrección de fondo: se resta una versión muy suavizada de la imagen
    #    ("top-hat"); así queda solo lo que sobresale del agar (las colonias)
    #    El fondo se estima a baja resolución con una ventana grande (≈ 1/4 de la
    #    imagen) para que no "se coma" el centro de las colonias grandes.
    def quitar_fondo(canal):
        pequena = cv2.resize(canal, (128, 128), interpolation=cv2.INTER_AREA)
        fondo = cv2.resize(cv2.medianBlur(pequena, 31), canal.shape[::-1], interpolation=cv2.INTER_LINEAR)
        return cv2.subtract(canal, fondo)

    # Revisión extra: en una placa no hay marcas casi negras sobre fondo claro
    # (como los números de un reloj o letras impresas). Se mide qué tan oscuras son
    # las partes más oscuras respecto al fondo (percentil 99, dentro de la placa).
    # Placas reales: 17 a 93; relojes y textos: más de 200.
    oscuro = quitar_fondo(255 - brillo)
    if usar_reglas and np.percentile(oscuro[mascara > 0], 99) > 150:  # solo sin modelo
        raise ValueError("La imagen no parece ser una placa de Petri: tiene marcas muy oscuras y nítidas "
                         "(como texto o dibujos) dentro del círculo. Sube una foto de la placa completa.")

    realce = quitar_fondo(brillo)
    if usar_color:  # se suma el realce del canal amarillo (b)
        realce = cv2.add(realce, quitar_fondo(lab[:, :, 2]))
    realce = cv2.GaussianBlur(realce, (5, 5), 0)
    realce[mascara == 0] = 0

    # 4. Umbral automático de Otsu dentro de la placa
    valores = realce[mascara > 0]
    umbral, _ = cv2.threshold(valores.reshape(-1, 1), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    umbral = max(umbral, 6)  # evita umbrales absurdos en placas casi vacías
    umbral = umbral * factor_umbral  # ajuste de sensibilidad elegido por la persona
    binaria = ((realce > umbral) & (mascara > 0)).astype(np.uint8)

    # 5. Limpieza: cerrar huecos pequeños (p. ej. el texto impreso sobre una
    #    colonia), rellenar el interior y quitar puntos pequeños
    binaria = cv2.morphologyEx(binaria, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    binaria = cv2.morphologyEx(binaria, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    binaria = ndi.binary_fill_holes(binaria).astype(np.uint8)
    diam_min = diam_min_frac * r
    area_min = np.pi * (diam_min / 2) ** 2

    # 6. Separar colonias pegadas. Solo se intenta en objetos poco "redondos"
    #    (solidez baja): una colonia sola es convexa; dos pegadas forman un "8".
    n_obj, objetos = cv2.connectedComponents(binaria)
    etiquetas = np.zeros_like(objetos, dtype=np.int32)
    siguiente = 1
    for i in range(1, n_obj):
        obj = (objetos == i).astype(np.uint8)
        area = int(obj.sum())
        if area < area_min:
            continue  # demasiado pequeño para ser colonia
        contornos, _ = cv2.findContours(obj, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        perimetro = cv2.arcLength(contornos[0], True) or 1
        circularidad = 4 * np.pi * area / perimetro ** 2  # 1 = círculo perfecto
        if circularidad < circ_min:
            continue  # formas alargadas (reflejos del borde, rayones): no son colonias
        area_convexa = cv2.contourArea(cv2.convexHull(contornos[0])) or 1
        solidez = area / area_convexa
        if separar and solidez < solidez_min:
            distancia = ndi.distance_transform_edt(obj)
            radio_tipico = max(3, int(factor_picos * distancia.max()))
            picos = peak_local_max(distancia, min_distance=radio_tipico,
                                   threshold_abs=factor_picos * distancia.max(), labels=obj)
            marcadores = np.zeros_like(obj, dtype=np.int32)
            marcadores[tuple(picos.T)] = np.arange(1, len(picos) + 1)
            partes = watershed(-distancia, marcadores, mask=obj)
            for j in range(1, partes.max() + 1):
                if (partes == j).sum() >= area_min:
                    etiquetas[partes == j] = siguiente
                    siguiente += 1
        else:
            etiquetas[obj > 0] = siguiente
            siguiente += 1

    # 7. Reflejos de la lámpara: manchas MUY grandes (más de 8 veces la mancha típica),
    #    irregulares y casi blancas. Una colonia grande suele ser redonda; un reflejo no.
    if quitar_reflejos and siguiente > 3:
        pequena_bgr = cv2.resize(imagen_bgr, (etiquetas.shape[1], etiquetas.shape[0]), interpolation=cv2.INTER_AREA)
        hsv = cv2.cvtColor(pequena_bgr, cv2.COLOR_BGR2HSV)
        blanco = (hsv[:, :, 2] > 235) & (hsv[:, :, 1] < 90)
        areas = np.bincount(etiquetas.ravel())[1:siguiente]
        area_tipica = np.median(areas[areas > 0])
        for i in range(1, siguiente):
            if areas[i - 1] > 8 * area_tipica:
                obj = (etiquetas == i).astype(np.uint8)
                contornos, _ = cv2.findContours(obj, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                circ = 4 * np.pi * areas[i - 1] / (cv2.arcLength(contornos[0], True) ** 2 or 1)
                if circ < 0.6 and blanco[obj > 0].mean() > 0.4:
                    etiquetas[obj > 0] = 0
        # volver a numerar 1, 2, 3... sin huecos
        usados = np.unique(etiquetas[etiquetas > 0])
        mapa = np.zeros(siguiente, dtype=np.int32)
        mapa[usados] = np.arange(1, len(usados) + 1)
        etiquetas = mapa[etiquetas]
        siguiente = len(usados) + 1

    ids = list(range(1, siguiente))

    info = {"placa": (cx, cy, r), "umbral": float(umbral), "escala": escala, "margen": margen_borde,
            "confianza_placa": confianza,
            "aviso_placa": aviso}
    return len(ids), etiquetas, info


def centros_colonias(etiquetas, escala):
    # Centro (x, y) de cada colonia, en coordenadas de la imagen original. #
    centros = ndi.center_of_mass(etiquetas > 0, etiquetas, range(1, etiquetas.max() + 1))
    return [(cx / escala, cy / escala) for cy, cx in centros if not np.isnan(cx)]


def evaluar_contra_experto(centros, cajas):
    #
    # Empareja cada colonia detectada con una caja del experto (uno a uno).
    # Devuelve verdaderos positivos (VP), falsos positivos (FP) y falsos negativos (FN).
    #
    usadas = set()
    vp = 0
    for x, y in centros:
        for k, c in enumerate(cajas):
            if k in usadas:
                continue
            if c["x"] <= x <= c["x"] + c["width"] and c["y"] <= y <= c["y"] + c["height"]:
                usadas.add(k)
                vp += 1
                break
    fp = len(centros) - vp
    fn = len(cajas) - vp
    return vp, fp, fn


def dibujar_resultado(imagen_bgr, etiquetas, info, grosor=3, removidas=(), agregadas=()):
    """
    Devuelve la foto (en RGB, tamaño de trabajo, recortada a la placa) con las colonias marcadas:
    rojo = detectadas, gris con X = quitadas por la persona, verde = agregadas por la persona.
    Guarda en info["recorte"] la esquina (x0, y0) del recorte, para ubicar los clics.
    """
    e = info["escala"]
    img = cv2.resize(imagen_bgr, None, fx=e, fy=e, interpolation=cv2.INTER_AREA)
    cx, cy, r = info["placa"]
    cv2.circle(img, (cx, cy), int(r * info.get("margen", 0.86)), (255, 200, 0), 2)  # zona analizada
    for i in range(1, etiquetas.max() + 1):
        mascara = (etiquetas == i).astype(np.uint8)
        contornos, _ = cv2.findContours(mascara, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contornos:
            continue
        x, y, w, h = cv2.boundingRect(contornos[0])
        if i in removidas:
            cv2.drawContours(img, contornos, -1, (150, 150, 150), 1)
            cv2.line(img, (x, y), (x + w, y + h), (150, 150, 150), 2)
            cv2.line(img, (x, y + h), (x + w, y), (150, 150, 150), 2)
            continue
        cv2.drawContours(img, contornos, -1, (0, 0, 255), grosor)
        cv2.putText(img, str(i), (x + w, y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 2)
        cv2.putText(img, str(i), (x + w, y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1)
    for (ax, ay) in agregadas:
        cv2.circle(img, (int(ax), int(ay)), 9, (0, 200, 0), grosor)
    # recortar alrededor de la placa para no mostrar fondo de más
    m = int(r * 1.08)
    x0, y0 = max(cx - m, 0), max(cy - m, 0)
    info["recorte"] = (x0, y0)
    img = img[y0:cy + m, x0:cx + m]
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def corregir_con_clic(etiquetas, x, y, removidas, agregadas, radio=9, solo_agregar=False):
    """
    Aplica un clic de la persona (x, y en coordenadas de trabajo).
    Con solo_agregar=True siempre agrega una colonia (o borra una agregada si se hace clic
    sobre ella), útil para separar colonias pegadas que se detectaron como una sola.
    Si no:
    - sobre una colonia detectada: la quita (o la recupera si ya estaba quitada);
    - sobre una colonia agregada a mano: la borra;
    - sobre el fondo: agrega una colonia nueva en ese punto.
    Modifica `removidas` (set) y `agregadas` (lista) y devuelve un texto con lo que hizo.
    """
    alto, ancho = etiquetas.shape
    xi, yi = int(round(x)), int(round(y))
    if not (0 <= xi < ancho and 0 <= yi < alto):
        return "Clic fuera de la imagen."
    for k, (ax, ay) in enumerate(agregadas):
        if (ax - x) ** 2 + (ay - y) ** 2 <= radio ** 2:
            agregadas.pop(k)
            return "Se borró una colonia agregada a mano."
    if solo_agregar:  # modo "Solo agregar": el clic siempre agrega
        agregadas.append((x, y))
        return "Se agregó una colonia."
    etiqueta = int(etiquetas[yi, xi])
    if etiqueta == 0:
        # tolerancia: si el clic cae cerca (pocos píxeles) de una colonia, se toma esa,
        # para poder quitar marcas muy delgadas como los reflejos del borde
        tol = 8
        ventana = etiquetas[max(yi - tol, 0):yi + tol + 1, max(xi - tol, 0):xi + tol + 1]
        ys, xs = np.nonzero(ventana)
        if len(xs) > 0:
            dist = (ys - min(yi, tol)) ** 2 + (xs - min(xi, tol)) ** 2
            k = int(np.argmin(dist))
            etiqueta = int(ventana[ys[k], xs[k]])
    if etiqueta > 0:
        if etiqueta in removidas:
            removidas.discard(etiqueta)
            return f"Se recuperó la colonia {etiqueta}."
        removidas.add(etiqueta)
        return f"Se quitó la colonia {etiqueta}."
    agregadas.append((x, y))
    return "Se agregó una colonia."


def dividir_colonia(etiquetas, x, y):
    """
    Divide en dos la colonia sobre la que se hizo clic (x, y en coordenadas de trabajo).
    Usa el clic como semilla de una colonia y, como segunda semilla, el punto del objeto
    que está más "adentro" (lejos del borde) y a la vez más lejos del clic. Luego aplica
    watershed solo en ese objeto. Devuelve (etiquetas_nuevas, mensaje).
    """
    alto, ancho = etiquetas.shape
    xi, yi = int(round(x)), int(round(y))
    if not (0 <= xi < ancho and 0 <= yi < alto) or etiquetas[yi, xi] == 0:
        return etiquetas, "Para dividir, haz clic dentro de una colonia roja."
    etiqueta = int(etiquetas[yi, xi])
    obj = (etiquetas == etiqueta)
    distancia = ndi.distance_transform_edt(obj)
    ys, xs = np.nonzero(obj)
    # puntaje: profundidad dentro del objeto × distancia al clic
    puntaje = distancia[ys, xs] * np.hypot(xs - xi, ys - yi)
    k = int(np.argmax(puntaje))
    marcadores = np.zeros(etiquetas.shape, dtype=np.int32)
    cv2.circle(marcadores, (xi, yi), 2, 1, -1)
    cv2.circle(marcadores, (int(xs[k]), int(ys[k])), 2, 2, -1)
    marcadores[~obj] = 0
    partes = watershed(-distancia, marcadores, mask=obj)
    if (partes == 1).sum() == 0 or (partes == 2).sum() == 0:
        return etiquetas, "No se pudo dividir esa colonia."
    nuevas = etiquetas.copy()
    nuevas[partes == 2] = etiquetas.max() + 1
    return nuevas, f"La colonia {etiqueta} se dividió en dos."


def tabla_colonias(etiquetas, info):
    """Una fila por colonia: número, centro (x, y) y diámetro, en píxeles de la foto original."""
    filas = []
    e = info["escala"]
    for i in range(1, etiquetas.max() + 1):
        ys, xs = np.nonzero(etiquetas == i)
        if len(xs) == 0:
            continue
        filas.append({
            "colonia": i,
            "x_px": round(xs.mean() / e, 1),
            "y_px": round(ys.mean() / e, 1),
            "diametro_px": round(2 * np.sqrt(len(xs) / np.pi) / e, 1),  # diámetro de un círculo de igual área
        })
    return filas


def ufc_por_ml(colonias, volumen_ml, dilucion):
    """UFC/mL = colonias / (volumen sembrado × dilución). Ej.: dilución 1e-4."""
    return colonias / (volumen_ml * dilucion)