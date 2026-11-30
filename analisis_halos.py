##
# Medición automática de halos de inhibición (difusión en disco, Kirby-Bauer).
#
# Pasos:
#   1. Encontrar los discos de antibiótico (círculos blancos).
#   2. Calcular la escala (px/mm) a partir del tamaño del disco (6 mm por defecto,
#      se puede cambiar si los discos no son estándar).
#   3. Para cada disco, lanzar 180 "rayos" hacia afuera y ver en qué radio el agar
#      oscuro (sin bacterias) pasa a césped claro. El radio del halo es un percentil
#      de esos cruces: así se ignoran los rayos que se meten en el halo de un vecino.
#   4. Interpretar S / I / R con los puntos de corte EUCAST.
##

import os

import cv2
import numpy as np

SIN_HALO = 0.5        # si más de la mitad del borde del disco ya es césped: no hay halo
CONTRASTE_MIN = 25    # diferencia mínima agar/césped para confiar en el umbral local

# Random Forest que corrige la medición (se entrena con entrenar_halos.py)
RUTA_MODELO = os.path.join(os.path.dirname(os.path.abspath(__file__)), "modelo_halos.joblib")
CARACTERISTICAS = (["d_reglas", "cruce_p10", "cruce_p25", "cruce_p50", "cruce_p75", "cruce_p90",
                    "frac_rayos_cesped", "frac_rayos_pared", "frac_cesped_cerca"]
                   + [f"perfil_{mm}mm" for mm in range(4, 25, 2)]
                   + ["umbral_relativo", "contraste", "borde_x", "borde_y"])
_modelo = None


def medicion_base(caracteristicas):
    ##
    # Punto de partida del Random Forest: el diámetro de las reglas; si las reglas no
    # pudieron medir (0), la mediana de los cruces de los rayos.
    ##
    c = np.asarray(caracteristicas, dtype=float)
    base = np.where(c[:, 0] > 0, c[:, 0], c[:, 3])
    return np.where(base > 0, base, 6.0)


def modelo_disponible():
    return os.path.exists(RUTA_MODELO)


def _cargar_modelo():
    global _modelo
    if _modelo is None:
        import joblib
        _modelo = joblib.load(RUTA_MODELO)
    return _modelo


def _es_disco(gris, x, y, r, claro_min=195, contraste_min=0, pct=25):
    ##
    # ¿Hay un disco blanco de radio r centrado en (x, y)?
    # - Por dentro: casi todo blanco (el percentil 25 sigue siendo muy claro; las letras
    #   impresas en el disco son pocas y no lo bajan).
    # - Alrededor: muy poco de lo que rodea al disco es tan claro como él (así se descartan
    #   manchas claras de césped, que tienen alrededor más césped igual de claro).
    # claro_min, contraste_min y pct permiten un modo "relativo" para fotos con poca luz
    # (ver detectar_discos).
    ##
    dentro = np.zeros_like(gris)
    cv2.circle(dentro, (int(x), int(y)), int(r * 0.75), 255, -1)
    anillo = np.zeros_like(gris)
    cv2.circle(anillo, (int(x), int(y)), int(r * 1.6), 255, -1)
    cv2.circle(anillo, (int(x), int(y)), int(r * 1.25), 0, -1)
    claro = np.percentile(gris[dentro > 0], pct)
    alrededor = gris[anillo > 0]
    if not (claro >= claro_min and (alrededor >= claro).mean() < 0.36
            and claro - np.median(alrededor) >= contraste_min):
        return False
    if contraste_min == 0:
        return True
    # Modo relativo: además, la mancha clara debe ser REDONDA y del tamaño del disco
    # (el borde de plástico de la placa también es claro, pero es una franja alargada)
    x0, y0 = int(max(x - 2 * r, 0)), int(max(y - 2 * r, 0))
    ventana = gris[y0:int(y + 2 * r), x0:int(x + 2 * r)]
    corte = (claro + np.median(alrededor)) / 2
    _, etiquetas = cv2.connectedComponents((ventana >= corte).astype(np.uint8))
    cx, cy = int(x) - x0, int(y) - y0
    # la mancha es la que más ocupa el centro (el centro exacto puede caer en una letra)
    centro = np.zeros(etiquetas.shape, np.uint8)
    cv2.circle(centro, (cx, cy), int(r * 0.6), 1, -1)
    en_centro = etiquetas[(centro > 0) & (etiquetas > 0)]
    if en_centro.size == 0:
        return False
    mancha = (etiquetas == np.bincount(en_centro).argmax()).astype(np.uint8)
    # se rellenan los huecos (las letras impresas en el disco)
    contornos, _ = cv2.findContours(mancha, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    mancha = np.zeros_like(mancha)
    cv2.drawContours(mancha, contornos, -1, 1, -1)
    area = mancha.sum() / (np.pi * r * r)            # 1 = del tamaño exacto del disco
    # redondez: qué tanto llena la mancha el menor círculo que la contiene (1 = círculo perfecto;
    # una franja alargada queda muy por debajo). Se usa esto y no el perímetro porque el borde
    # de la mancha sale dentado en fotos de alta resolución.
    contornos, _ = cv2.findContours(mancha, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    (_, _), radio_env = cv2.minEnclosingCircle(max(contornos, key=cv2.contourArea))
    redondez = mancha.sum() / (np.pi * radio_env ** 2)
    return 0.5 < area < 1.6 and redondez > 0.6


def detectar_discos(gris, mascara=None):
    ##
    # Busca círculos blancos del tamaño de un disco de antibiótico.
    # El tamaño se busca en proporción a la foto (entre 1,5 % y 4 % del lado menor),
    # así funciona con fotos de cualquier resolución.
    # Devuelve una lista de (x, y, radio) en píxeles.
    ##
    lado = min(gris.shape)
    suave = cv2.medianBlur(gris, 5)
    circulos = cv2.HoughCircles(suave, cv2.HOUGH_GRADIENT, dp=1, minDist=int(0.07 * lado),
                                param1=120, param2=20,
                                minRadius=int(0.015 * lado), maxRadius=int(0.04 * lado))
    if circulos is None:
        return []
    # solo candidatos dentro de la placa (así la etiqueta blanca de afuera no cuenta como disco)
    candidatos = [(x, y, r) for x, y, r in circulos[0]
                  if mascara is None or mascara[int(y), int(x)]]
    # Modo normal (fotos bien iluminadas, como SIRscan): el disco es casi blanco (gris >= 195).
    # Modo relativo (fotos con luz cálida o tenue, como el dataset de Zenodo): el disco no
    # llega a 195, pero sigue siendo más claro que la placa y bastante más claro que lo que
    # lo rodea. Se usa la mediana del disco (no el percentil 25) porque con poca luz las
    # letras impresas y la sombra del borde pesan más. Solo se usa si el modo normal no encuentra nada.
    # (en esas fotos el césped rosado puede verse tan claro como el disco en gris, por eso
    # lo que decide es el contraste con su propio anillo, no el brillo absoluto)
    mediana_placa = float(np.median(gris[mascara])) if mascara is not None else float(np.median(gris))
    modos = [dict(claro_min=195, contraste_min=0),
             dict(claro_min=mediana_placa, contraste_min=20, pct=50)]
    for modo in modos:
        # 1. Primera pasada para conocer el radio típico de los discos de ESTA foto
        #    (Hough a veces da radios un poco grandes; los discos buenos dan el radio real).
        seguros = [(x, y, r) for x, y, r in candidatos if _es_disco(gris, x, y, r, **modo)]
        if not seguros:
            continue
        r_tipico = float(np.median([r for _, _, r in seguros]))
        # 2. Se revisan todos los candidatos con ese radio
        discos = []
        for x, y, _ in candidatos:
            if _es_disco(gris, x, y, r_tipico, **modo):
                if all(np.hypot(x - u[0], y - u[1]) > 2 * r_tipico for u in discos):  # sin repetidos
                    discos.append((float(x), float(y), r_tipico))
        if discos:
            return discos
    return []


def completar_cuadricula(gris, discos):
    ##
    # Si los discos están en una cuadrícula (como en las placas SIRscan), busca los que
    # faltan en los cruces de filas y columnas. Hough a veces no "ve" un disco que está
    # sobre césped muy claro.
    ##
    if len(discos) < 6:
        return discos
    r = discos[0][2]

    def grupos(valores):  # agrupa coordenadas cercanas (misma fila o columna)
        valores = sorted(valores)
        g = [[valores[0]]]
        for v in valores[1:]:
            if v - g[-1][-1] < 3 * r:
                g[-1].append(v)   # está cerca del anterior: misma fila/columna
            else:
                g.append([v])     # empieza una fila/columna nueva
        return [float(np.mean(x)) for x in g if len(x) >= 2]

    columnas = grupos([d[0] for d in discos])
    filas = grupos([d[1] for d in discos])
    nuevos = list(discos)
    for cy in filas:
        for cx in columnas:
            if any(np.hypot(cx - d[0], cy - d[1]) < 2 * r for d in nuevos):
                continue
            # se busca el disco en una ventana alrededor del cruce: centro de lo más claro
            x0, y0 = int(max(cx - 2 * r, 0)), int(max(cy - 2 * r, 0))
            ventana = gris[y0:int(cy + 2 * r), x0:int(cx + 2 * r)]
            if ventana.size == 0:
                continue
            # centro del círculo de tamaño "disco" más claro dentro de la ventana
            nucleo = np.zeros((2 * int(r) + 1, 2 * int(r) + 1), np.float32)
            cv2.circle(nucleo, (int(r), int(r)), int(r * 0.75), 1, -1)
            promedio = cv2.filter2D(ventana.astype(np.float32), -1, nucleo / nucleo.sum())
            yy, xx = np.unravel_index(np.argmax(promedio), promedio.shape)
            x, y = x0 + xx, y0 + yy
            # en un cruce de la cuadrícula ya se espera un disco: basta con que sea blanco por dentro
            dentro = np.zeros_like(gris)
            cv2.circle(dentro, (int(x), int(y)), int(r * 0.75), 255, -1)
            if np.percentile(gris[dentro > 0], 25) >= 200:
                nuevos.append((float(x), float(y), r))
    return nuevos


def mascara_placa(gris, forma="cuadrada", margen=0.08):
    ##
    # Zona útil de la placa (sin la pared, que refleja la luz).
    # "cuadrada": se quita un margen del 8 % por cada lado.
    # "redonda": se busca el círculo de la placa y se usa el 92 % de su radio.
    ##
    alto, ancho = gris.shape
    mascara = np.zeros_like(gris, dtype=bool)
    if forma == "redonda":
        lado = min(alto, ancho)
        c = cv2.HoughCircles(cv2.medianBlur(gris, 7), cv2.HOUGH_GRADIENT, dp=2, minDist=lado,
                             param1=60, param2=40, minRadius=int(0.3 * lado), maxRadius=int(0.52 * lado))
        if c is not None:
            x, y, r = c[0, 0]
            m = np.zeros_like(gris)
            cv2.circle(m, (int(x), int(y)), int(r * (1 - margen)), 255, -1)
            return m > 0
    mascara[int(margen * alto):int((1 - margen) * alto), int(margen * ancho):int((1 - margen) * ancho)] = True
    return mascara


def medir_halos(gris, discos, px_por_mm, mascara, percentil=75, halo_max_mm=48, fraccion_borde=0.5):
    ##
    # Diámetro del halo (mm) de cada disco. 6 mm significa "sin halo" (solo el disco).
    # Devuelve (diametros, caracteristicas): las características de cada disco son las
    # que usa el Random Forest (ver CARACTERISTICAS más abajo).
    ##
    alto, ancho = gris.shape
    # Se "borran" los discos (inpaint) para que su blanco no se riegue al suavizar
    sin_discos = np.zeros_like(gris)
    for x, y, r in discos:
        cv2.circle(sin_discos, (int(x), int(y)), int(r * 1.25), 255, -1)
    limpia = cv2.inpaint(gris, sin_discos, 5, cv2.INPAINT_TELEA)
    suave = cv2.GaussianBlur(limpia, (0, 0), 0.7 * px_por_mm).astype(np.float32)

    # Umbral entre agar sin bacterias (oscuro) y césped (claro): Otsu dentro de la placa,
    # sin contar los alrededores inmediatos de los discos
    lejos_discos = mascara.copy()
    for x, y, r in discos:
        m = np.zeros_like(gris)
        cv2.circle(m, (int(x), int(y)), int(r * 1.6), 255, -1)
        lejos_discos &= m == 0
    valores = suave[lejos_discos].astype(np.uint8)
    otsu, _ = cv2.threshold(valores, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    agar = np.median(valores[valores <= otsu])     # nivel típico del agar sin bacterias
    cesped = np.median(valores[valores > otsu])    # nivel típico del césped
    # el borde del halo se pone a una fracción del camino entre agar y césped
    # (EUCAST: se mide hasta donde no hay crecimiento visible, o sea, cerca del lado del agar)
    umbral_global = agar + fraccion_borde * (cesped - agar)

    angulos = np.linspace(0, 2 * np.pi, 180, endpoint=False)
    radios = np.arange(int(3.8 * px_por_mm), int(halo_max_mm / 2 * px_por_mm))
    tramo = max(3, int(1.5 * px_por_mm))
    diametros = []
    caracteristicas = []
    perfil_mm = np.arange(4, 25, 2)  # distancias al centro del disco donde se mide el brillo
    for cx, cy, _ in discos:
        X = (cx + np.outer(radios, np.cos(angulos))).astype(int)
        Y = (cy + np.outer(radios, np.sin(angulos))).astype(int)
        dentro_foto = (X >= 0) & (X < ancho) & (Y >= 0) & (Y < alto)
        valores = suave[np.clip(Y, 0, alto - 1), np.clip(X, 0, ancho - 1)]
        # Umbral LOCAL: la iluminación cambia de un lado a otro de la placa, así que se
        # recalcula con los píxeles cercanos a este disco (si hay suficiente contraste)
        umbral = umbral_global
        cerca = np.zeros_like(gris)
        cv2.circle(cerca, (int(cx), int(cy)), int(radios[-1]), 255, -1)
        locales = suave[(cerca > 0) & lejos_discos].astype(np.uint8)
        if locales.size > 500:
            otsu_l, _ = cv2.threshold(locales, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            agar_l, cesped_l = np.median(locales[locales <= otsu_l]), np.median(locales[locales > otsu_l])
            if cesped_l - agar_l > CONTRASTE_MIN:
                umbral = agar_l + fraccion_borde * (cesped_l - agar_l)
        # ¿Sin halo? Si en el primer 1,5 mm alrededor del disco ya hay césped en más de la mitad
        primeros = valores[:tramo, :][dentro_foto[:tramo, :]]
        frac_cesped_cerca = float((primeros > umbral).mean()) if primeros.size else 0.0

        # perfil radial: brillo mediano a cada distancia, en escala 0 (agar) a 1 (césped)
        contraste = max(cesped - agar, 1.0)
        perfil = []
        for mm in perfil_mm:
            j = min(int(mm / 2 * px_por_mm) - radios[0], len(radios) - 1)
            fila_valida = dentro_foto[j] & mascara[np.clip(Y[j], 0, alto - 1), np.clip(X[j], 0, ancho - 1)]
            perfil.append(float((np.median(valores[j][fila_valida]) - agar) / contraste)
                          if fila_valida.any() else -1.0)

        cruces = []
        en_pared = 0
        for k in range(len(angulos)):
            claro = (dentro_foto[:, k] & (valores[:, k] > umbral)).astype(np.float32)
            # el césped debe seguir claro un tramo (1,5 mm): un rayón o reflejo delgado no cuenta
            sostenido = np.convolve(claro, np.ones(tramo) / tramo, mode="valid") >= 0.8
            claros = np.where(sostenido)[0]
            if len(claros):
                j = claros[0]
                if mascara[Y[j, k], X[j, k]]:  # si el rayo llegó a la pared de la placa, no cuenta
                    cruces.append(radios[j])
                else:
                    en_pared += 1

        # medición con reglas
        if frac_cesped_cerca > SIN_HALO:
            d = 6.0
        elif len(cruces) < 10:  # casi ningún rayo encontró césped: halo muy grande o placa rara
            d = None
        else:
            d = 2 * np.percentile(cruces, percentil) / px_por_mm
            d = 6.0 if d < 8 else round(float(d), 1)
        diametros.append(d)

        # características del disco para el Random Forest
        cruces_mm = 2 * np.array(cruces) / px_por_mm if cruces else np.array([0.0])
        caracteristicas.append([
            d if d is not None else 0.0,                       # diámetro según las reglas
            *np.percentile(cruces_mm, [10, 25, 50, 75, 90]),   # cómo se reparten los cruces
            len(cruces) / len(angulos),                        # rayos que encontraron césped
            en_pared / len(angulos),                           # rayos que chocaron con la pared
            frac_cesped_cerca,                                 # césped pegado al disco
            *perfil,                                           # perfil radial (11 valores)
            (umbral - agar) / contraste,                       # umbral local vs global
            contraste / 255,                                   # contraste agar/césped de la placa
            min(cx, ancho - cx) / ancho, min(cy, alto - cy) / alto,  # cercanía a los bordes
        ])
    return diametros, caracteristicas


def analizar_placa(imagen_bgr, diam_disco_mm=6.0, forma="cuadrada", cuadricula=True, usar_ml=False,
                   correccion_mm=None):
    ##
    # Análisis completo de una foto. Devuelve un diccionario con:
    #   discos (x, y, r en px), px_por_mm, diametros_mm (uno por disco).
    # Lanza ValueError si no encuentra discos.
    # correccion_mm: se suma a cada diámetro medido. Si no se da, se usa la calibrada para
    # cada tipo de foto:
    #   - placa cuadrada (SIRscan, bordes nítidos): 0 mm
    #   - placa redonda (fotos de celular del dataset de Zenodo): -1,5 mm. En esas fotos el
    #     borde del halo es difuso y el umbral (mitad entre agar y césped) cae en la parte de
    #     afuera; los técnicos miden donde empieza el crecimiento. El sesgo era casi el mismo
    #     (+1,9 mm) en halos chicos y grandes, por eso basta con restar una constante.
    #     Elegida con 100 fotos y comprobada con otras 100 que no se usaron para elegirla.
    ##
    gris = cv2.cvtColor(imagen_bgr, cv2.COLOR_BGR2GRAY) if imagen_bgr.ndim == 3 else imagen_bgr
    # Fotos de celular (4000 x 3000 px) se reducen a 1200 px de lado menor: el resultado en mm
    # es el mismo (la escala sale del propio disco) y el análisis es unas 10 veces más rápido.
    # Al final las posiciones se devuelven en píxeles de la foto original.
    reduccion = min(1.0, 1200 / min(gris.shape))
    if reduccion < 1:
        gris = cv2.resize(gris, None, fx=reduccion, fy=reduccion, interpolation=cv2.INTER_AREA)
    mascara = mascara_placa(gris, forma)
    discos = detectar_discos(gris, mascara)
    if cuadricula:
        discos = completar_cuadricula(gris, discos)
    if not discos:
        raise ValueError("No se encontraron discos de antibiótico en la foto.")
    # escala: radio típico de los discos (en px) / radio real del disco (en mm)
    px_por_mm = float(np.median([r for _, _, r in discos])) / (diam_disco_mm / 2)
    # orden de lectura: por filas (de arriba a abajo) y dentro de cada fila de izquierda a derecha
    # (discos con una diferencia de altura menor a 3 radios se consideran de la misma fila)
    discos = sorted(discos, key=lambda d: d[1])
    filas, actual = [], [discos[0]]
    for d in discos[1:]:
        if d[1] - actual[-1][1] < 3 * d[2]:
            actual.append(d)
        else:
            filas.append(actual)
            actual = [d]
    filas.append(actual)
    discos = [d for f in filas for d in sorted(f, key=lambda d: d[0])]
    diametros, caracteristicas = medir_halos(gris, discos, px_por_mm, mascara)
    if correccion_mm is None:
        correccion_mm = 0.0 if forma == "cuadrada" else -1.5
    if correccion_mm:
        # 6 mm (sin halo) y None (no se pudo medir) se dejan igual
        diametros = [d if d is None or d == 6.0 else
                     (6.0 if d + correccion_mm < 8 else round(d + correccion_mm, 1))
                     for d in diametros]
    if reduccion < 1:  # de vuelta a píxeles de la foto original
        discos = [(x / reduccion, y / reduccion, r / reduccion) for x, y, r in discos]
        px_por_mm /= reduccion
    resultado = {"discos": discos, "px_por_mm": px_por_mm, "diametros_mm": diametros,
                 "diametros_reglas": list(diametros), "caracteristicas": caracteristicas, "ml": False}
    # Si existe el Random Forest entrenado (entrenar_halos.py) y se pidió, corrige las mediciones
    if usar_ml and modelo_disponible():
        caract = np.array(caracteristicas)
        prediccion = medicion_base(caract) + _cargar_modelo().predict(caract)  # reglas + corrección
        resultado["diametros_mm"] = [6.0 if p < 7 else round(float(p), 1) for p in prediccion]
        resultado["ml"] = True
    return resultado


def interpretar(diametro, corte_R, corte_S):
    ##
    # Categoría EUCAST: S si el halo >= corte S; R si el halo < corte R; si no, I
    # (I = "sensible con exposición aumentada").
    ##
    # Sin dato (None o NaN, que es como pandas guarda una celda vacía) no hay categoría
    if any(v is None or (isinstance(v, float) and np.isnan(v)) for v in (diametro, corte_R, corte_S)):
        return None
    if diametro >= corte_S:
        return "S"
    if diametro < corte_R:
        return "R"
    return "I"


def dibujar_halos(imagen_bgr, resultado, nombres=None):
    ##
    # Dibuja cada halo medido (verde) con su número o nombre y el diámetro en mm.
    ##
    salida = imagen_bgr.copy() if imagen_bgr.ndim == 3 else cv2.cvtColor(imagen_bgr, cv2.COLOR_GRAY2BGR)
    escala = resultado["px_por_mm"]
    for i, ((x, y, r), d) in enumerate(zip(resultado["discos"], resultado["diametros_mm"])):
        nombre = nombres[i] if nombres else str(i + 1)
        if d is not None:
            cv2.circle(salida, (int(x), int(y)), int(d / 2 * escala), (0, 200, 0), 2)
        texto = f"{nombre} {d:.0f}" if d is not None else f"{nombre} ?"
        # letra proporcional al tamaño de la foto, en negro sobre un recuadro blanco
        escala_letra = max(0.4, min(salida.shape[:2]) / 1600)
        grosor = max(1, int(2 * escala_letra))
        (w, h), _ = cv2.getTextSize(texto, cv2.FONT_HERSHEY_SIMPLEX, escala_letra, grosor)
        x0, y0 = int(x - w / 2), int(y + 1.4 * r + h)
        cv2.rectangle(salida, (x0 - 3, y0 - h - 3), (x0 + w + 3, y0 + 4), (255, 255, 255), -1)
        cv2.putText(salida, texto, (x0, y0), cv2.FONT_HERSHEY_SIMPLEX, escala_letra, (0, 0, 0), grosor)
    return cv2.cvtColor(salida, cv2.COLOR_BGR2RGB)
