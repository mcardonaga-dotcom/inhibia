##
# Módulo de análisis dosis-respuesta: modelo logístico de 4 parámetros (4PL) y CMI.
##

import numpy as np
from scipy.optimize import curve_fit


def modelo_4pl(x, arriba, abajo, ic50, h):
    # Curva logística de 4 parámetros (forma de S invertida).#
    return abajo + (arriba - abajo) / (1 + (x / ic50) ** h)


def ajustar_4pl(concentraciones, crecimiento):
    # Ajusta el modelo 4PL a los datos y devuelve parámetros, errores y R². #
    x = np.asarray(concentraciones, dtype=float)
    y = np.asarray(crecimiento, dtype=float)

    # Límites: [mínimos] y [máximos] permitidos para cada parámetro
    limites = (
        [0, -10, x.min() / 10, 0.1],      # arriba, abajo, ic50, h (mínimos)
        [200, 50, x.max() * 10, 100],     # arriba, abajo, ic50, h (máximos)
    )

    # Valores iniciales: un punto de partida razonable para que SciPy busque.
    # np.clip los mete dentro de los límites (si no, curve_fit da error).
    valores_iniciales = np.clip(
        [y.max(), y.min(), np.median(x), 2], limites[0], limites[1]
    )

    parametros, covarianza = curve_fit(
        modelo_4pl, x, y, p0=valores_iniciales, bounds=limites, maxfev=20000
    )
    errores = np.sqrt(np.diag(covarianza))

    # R²: qué tanto explica la curva la variación de los datos
    residuos = y - modelo_4pl(x, *parametros)
    r2 = 1 - np.sum(residuos ** 2) / np.sum((y - y.mean()) ** 2)

    nombres = ["arriba", "abajo", "ic50", "h"]
    return {
        "parametros": dict(zip(nombres, parametros)),
        "errores": dict(zip(nombres, errores)),
        "r2": r2,
    }


def calcular_cmi(concentraciones, crecimiento, umbral=10):
    ##
    # CMI = menor concentración probada con crecimiento <= umbral (%),
    # siempre que todas las concentraciones mayores también estén por debajo.
    # Devuelve None si ninguna concentración inhibe.
    ##
    pares = sorted(zip(concentraciones, crecimiento))
    for i, (conc, crec) in enumerate(pares):
        if all(c <= umbral for _, c in pares[i:]):
            return conc
    return None


# ---- Prueba rápida: solo se ejecuta si corres este archivo directamente ---- #
if __name__ == "__main__":
    import pandas as pd

    for nombre, archivo, unidad in [
        ("Ciprofloxacina", "datos/cipro_20h.csv", "ng/mL"),
        ("Tetraciclina", "datos/tetra_20h.csv", "µg/mL"),
    ]:
        datos = pd.read_csv(archivo)
        x, y = datos["concentracion"], datos["crecimiento_pct"]

        resultado = ajustar_4pl(x, y)
        p, e = resultado["parametros"], resultado["errores"]
        cmi = calcular_cmi(x, y)

        print(f"\n{nombre}")
        print(f"  IC50  = {p['ic50']:.3f} ± {e['ic50']:.3f} {unidad}")
        print(f"  Hill  = {p['h']:.2f} ± {e['h']:.2f}")
        print(f"  R²    = {resultado['r2']:.4f}")
        print(f"  CMI   = {cmi} {unidad}")