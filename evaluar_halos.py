##
# Compara las mediciones de la app con las de SIRscan (225 placas, 3600 discos).
#
# Uso:  python evaluar_halos.py
# Necesita haber corrido antes: python preparar_halos.py
#
# En estas placas los discos siempre están en la misma posición (cuadrícula 4x4),
# así se sabe qué antibiótico es cada disco por su lugar en la foto. Si la app no
# encuentra algún disco, solo se pierde ese disco, no la placa entera. Algunas posiciones cambian de antibiótico
# entre placas (FF o AK, F100 o TOB); se usa el que aparezca en la tabla de esa placa.
##

import os

import cv2
import numpy as np
import pandas as pd

from analisis_halos import analizar_placa, interpretar

CARPETA = os.path.join("datos", "halos_sirscan")
CUADRICULA = [["AM10", "FEP", "FOX", "MEM"],
              ["CPD", "AMC", "CRO", "TPZ"],
              ["CAZ", ("FF", "AK"), ("F100", "TOB"), "CN"],
              ["ETP", "CIP", "PEF", "SXT"]]
# centro de cada fila/columna como fracción del ancho/alto de la foto
POSICIONES = [0.14, 0.385, 0.63, 0.875]
ESTANDAR = {a for fila in CUADRICULA for x in fila for a in (x if isinstance(x, tuple) else (x,))}

referencia = pd.read_csv(os.path.join(CARPETA, "referencia_halos.csv"))
filas = []
placas_saltadas = []
for placa, tabla in referencia.groupby("placa", sort=False):
    # 5 placas usan otro panel de antibióticos (SAM, IPM, TGC...) con otra distribución de
    # discos: no se puede saber qué antibiótico es cada disco por su posición
    if not set(tabla["abreviatura"]) <= ESTANDAR:
        placas_saltadas.append((placa, "panel de antibióticos distinto"))
        continue
    imagen = cv2.imread(os.path.join(CARPETA, "originales", tabla["foto"].iloc[0]))
    try:
        resultado = analizar_placa(imagen)
    except ValueError:
        placas_saltadas.append((placa, "sin discos"))
        continue
    tabla = tabla.set_index("abreviatura")
    alto, ancho = imagen.shape[:2]
    usados = set()
    for (x, y, _), diametro in zip(resultado["discos"], resultado["diametros_mm"]):
        # lugar en la cuadrícula según la posición del disco en la foto
        columna = int(np.argmin(np.abs(np.array(POSICIONES) - x / ancho)))
        fila_c = int(np.argmin(np.abs(np.array(POSICIONES) - y / alto)))
        if (fila_c, columna) in usados:
            continue  # dos discos en el mismo lugar: algo raro, se ignora el segundo
        usados.add((fila_c, columna))
        opciones = CUADRICULA[fila_c][columna]
        opciones = opciones if isinstance(opciones, tuple) else (opciones,)
        presentes = [a for a in opciones if a in tabla.index]
        if not presentes:
            continue  # en esta placa ese lugar tiene otro antibiótico
        fila = tabla.loc[presentes[0]]
        filas.append({
            "placa": placa, "antibiotico": presentes[0], "especie": fila["especie"],
            "ref_mm": fila["halo_mm"], "app_mm": diametro,
            "ref_SIR": fila["interpretacion"],
            "app_SIR": interpretar(diametro, fila["corte_R_mm"], fila["corte_S_mm"]),
        })
    print(placa, "listo")

r = pd.DataFrame(filas)
r.to_csv("resultados_halos.csv", index=False)
medidos = r.dropna(subset=["ref_mm", "app_mm"])
error = medidos["app_mm"] - medidos["ref_mm"]

print("\n=== Diámetro del halo (app vs SIRscan) ===")
print(f"Discos comparados: {len(medidos)} | sin medición de la app: {r['app_mm'].isna().sum()}")
print(f"Error absoluto: media {error.abs().mean():.1f} mm | mediana {error.abs().median():.1f} mm")
print(f"Sesgo (app - SIRscan): {error.mean():+.1f} mm")
print(f"Dentro de ±2 mm: {(error.abs() <= 2).mean():.0%} | dentro de ±3 mm: {(error.abs() <= 3).mean():.0%}")

# Acuerdo de categoría (sin las que SIRscan no leyó)
cat = r[r["ref_SIR"].isin(["S", "I", "R"]) & r["app_SIR"].notna()]
acuerdo = (cat["ref_SIR"] == cat["app_SIR"]).mean()
muy_grave = ((cat["ref_SIR"] == "R") & (cat["app_SIR"] == "S")).mean()  # dice S y era R
grave = ((cat["ref_SIR"] == "S") & (cat["app_SIR"] == "R")).mean()      # dice R y era S
print("\n=== Categoría S / I / R ===")
print(f"Acuerdo: {acuerdo:.1%} ({len(cat)} discos)")
print(f"Errores muy graves (app S, SIRscan R): {muy_grave:.1%}")
print(f"Errores graves (app R, SIRscan S): {grave:.1%}")
print(pd.crosstab(cat["ref_SIR"], cat["app_SIR"], rownames=["SIRscan"], colnames=["app"]))

print("\n=== Error mediano por antibiótico (mm) ===")
print(medidos.assign(err=error.abs()).groupby("antibiotico")["err"].median().round(1).sort_values().to_string())

print(f"\nPlacas saltadas: {len(placas_saltadas)}")
for p, motivo in placas_saltadas:
    print("  ", p, motivo)
print("\nDetalle disco por disco en resultados_halos.csv")