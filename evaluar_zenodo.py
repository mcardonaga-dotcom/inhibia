##
# Validación externa del módulo de halos con el dataset "AST Annotator image database"
# (Zenodo, CC BY-NC 4.0): placas REDONDAS de E. coli, 6 discos por placa, fotos de celular.
#
# Uso:  python evaluar_zenodo.py          -> 200 fotos al azar (unos 5 minutos)
#       python evaluar_zenodo.py 50       -> 50 fotos al azar
#       python evaluar_zenodo.py todas    -> las 952 fotos (puede tardar más de 20 minutos)
#
# Carpeta esperada:
#   datos/halos_zenodo/measurements.csv
#   datos/halos_zenodo/images/image_0001.jpg ... image_0952.jpg
#
# Referencia: lecturas de técnicos hechas en la app del artículo (manual o asistida por IA,
# siempre revisadas por un humano). Si varios técnicos midieron el mismo disco se usa la
# mediana. Cada disco de la app se empareja con el de la referencia por su posición
# (el CSV trae el centro de cada disco en píxeles de la foto).
##

import os
import sys

import cv2
import numpy as np
import pandas as pd

from analisis_halos import CARACTERISTICAS, analizar_placa, interpretar

CARPETA = os.path.join("datos", "halos_zenodo")
# Puntos de corte EUCAST para Enterobacterales (mm): (corte_R, corte_S) -> S si d >= S, R si d < R
# (AMC: infecciones sistémicas). Verificar contra la tabla EUCAST vigente (v16).
CORTES = {"AMC 30": (19, 19), "CRO 30": (22, 25), "FEP 30": (24, 27),
          "TPZ 36": (20, 20), "AK 30": (18, 18), "LEV 5": (19, 23)}

# --- Referencia: una fila por (foto, antibiótico) ---
datos = pd.read_csv(os.path.join(CARPETA, "measurements.csv"), low_memory=False)
lecturas = datos[(datos["record_type"] == "source_measurement")
                 & (datos["record_status"] == "retained")
                 & datos["measurement_method"].isin(["manual_app", "ai_assisted_app"])
                 & datos["center_x"].notna()
                 & (datos["contaminated"] != 1)]       # placas contaminadas fuera
referencia = (lecturas.groupby(["image", "antibiotic"])
              .agg(ref_mm=("zone_diameter_mm", "median"), n_lectores=("zone_diameter_mm", "size"),
                   cx=("center_x", "median"), cy=("center_y", "median"),
                   r_disco=("disc_radius_px", "median"))
              .reset_index())

fotos = sorted(referencia["image"].unique())
if len(sys.argv) > 1 and sys.argv[1] != "todas":
    n = int(sys.argv[1])
elif len(sys.argv) > 1:
    n = len(fotos)
else:
    n = 200
fotos = list(pd.Series(fotos).sample(min(n, len(fotos)), random_state=0))

filas = []
falsos = 0          # discos que la app encontró y no están en la referencia
sin_discos = []
for i, foto in enumerate(fotos, 1):
    imagen = cv2.imread(os.path.join(CARPETA, "images", foto))  # OpenCV aplica la orientación EXIF
    if imagen is None:
        print("No se pudo leer", foto)
        continue
    try:
        resultado = analizar_placa(imagen, forma="redonda", cuadricula=False)
    except ValueError:
        resultado = {"discos": [], "diametros_mm": [], "caracteristicas": []}
        sin_discos.append(foto)
    tabla = referencia[referencia["image"] == foto]
    usados = set()
    for (x, y, _), d, c in zip(resultado["discos"], resultado["diametros_mm"],
                               resultado["caracteristicas"]):
        distancia = np.hypot(tabla["cx"] - x, tabla["cy"] - y)
        j = distancia.idxmin()
        if distancia[j] > tabla.loc[j, "r_disco"] or j in usados:
            falsos += 1  # no coincide con ningún disco de la referencia
            continue
        usados.add(j)
        fila = tabla.loc[j]
        corte_R, corte_S = CORTES.get(fila["antibiotic"], (np.nan, np.nan))
        filas.append({"foto": foto, "antibiotico": fila["antibiotic"], "ref_mm": fila["ref_mm"],
                      "n_lectores": fila["n_lectores"], "app_mm": d,
                      "ref_SIR": interpretar(fila["ref_mm"], corte_R, corte_S),
                      "app_SIR": interpretar(d, corte_R, corte_S),
                      **dict(zip(CARACTERISTICAS, c))})
    for j in tabla.index.difference(list(usados)):  # discos que la app no encontró
        filas.append({"foto": foto, "antibiotico": tabla.loc[j, "antibiotic"],
                      "ref_mm": tabla.loc[j, "ref_mm"], "n_lectores": tabla.loc[j, "n_lectores"],
                      "app_mm": np.nan})
    if i % 20 == 0:
        print(f"{i}/{len(fotos)} fotos")

r = pd.DataFrame(filas)
r.to_csv("resultados_zenodo.csv", index=False)

encontrados = r["app_mm"].notna()
print("\n=== Detección de discos ===")
print(f"Fotos: {len(fotos)} | sin ningún disco: {len(sin_discos)}")
print(f"Discos de la referencia: {len(r)} | encontrados: {encontrados.sum()} ({encontrados.mean():.1%})")
print(f"Discos de más (no están en la referencia): {falsos}")

medidos = r[encontrados]
error = medidos["app_mm"] - medidos["ref_mm"]
print("\n=== Diámetro del halo (app vs técnicos) ===")
print(f"Error absoluto: media {error.abs().mean():.1f} mm | mediana {error.abs().median():.2f} mm")
print(f"Sesgo (app - técnicos): mediana {error.median():+.1f} mm")
print(f"Dentro de ±2 mm: {(error.abs() <= 2).mean():.0%} | dentro de ±3 mm: {(error.abs() <= 3).mean():.0%}")

cat = medidos[medidos["ref_SIR"].notna() & medidos["app_SIR"].notna()]
print("\n=== Categoría S / I / R (EUCAST) ===")
print(f"Acuerdo: {(cat['ref_SIR'] == cat['app_SIR']).mean():.1%} ({len(cat)} discos)")
print(f"Errores muy graves (app S, técnicos R): {((cat['ref_SIR'] == 'R') & (cat['app_SIR'] == 'S')).mean():.1%}")
print(f"Errores graves (app R, técnicos S): {((cat['ref_SIR'] == 'S') & (cat['app_SIR'] == 'R')).mean():.1%}")
print(pd.crosstab(cat["ref_SIR"], cat["app_SIR"], rownames=["técnicos"], colnames=["app"]))

print("\n=== Error mediano por antibiótico (mm) ===")
print(medidos.assign(err=error.abs()).groupby("antibiotico")["err"].median().round(2).to_string())

# Para comparar: ¿cuánto difieren los técnicos entre sí? (discos medidos por 2 o más)
varios = lecturas[lecturas["image"].isin(fotos)].groupby(["image", "antibiotic"])["zone_diameter_mm"]
dif_humanos = varios.apply(lambda v: (v - v.median()).abs().median() if len(v) > 1 else np.nan).dropna()
if len(dif_humanos):
    print(f"\nTécnicos entre sí: diferencia mediana a la mediana del grupo {dif_humanos.median():.2f} mm "
          f"({len(dif_humanos)} discos con 2+ lectores)")
print("\nDetalle disco por disco en resultados_zenodo.csv")