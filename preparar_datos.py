###
# Prepara los datos dosis-respuesta a partir del dataset público:
# Broughton, J., Goossens, L., El Karoui, M., & Fraisse, A. (2024).
# Cell growth dataset ... (Version v2) [Dataset]. Zenodo.
# https://doi.org/10.5281/zenodo.15311905
###
import re
import numpy as np
import pandas as pd

ARCHIVO = "datos/growth-OD600-Blank_correct.xlsx"
TIEMPO_LECTURA = 20  # [h] horas (lectura estándar de microdilución: 18 ± 2 h)

# 1. Leer el Excel sin encabezados
crudo = pd.read_excel(ARCHIVO, header=None)

tiempos = crudo.iloc[1, 3:].astype(float).values   # fila 2 de Excel: tiempo en horas
contenido = crudo.iloc[2:, 2].values                # columna C: qué hay en cada pozo
od = crudo.iloc[2:, 3:].astype(float).values        # todas las lecturas de DO600

# 2. Buscar la columna cuyo tiempo esté más cerca de 20 h
col = np.argmin(np.abs(tiempos - TIEMPO_LECTURA))
print(f"Tiempo de lectura usado: {tiempos[col]:.2f} h")

# 3. DO promedio de los controles positivos (100 % de crecimiento)
es_control = np.array([c.startswith("Positive") for c in contenido])
do_control = od[es_control, col].mean()


def curva_un_antibiotico(prefijo):
    ## Devuelve una tabla con los pozos que tienen SOLO un antibiótico. ##
    filas = []
    for i, c in enumerate(contenido):
        if c.startswith(prefijo) and "+" not in c:
            concentracion = float(re.findall(r"[\d.]+", c)[0])
            filas.append({
                "concentracion": concentracion,
                "DO600": od[i, col],
                "crecimiento_pct": od[i, col] / do_control * 100,
            })
    return pd.DataFrame(filas).sort_values("concentracion")


cipro = curva_un_antibiotico("Cipro")   # concentración en ng/mL
tetra = curva_un_antibiotico("Tet")     # concentración en µg/mL

print("\nCiprofloxacina sola (ng/mL):")
print(cipro.round(3).to_string(index=False))
print("\nTetraciclina sola (µg/mL):")
print(tetra.round(3).to_string(index=False))

cipro.to_csv("datos/cipro_20h.csv", index=False)
tetra.to_csv("datos/tetra_20h.csv", index=False)