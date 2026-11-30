##
# Entrena un Random Forest que corrige la medición de los halos y lo guarda en
# modelo_halos.joblib. Después la app lo puede usar con analizar_placa(..., usar_ml=True).
#
# Idea: el método de reglas (analisis_halos.py) mide cada halo y además describe el disco
# con 24 características (perfil de brillo, cuántos rayos chocaron con la pared, si está en
# una esquina...). El modelo aprende, con los 3500 discos de SIRscan, cuánto hay que
# corregir la medición de las reglas para llegar al diámetro que midió SIRscan.
#
# Validación por grupos: las placas están en 7 series (1.x.x, 2.x.x ... 7.x.x). Cada serie
# se predice con un modelo entrenado SOLO con las otras 6.
#
# Uso:  python entrenar_halos.py
# Necesita: referencia_halos.csv (de preparar_halos.py)
##

import os

import cv2
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GroupKFold, cross_val_predict

from analisis_halos import CARACTERISTICAS, RUTA_MODELO, analizar_placa, interpretar, medicion_base

# Igual que en evaluar_halos.py: cada lugar de la cuadrícula 4x4 tiene un antibiótico fijo
CARPETA = os.path.join("datos", "halos_sirscan")
CUADRICULA = [["AM10", "FEP", "FOX", "MEM"],
              ["CPD", "AMC", "CRO", "TPZ"],
              ["CAZ", ("FF", "AK"), ("F100", "TOB"), "CN"],
              ["ETP", "CIP", "PEF", "SXT"]]
POSICIONES = [0.14, 0.385, 0.63, 0.875]
ESTANDAR = {a for fila in CUADRICULA for x in fila for a in (x if isinstance(x, tuple) else (x,))}

ARCHIVO_CARACT = "caracteristicas_halos.csv"  # se guarda para no volver a medir todo

# 1. Medir las características de todos los discos (tarda; si ya existen, se reutilizan)
if os.path.exists(ARCHIVO_CARACT):
    datos = pd.read_csv(ARCHIVO_CARACT)
    print(f"Usando {ARCHIVO_CARACT} ya calculado (bórralo si cambias analisis_halos.py)")
else:
    referencia = pd.read_csv(os.path.join(CARPETA, "referencia_halos.csv"))
    filas = []
    for placa, tabla in referencia.groupby("placa", sort=False):
        if not set(tabla["abreviatura"]) <= ESTANDAR:
            continue  # panel de antibióticos distinto (ver evaluar_halos.py)
        imagen = cv2.imread(os.path.join(CARPETA, "originales", tabla["foto"].iloc[0]))
        try:
            resultado = analizar_placa(imagen)
        except ValueError:
            continue
        tabla = tabla.set_index("abreviatura")
        alto, ancho = imagen.shape[:2]
        usados = set()
        for (x, y, _), caract in zip(resultado["discos"], resultado["caracteristicas"]):
            columna = int(np.argmin(np.abs(np.array(POSICIONES) - x / ancho)))
            fila_c = int(np.argmin(np.abs(np.array(POSICIONES) - y / alto)))
            if (fila_c, columna) in usados:
                continue
            usados.add((fila_c, columna))
            opciones = CUADRICULA[fila_c][columna]
            opciones = opciones if isinstance(opciones, tuple) else (opciones,)
            presentes = [a for a in opciones if a in tabla.index]
            if not presentes:
                continue
            ref = tabla.loc[presentes[0]]
            filas.append(dict(zip(CARACTERISTICAS, caract),
                              placa=placa, serie=placa.split(".")[0], antibiotico=presentes[0],
                              ref_mm=ref["halo_mm"], ref_SIR=ref["interpretacion"],
                              corte_R=ref["corte_R_mm"], corte_S=ref["corte_S_mm"]))
        print(placa, "medida")
    datos = pd.DataFrame(filas)
    datos.to_csv(ARCHIVO_CARACT, index=False)

datos = datos.dropna(subset=["ref_mm"])
X = datos[CARACTERISTICAS].values
# El modelo NO predice el diámetro desde cero: predice la CORRECCIÓN que hay que sumarle a la
# medición de las reglas. Así, cuando no está seguro, se queda cerca de las reglas.
base = medicion_base(datos[CARACTERISTICAS].values)
y = datos["ref_mm"].values - base
print(f"\nDiscos: {len(datos)} | placas: {datos['placa'].nunique()} | series: {datos['serie'].nunique()}")

# 2. Validación cruzada por series
modelo = RandomForestRegressor(n_estimators=300, min_samples_leaf=3, n_jobs=-1, random_state=0)
prediccion = cross_val_predict(modelo, X, y, groups=datos["serie"],
                               cv=GroupKFold(n_splits=datos["serie"].nunique()))
prediccion = base + prediccion
datos["ml_mm"] = np.where(prediccion < 7, 6.0, np.round(prediccion, 1))


def resumen(columna, nombre):
    err = datos[columna] - datos["ref_mm"]
    sir = [interpretar(d, r, s) for d, r, s in zip(datos[columna], datos["corte_R"], datos["corte_S"])]
    cat = datos.assign(app_SIR=sir)
    cat = cat[cat["ref_SIR"].isin(["S", "I", "R"]) & cat["app_SIR"].notna()]
    print(f"  {nombre:14s} mediana {err.abs().median():.1f} mm | media {err.abs().mean():.1f} mm | "
          f"±2 mm {(err.abs() <= 2).mean():.0%} | ±3 mm {(err.abs() <= 3).mean():.0%} | "
          f"S/I/R {(cat['ref_SIR'] == cat['app_SIR']).mean():.1%} | "
          f"muy graves {((cat['ref_SIR'] == 'R') & (cat['app_SIR'] == 'S')).mean():.1%} | "
          f"graves {((cat['ref_SIR'] == 'S') & (cat['app_SIR'] == 'R')).mean():.1%}")


datos["d_reglas_ok"] = datos["d_reglas"].replace(0.0, np.nan)
print("\n=== Validación por series (cada serie predicha sin haberla visto) ===")
resumen("d_reglas_ok", "Reglas")
resumen("ml_mm", "Random Forest")

print("\n=== Por serie: error mediano (mm) reglas -> Random Forest ===")
for serie, g in datos.groupby("serie"):
    e_r = (g["d_reglas_ok"] - g["ref_mm"]).abs().median()
    e_m = (g["ml_mm"] - g["ref_mm"]).abs().median()
    print(f"  serie {serie}: {e_r:.1f} -> {e_m:.1f}  ({g['placa'].nunique()} placas)")

print("\n=== Por antibiótico: error mediano (mm) reglas -> Random Forest ===")
por_ab = datos.groupby("antibiotico").apply(
    lambda g: pd.Series({"reglas": (g["d_reglas_ok"] - g["ref_mm"]).abs().median(),
                         "RF": (g["ml_mm"] - g["ref_mm"]).abs().median()}))
print(por_ab.round(1).sort_values("RF").to_string())

# 3. Modelo final con todos los discos
modelo.fit(X, y)
joblib.dump(modelo, RUTA_MODELO)
importancia = pd.Series(modelo.feature_importances_, index=CARACTERISTICAS).sort_values(ascending=False)
print("\nCaracterísticas más importantes:")
print(importancia.head(10).round(3).to_string())
datos.to_csv("resultados_halos_ml.csv", index=False)
print(f"\nModelo guardado en {RUTA_MODELO}")