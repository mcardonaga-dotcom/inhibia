##
# Entrena el Random Forest que predice cuántas colonias hay en cada mancha
# (0 = basura, 1, 2, 3, 4 o más) y lo guarda en modelo_colonias.joblib
#
# Uso (en la terminal, desde la carpeta del proyecto):
#     python entrenar_colonias.py
#
# Fotos: datos/makrai (369 fotos, annot_tab.csv), datos/agar_demo y datos/agar_prueba (con .json)
#
# Validación por grupos: cada especie de Makrai es un grupo, y en AGAR cada tipo de
# iluminación (demo, bright, dark, vague) es un grupo. Cada foto se evalúa con un modelo
# que NO vio ninguna foto de su grupo: así se mide si funciona con especies o
# iluminaciones nuevas. Se compara contra el método clásico.
##

import glob
import json
import os

import cv2
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupKFold, cross_val_predict

from colonias_ml import MARGEN_ML, MAXIMO, NOMBRES, RUTA_MODELO, caracteristicas_colonias, colonias_por_mancha
from conteo_ufc import centros_colonias, contar_colonias, evaluar_contra_experto


def cajas_agar(ruta_json):
    with open(ruta_json) as f:
        return json.load(f)["labels"]


# 1. Lista de fotos: (ruta, cajas del experto, grupo)
fotos = []
anotaciones = pd.read_csv("datos/makrai/annot_tab.csv")
for ruta in sorted(glob.glob("datos/makrai/*.jpg")):
    nombre = os.path.basename(ruta)
    filas = anotaciones[anotaciones["image_name"] == nombre]
    cajas = [{"x": c.bbox_x, "y": c.bbox_y, "width": c.bbox_width, "height": c.bbox_height}
             for c in filas.itertuples()]
    fotos.append((ruta, cajas, nombre.split("_")[0]))
for ruta in sorted(glob.glob("datos/agar_demo/*.jpg")):
    fotos.append((ruta, cajas_agar(ruta[:-4] + ".json"), "agar_demo"))
for ruta in sorted(glob.glob("datos/agar_prueba/**/*.jpg", recursive=True)):
    if os.path.exists(ruta[:-4] + ".json"):
        iluminacion = os.path.basename(os.path.dirname(ruta))  # bright, dark o vague
        fotos.append((ruta, cajas_agar(ruta[:-4] + ".json"), "agar_" + iluminacion))
print(f"Fotos para entrenar: {len(fotos)}")


def medir_foto(ruta, cajas):
    ##
    # Detecta las manchas, mide sus características y cuenta cuántas colonias del
    # experto hay en cada una. También calcula el resultado del método clásico.
    ##
    imagen = cv2.imread(ruta)
    try:
        n, etiquetas, info = contar_colonias(imagen, margen_borde=MARGEN_ML)
        _, et_clasico, info_clasico = contar_colonias(imagen)
    except ValueError:
        return None
    X, ids, _ = caracteristicas_colonias(imagen, etiquetas, info)
    cuenta, perdidas = colonias_por_mancha(etiquetas, info, cajas)
    y = np.array([min(cuenta.get(i, 0), MAXIMO) for i in ids])
    y_real = np.array([cuenta.get(i, 0) for i in ids])  # sin el tope de 4, para evaluar
    clasico = evaluar_contra_experto(centros_colonias(et_clasico, info_clasico["escala"]), cajas)
    return X, y, y_real, perdidas, clasico


# 2. Medir todas las fotos
X_total, y_total, y_real_total, foto_de, grupos = [], [], [], [], []
resumen = []
for k, (ruta, cajas, grupo) in enumerate(fotos):
    medido = medir_foto(ruta, cajas)
    if medido is None:
        continue
    X, y, y_real, perdidas, clasico = medido
    X_total.append(X)
    y_total.append(y)
    y_real_total.append(y_real)
    foto_de += [len(resumen)] * len(y)
    grupos += [grupo] * len(y)
    resumen.append({"foto": ruta, "grupo": grupo, "experto": len(cajas), "perdidas": perdidas,
                    "VP_clasico": clasico[0], "FP_clasico": clasico[1], "FN_clasico": clasico[2]})
    if k % 25 == 0:
        print(f"  {k}/{len(fotos)} fotos medidas")
X_total = np.vstack(X_total)
y_total = np.concatenate(y_total)
y_real_total = np.concatenate(y_real_total)
foto_de = np.array(foto_de)
resumen = pd.DataFrame(resumen)
print(f"Manchas candidatas: {len(y_total)} | sin colonia (basura): {(y_total == 0).sum()}")

# 3. Validación cruzada por grupos
modelo = RandomForestClassifier(n_estimators=200, min_samples_leaf=2, n_jobs=-1, random_state=0)
prediccion = cross_val_predict(modelo, X_total, y_total, groups=grupos, cv=GroupKFold(n_splits=5))


def evaluar(pred, y_real, foto_de, resumen):
    # Para cada mancha: VP = min(predicho, real); FP = lo que sobra; FN = lo que falta
    filas = resumen.copy()
    filas["VP_ml"] = [np.minimum(pred[foto_de == i], y_real[foto_de == i]).sum() for i in range(len(filas))]
    filas["FP_ml"] = [np.maximum(pred[foto_de == i] - y_real[foto_de == i], 0).sum() for i in range(len(filas))]
    filas["FN_ml"] = [np.maximum(y_real[foto_de == i] - pred[foto_de == i], 0).sum() for i in range(len(filas))]
    filas["FN_ml"] += filas["perdidas"]  # colonias que ninguna mancha tocó
    filas["conteo_ml"] = [pred[foto_de == i].sum() for i in range(len(filas))]
    return filas


def metricas(vp, fp, fn):
    p = vp / (vp + fp) if vp + fp else 0
    r = vp / (vp + fn) if vp + fn else 0
    return f"precisión {p:.2f} | sensibilidad {r:.2f} | F1 {2 * p * r / (p + r) if p + r else 0:.2f}"


def reporte(filas, titulo):
    contables = filas[(filas["experto"] >= 30) & (filas["experto"] <= 300)]
    for nombre, grupo in (("todas las fotos", filas), ("rango contable 30-300", contables)):
        print(f"\n=== {titulo} — {nombre} ({len(grupo)} fotos) ===")
        print("  Clásico:       ", metricas(grupo.VP_clasico.sum(), grupo.FP_clasico.sum(), grupo.FN_clasico.sum()))
        print("  Random Forest: ", metricas(grupo.VP_ml.sum(), grupo.FP_ml.sum(), grupo.FN_ml.sum()))
        if "conteo_clasico" in grupo:
            err_c = (abs(grupo.conteo_clasico - grupo.experto) / grupo.experto * 100).median()
            err_m = (abs(grupo.conteo_ml - grupo.experto) / grupo.experto * 100).median()
            print(f"  Error típico del conteo (mediana): clásico {err_c:.0f} % | Random Forest {err_m:.0f} %")


filas = evaluar(prediccion, y_real_total, foto_de, resumen)
filas["conteo_clasico"] = filas.VP_clasico + filas.FP_clasico
reporte(filas[filas.grupo.str.startswith("sp")], "Makrai (validación por grupos)")
reporte(filas[filas.grupo.str.startswith("agar")], "AGAR (validación por grupos)")
filas.to_csv("resultados_colonias.csv", index=False)

# 4. Entrenar con todo y guardar
modelo.fit(X_total, y_total)
joblib.dump(modelo, RUTA_MODELO)
importancia = pd.Series(modelo.feature_importances_, index=NOMBRES).sort_values(ascending=False)
print("\nCaracterísticas más importantes:")
print(importancia.round(3).to_string())

print(f"\nModelo guardado en {RUTA_MODELO}")