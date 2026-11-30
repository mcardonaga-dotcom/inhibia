##
# Entrena el Random Forest "placa de Petri / no placa" y lo guarda en modelo_placa.joblib
#
# Uso (en la terminal, desde la carpeta del proyecto):
#     python entrenar_placa.py
#
# Fotos que SÍ son placas (clase 1):
#   datos/makrai/*.jpg            Makrai et al. 2023, 369 fotos, 24 especies
#   datos/agar_demo/*.jpg         AGAR (Majchrowska et al. 2021)
#   datos/agar_prueba/**/*.jpg    AGAR (todas las fotos que no están en agar_demo)
# Fotos que NO son placas (clase 0):
#   datos/no_placas/**            cualquier .jpg/.png. Aquí va Caltech-101
#                                 (Fei-Fei, Fergus y Perona 2004, CC BY 4.0) y otras
#                                 imágenes (capturas, texto, relojes...)
#
# Validación: validación cruzada por GRUPOS. Las fotos de una misma especie (o de una
# misma categoría de Caltech) quedan siempre juntas, en entrenamiento o en prueba,
# nunca repartidas. Así se mide si el modelo funciona con especies/objetos que no vio.
##

import glob
import os
import random

import cv2
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict

from placa_ml import NOMBRES, RUTA_MODELO, caracteristicas_placa

MAX_POR_CATEGORIA = 15  # Caltech tiene hasta 800 fotos por categoría; con 15 basta
random.seed(0)

# 1. Lista de fotos con su clase y su grupo
fotos = []
for ruta in sorted(glob.glob("datos/makrai/*.jpg")):
    especie = os.path.basename(ruta).split("_")[0]  # sp01, sp02...
    fotos.append((ruta, 1, "makrai_" + especie))
for ruta in sorted(glob.glob("datos/agar_demo/*.jpg") + glob.glob("datos/agar_prueba/**/*.jpg", recursive=True)):
    fotos.append((ruta, 1, "agar_" + os.path.basename(os.path.dirname(ruta))))  # demo, bright, dark, vague

negativas = {}
for ruta in glob.glob("datos/no_placas/**/*.*", recursive=True):
    if ruta.lower().endswith((".jpg", ".jpeg", ".png")):
        categoria = os.path.basename(os.path.dirname(ruta))  # nombre de la carpeta
        negativas.setdefault(categoria, []).append(ruta)
for categoria, rutas in sorted(negativas.items()):
    random.shuffle(rutas)
    for ruta in rutas[:MAX_POR_CATEGORIA]:
        fotos.append((ruta, 0, "no_" + categoria))

print(f"Placas: {sum(c for _, c, _ in fotos)} | No placas: {sum(1 - c for _, c, _ in fotos)}")

# 2. Medir las características de cada foto
X, y, grupos, rutas = [], [], [], []
for i, (ruta, clase, grupo) in enumerate(fotos):
    imagen = cv2.imread(ruta)
    if imagen is None:
        continue
    X.append(caracteristicas_placa(imagen))
    y.append(clase)
    grupos.append(grupo)
    rutas.append(ruta)
    if i % 100 == 0:
        print(f"  {i}/{len(fotos)} fotos medidas")
X, y = np.array(X), np.array(y)

# 3. Validación cruzada por grupos (5 partes)
modelo = RandomForestClassifier(n_estimators=300, class_weight="balanced",
                                min_samples_leaf=2, random_state=0)
validacion = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=0)
prob = cross_val_predict(modelo, X, y, groups=grupos, cv=validacion, method="predict_proba")[:, 1]
prediccion = (prob >= 0.5).astype(int)

print("\n=== Validación cruzada por grupos ===")
print(classification_report(y, prediccion, target_names=["no placa", "placa"], digits=3))
print("Matriz de confusión (filas = real, columnas = predicho):")
print(pd.DataFrame(confusion_matrix(y, prediccion),
                   index=["real: no placa", "real: placa"], columns=["pred: no placa", "pred: placa"]))

errores = pd.DataFrame({"foto": rutas, "real": y, "prob_placa": prob.round(3)})
errores = errores[prediccion != y]
print(f"\nFotos mal clasificadas ({len(errores)}):")
print(errores.to_string(index=False))

# 4. Entrenar con todas las fotos y guardar el modelo
modelo.fit(X, y)
joblib.dump(modelo, RUTA_MODELO)

importancia = pd.Series(modelo.feature_importances_, index=NOMBRES).sort_values(ascending=False)
print("\nCaracterísticas más importantes para el modelo:")
print(importancia.round(3).to_string())
print(f"\nModelo guardado en {RUTA_MODELO}")