##
# Evaluación del conteo automático con el dataset de Makrai et al. (2023),
# Scientific Data 10:497. Figshare: doi 10.6084/m9.figshare.22022540 (CC BY 4.0).
# 369 fotos de 24 especies, anotadas por expertos con cajas (annot_tab.csv).
#
# Uso (desde la terminal, en la carpeta del proyecto):
#     python evaluar_makrai.py datos/makrai
# La carpeta debe tener las fotos .jpg, annot_tab.csv e images.xls.
# Se prueba con dos tamaños mínimos de colonia (2 % y 1 % del radio), porque
# Makrai tiene especies de colonias muy pequeñas.
# Guarda los resultados foto por foto en resultados_makrai.csv
##

import os
import sys

import cv2
import pandas as pd

from conteo_ufc import centros_colonias, contar_colonias, evaluar_contra_experto

carpeta = sys.argv[1] if len(sys.argv) > 1 else "datos/makrai"
anotaciones = pd.read_csv(os.path.join(carpeta, "annot_tab.csv"))
fotos = pd.read_excel(os.path.join(carpeta, "images.xls"))  # especie, fondo y conteo de cada foto

filas = []
for _, foto in fotos.iterrows():
    nombre = foto["image_name"]
    imagen = cv2.imread(os.path.join(carpeta, nombre))
    if imagen is None:
        continue  # la foto no está en la carpeta

    # Cajas del experto. En annot_tab.csv, bbox_x y bbox_y son la esquina superior
    # izquierda (formato COCO). Si la foto se redujo de tamaño, se escalan las cajas.
    cajas_foto = anotaciones[anotaciones["image_name"] == nombre]
    escala = imagen.shape[1] / cajas_foto["image_width"].iloc[0] if len(cajas_foto) else 1.0
    cajas = [{"x": c.bbox_x * escala, "y": c.bbox_y * escala,
              "width": c.bbox_width * escala, "height": c.bbox_height * escala}
             for c in cajas_foto.itertuples()]

    for diam_min in (0.02, 0.01):
        fila = {"foto": nombre, "especie": foto["label_name"], "fondo": foto["background"],
                "experto": len(cajas), "diam_min_pct": diam_min * 100}
        try:
            n, etiquetas, info = contar_colonias(imagen, diam_min_frac=diam_min)
        except ValueError:  # la app no la reconoció como placa
            fila.update({"app": None, "VP": 0, "FP": 0, "FN": len(cajas), "estado": "rechazada"})
            filas.append(fila)
            continue
        vp, fp, fn = evaluar_contra_experto(centros_colonias(etiquetas, info["escala"]), cajas)
        fila.update({"app": n, "VP": vp, "FP": fp, "FN": fn,
                     "estado": "con aviso" if info["aviso_placa"] else "ok"})
        filas.append(fila)
    print(nombre, "listo")

resultados = pd.DataFrame(filas)
resultados.to_csv("resultados_makrai.csv", index=False)


def resumen(grupo):
    # Precisión, sensibilidad y F1 sumando todas las colonias del grupo. #
    vp, fp, fn = grupo["VP"].sum(), grupo["FP"].sum(), grupo["FN"].sum()
    precision = vp / (vp + fp) if vp + fp else 0
    recall = vp / (vp + fn) if vp + fn else 0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0
    return pd.Series({"fotos": len(grupo), "precision": round(precision, 2),
                      "recall": round(recall, 2), "F1": round(f1, 2),
                      "rechazadas": (grupo["estado"] == "rechazada").sum(),
                      "con_aviso": (grupo["estado"] == "con aviso").sum()})


# Solo fotos dentro del rango contable (30–300 colonias según el experto)
contables = resultados[(resultados["experto"] >= 30) & (resultados["experto"] <= 300)]

print("\n=== Todas las fotos ===")
print(resultados.groupby("diam_min_pct").apply(resumen))
print("\n=== Solo rango contable (30–300 colonias) ===")
print(contables.groupby("diam_min_pct").apply(resumen))
print("\n=== Por fondo (rango contable) ===")
print(contables.groupby(["diam_min_pct", "fondo"]).apply(resumen))
print("\n=== Por especie (rango contable, tamaño mínimo 2 %) ===")
print(contables[contables["diam_min_pct"] == 2].groupby("especie").apply(resumen))
print("\nResultados foto por foto guardados en resultados_makrai.csv")