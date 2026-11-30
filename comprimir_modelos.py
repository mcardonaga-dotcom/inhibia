##
# Comprime los modelos .joblib para poder subirlos a GitHub desde la página web
# (límite de 25 MB por archivo). El modelo es exactamente el mismo: solo cambia cómo
# se guarda en el disco. joblib.load lee igual un archivo comprimido o sin comprimir,
# así que no hay que cambiar nada en el resto del código.
#
# Uso (en la carpeta del proyecto):  python comprimir_modelos.py
# Antes de comprimir se guarda una copia de cada original en la carpeta respaldo_modelos/
##

import os
import shutil

import joblib

MODELOS = ["modelo_placa.joblib", "modelo_colonias.joblib"]
LIMITE_MB = 25

os.makedirs("respaldo_modelos", exist_ok=True)
for nombre in MODELOS:
    if not os.path.exists(nombre):
        print(f"No encontré {nombre} en esta carpeta.")
        continue
    antes = os.path.getsize(nombre) / 1e6
    shutil.copy2(nombre, os.path.join("respaldo_modelos", nombre))  # copia de seguridad

    modelo = joblib.load(nombre)
    # compress=("xz", 9): la compresión más fuerte; tarda un poco más al guardar,
    # pero cargar el modelo en la app sigue siendo rápido
    joblib.dump(modelo, nombre, compress=("xz", 9))

    despues = os.path.getsize(nombre) / 1e6
    estado = "listo para subir" if despues <= LIMITE_MB else "SIGUE PASANDO DE 25 MB"
    print(f"{nombre}: {antes:.1f} MB -> {despues:.1f} MB ({estado})")

print("\nCopias de los originales en la carpeta respaldo_modelos/ (no la subas a GitHub).")