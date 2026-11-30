##
# Prepara los datos de referencia del módulo de halos a partir del dataset SIRscan
# (Egli et al., Dryad, doi 10.5061/dryad.5dv41nsfj, licencia CC0).
#
# Lee:
#   datos/halos_sirscan/tablas/Table_X.X.X..docx   una tabla por placa (16 antibióticos)
#   datos/halos_sirscan/Overview_GPT_JCM.xlsx       especie y mecanismo de resistencia
#   datos/halos_sirscan/originales/X.X.X. original.jpg
# Escribe:
#   datos/halos_sirscan/referencia_halos.csv        una fila por disco (placa + antibiótico)
#
# Uso:  python preparar_halos.py
# Necesita:  pip install python-docx
##

import glob
import os
import re

import docx
import pandas as pd

CARPETA = os.path.join("datos", "halos_sirscan")


def numero_placa(texto):
    # Saca el número de placa ("1.1.1") de un nombre como "Table_1.1.1..docx" o "1.1.1. original.jpg" #
    encontrado = re.search(r"(\d+\.\d+\.\d+)", texto)
    return encontrado.group(1) if encontrado else None


def a_numero(texto):
    # "<21" -> 21.0 ; "N.read" o vacío -> None #
    encontrado = re.search(r"\d+(\.\d+)?", str(texto).replace(",", "."))
    return float(encontrado.group()) if encontrado else None


# 1. Tablas .docx: diámetro medido por SIRscan, interpretación y puntos de corte EUCAST
filas = []
problemas = []
for ruta in sorted(glob.glob(os.path.join(CARPETA, "tablas", "*.docx"))):
    placa = numero_placa(os.path.basename(ruta))
    documento = docx.Document(ruta)
    if not documento.tables:
        problemas.append(f"{os.path.basename(ruta)}: no tiene tabla")
        continue
    tabla = documento.tables[0]
    for fila in tabla.rows[1:]:  # la fila 0 son los encabezados
        celdas = [c.text.strip() for c in fila.cells]
        if len(celdas) < 6 or not celdas[0]:
            continue
        filas.append({
            "placa": placa,
            "abreviatura": celdas[0],
            "antibiotico": celdas[1],
            "halo_mm": a_numero(celdas[2]),
            "interpretacion": celdas[3],      # S, I, R (o vacío si SIRscan no lo leyó)
            "corte_R_mm": a_numero(celdas[4]),  # resistente si el halo es MENOR que este valor
            "corte_S_mm": a_numero(celdas[5]),  # sensible si el halo es MAYOR O IGUAL a este valor
        })
referencia = pd.DataFrame(filas)

# 2. Excel: especie y mecanismo de resistencia de cada placa
resumen = pd.read_excel(os.path.join(CARPETA, "Overview_GPT_JCM.xlsx"))
resumen.columns = [c.strip() for c in resumen.columns]
resumen["placa"] = resumen["Image"].astype(str).map(numero_placa)


def mecanismo(fila):
    # Junta las columnas sí/no del Excel en un solo texto: "Ninguno", "ESBL", "ESBL+AmpC"... #
    nombres = {"ESBL (Y/N)": "ESBL", "AMPC (Y/N)": "AmpC", "CARBAPENEMASE (Y/N)": "Carbapenemasa"}
    presentes = [n for col, n in nombres.items() if str(fila.get(col, "")).strip().lower() == "yes"]
    return "+".join(presentes) if presentes else "Ninguno"


resumen["mecanismo"] = resumen.apply(mecanismo, axis=1)

# En el Excel la misma especie aparece escrita de varias formas ("E. coli", "Escherichia coli ")
abreviadas = {"E. coli": "Escherichia coli", "K. pneumoniae": "Klebsiella pneumoniae",
              "E. cloacae": "Enterobacter cloacae", "Enterobacter cloacae-Komplex": "Enterobacter cloacae"}
resumen["SPECIES"] = resumen["SPECIES"].astype(str).str.strip().replace(abreviadas)
resumen = resumen.rename(columns={"SPECIES": "especie"})[["placa", "especie", "mecanismo"]]
referencia = referencia.merge(resumen, on="placa", how="left")

# 3. ¿Existe la foto original de cada placa?
fotos = {numero_placa(os.path.basename(r)): os.path.basename(r)
         for r in glob.glob(os.path.join(CARPETA, "originales", "*.jpg"))}
referencia["foto"] = referencia["placa"].map(fotos)

referencia.to_csv(os.path.join(CARPETA, "referencia_halos.csv"), index=False)

# 4. Resumen para revisar que todo quedó bien
print(f"Placas con tabla: {referencia['placa'].nunique()} | discos: {len(referencia)}")
print(f"Placas sin foto original: {referencia.loc[referencia['foto'].isna(), 'placa'].nunique()}")
print(f"Placas sin especie (no están en el Excel): {referencia.loc[referencia['especie'].isna(), 'placa'].nunique()}")
print(f"Discos sin diámetro numérico: {referencia['halo_mm'].isna().sum()}")
print("\nInterpretaciones:", referencia["interpretacion"].value_counts().to_dict())
print("\nEspecies (placas):", resumen["especie"].value_counts().to_dict())
print("\nMecanismos (placas):", resumen["mecanismo"].value_counts().to_dict())
print("\nAntibióticos (discos):", referencia["abreviatura"].value_counts().to_dict())
for p in problemas:
    print("AVISO:", p)
print(f"\nGuardado en {os.path.join(CARPETA, 'referencia_halos.csv')}")