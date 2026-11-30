"""
Prepara el segundo dataset de validación:
Liu, D. Y., Phillips, L., Wilson, D. M., Fulton, K. M., Twine, S. M., Wong, A., &
Linington, R. G. (2023). Collateral sensitivity profiling in drug-resistant Escherichia
coli identifies natural products suppressing cephalosporin resistance.
Nature Communications, 14. https://doi.org/10.1038/s41467-023-37624-4
Datos: Zenodo, https://doi.org/10.5281/zenodo.7552218 (CC BY 4.0)

Del checkerboard (crecimiento ya normalizado en % del control) se toma la columna
"Borrelidin A = 0", que corresponde al antibiótico solo.
"""
import pandas as pd

CARPETA = "datos/liu_2023/"
crudo = pd.read_csv(CARPETA + "E_coli_CSP_Checkerboard_Assay_OD600.csv", header=None)

# Cada bloque empieza con el nombre de la cepa en la columna 0.
# Fila +2: concentraciones de borrelidina A; filas +3 a +17: el otro antibiótico.
for i in range(len(crudo)):
    cepa = crudo.iloc[i, 0]
    if not (isinstance(cepa, str) and cepa.startswith("MG1655")):
        continue  # solo la cepa silvestre

    fila_borrelidina = crudo.iloc[i + 2, 2:].astype(float).values
    col_sin_borrelidina = 2 + list(fila_borrelidina).index(0.0)
    antibiotico = crudo.iloc[i + 3, 0].split(" ")[0]          # "Ceftazidime" / "Ampicillin"

    bloque = crudo.iloc[i + 3 : i + 18]
    tabla = pd.DataFrame({
        "concentracion": bloque.iloc[:, 1].astype(float).values,          # µM
        "crecimiento_pct": bloque.iloc[:, col_sin_borrelidina].astype(float).values,
    })
    tabla = tabla[tabla["concentracion"] > 0].sort_values("concentracion")  # sin el pozo 0

    nombre = f"liu_{antibiotico.lower()}_MG1655.csv"
    tabla.to_csv("datos/" + nombre, index=False)
    print(f"\n{antibiotico} solo (µM) -> datos/{nombre}")
    print(tabla.round(2).to_string(index=False))
