##
# Validación de los datos que sube la persona usuaria antes de hacer cálculos.
##

import pandas as pd

COLUMNAS_REQUERIDAS = ["concentracion", "crecimiento_pct"]
MINIMO_PUNTOS = 5  # el modelo 4PL tiene 4 parámetros: se necesitan más puntos que eso


def leer_csv(archivo):
    ##
    # Lee un CSV separado por coma o por punto y coma (Excel en español usa ';'),
    # y acepta decimales con punto o con coma.
    ##
    datos = pd.read_csv(archivo, sep=None, engine="python")  # sep=None: detecta el separador
    return datos


def validar_datos(datos):
    ##
    # Revisa que los datos sirvan para el análisis dosis-respuesta.
    # Si hay un problema grave, lanza un ValueError con un mensaje claro.
    # Sitodo está bien, devuelve (datos_limpios, lista_de_avisos).
    ##
    avisos = []

    # 1. ¿Está vacío?
    if datos.empty:
        raise ValueError("El archivo está vacío.")

    # 2. ¿Tiene las columnas necesarias? (sin importar mayúsculas ni espacios)
    datos = datos.copy()
    datos.columns = [str(c).strip().lower() for c in datos.columns]
    faltantes = [c for c in COLUMNAS_REQUERIDAS if c not in datos.columns]
    if faltantes:
        raise ValueError(
            f"Faltan las columnas: {', '.join(faltantes)}. "
            f"Columnas encontradas: {', '.join(datos.columns)}. "
            "Descarga la plantilla para ver el formato correcto."
        )
    datos = datos[COLUMNAS_REQUERIDAS]

    # 3. ¿Son números? (acepta coma decimal: "0,5" -> 0.5)
    for columna in COLUMNAS_REQUERIDAS:
        texto = datos[columna].astype(str).str.strip().str.replace(",", ".", regex=False)
        numeros = pd.to_numeric(texto, errors="coerce")  # lo que no sea número queda como NaN
        malas = datos.index[numeros.isna() & datos[columna].notna()]
        if len(malas) > 0:
            filas = ", ".join(str(i + 2) for i in malas[:5])  # +2: encabezado y conteo desde 1
            raise ValueError(
                f"La columna '{columna}' tiene valores que no son números (fila(s) {filas} del archivo)."
            )
        datos[columna] = numeros

    # 4. Filas incompletas: se eliminan con aviso
    n_antes = len(datos)
    datos = datos.dropna()
    if len(datos) < n_antes:
        avisos.append(f"Se eliminaron {n_antes - len(datos)} fila(s) con celdas vacías.")

    # 5. Concentraciones positivas
    if (datos["concentracion"] <= 0).any():
        raise ValueError(
            "Hay concentraciones iguales a 0 o negativas. El control sin antibiótico "
            "no se incluye: los datos ya deben estar normalizados como % del control."
        )

    # 6. ¿Suficientes concentraciones distintas?
    n_conc = datos["concentracion"].nunique()
    if n_conc < MINIMO_PUNTOS:
        raise ValueError(
            f"Hay solo {n_conc} concentraciones distintas. Se necesitan al menos "
            f"{MINIMO_PUNTOS} para ajustar el modelo de 4 parámetros."
        )

    # 7. ¿Parecen porcentajes?
    maximo = datos["crecimiento_pct"].max()
    if maximo <= 3:
        # Error (no aviso): con DO sin normalizar la CMI calculada sería falsa
        raise ValueError(
            f"El crecimiento máximo es {maximo:.2f}, lo que parece densidad óptica (DO) "
            "sin normalizar. Convierte a % del control: DO del pozo / DO del control × 100."
        )
    if maximo > 200 or datos["crecimiento_pct"].min() < -20:
        avisos.append(
            "Hay valores de crecimiento fuera del rango esperado (−20 % a 200 %). Revisa los datos."
        )

    # 8. Réplicas: si una concentración aparece varias veces, se promedia
    if datos["concentracion"].duplicated().any():
        datos = datos.groupby("concentracion", as_index=False)["crecimiento_pct"].mean()
        avisos.append("Había concentraciones repetidas (réplicas): se usó el promedio de cada una.")

    datos = datos.sort_values("concentracion").reset_index(drop=True)
    return datos, avisos


def hay_transicion(crecimiento, nivel=50):
    # ¿La curva cruza el 50 %? Si no, no se puede estimar el IC50. #
    return crecimiento.max() > nivel and crecimiento.min() < nivel


def plantilla_csv():
    #
    # CSV de ejemplo con el formato correcto. Usa los datos reales de tetraciclina
    # (Broughton et al., 2024, Zenodo, doi:10.5281/zenodo.15311905; lectura a 20 h).
    #
    return (
        "concentracion,crecimiento_pct\n"
        "0.2,117.18\n0.4,99.98\n0.6,62.67\n0.8,6.82\n1.0,1.93\n1.2,0.66\n1.4,0.12\n"
    )