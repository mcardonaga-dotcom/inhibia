import glob
import json
import os

import cv2
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from streamlit_image_coordinates import streamlit_image_coordinates

from analisis_cmi import ajustar_4pl, calcular_cmi, modelo_4pl
from informes import informe_cmi, informe_halos, informe_ufc
from analisis_halos import analizar_placa, dibujar_halos, interpretar
from colonias_ml import contar_colonias_ml, modelo_disponible
from conteo_ufc import (contar_colonias, corregir_con_clic, dibujar_resultado, dividir_colonia,
                        tabla_colonias, ufc_por_ml)
from validacion import hay_transicion, leer_csv, plantilla_csv, validar_datos

st.set_page_config(page_title="Inhibia", page_icon="🧫", layout="wide")


# ---------- Funciones para que la app no sea lenta ----------
# 1. El análisis se guarda en caché: Streamlit vuelve a correr todo el script con cada clic,
#    pero si la foto y los ajustes no cambiaron, reutiliza el resultado en vez de recalcularlo.
@st.cache_data(show_spinner="Analizando la placa...")
def analizar_placa_guardado(imagen, diam_disco, forma, cuadricula):
    return analizar_placa(imagen, diam_disco_mm=diam_disco, forma=forma, cuadricula=cuadricula)


@st.cache_data(show_spinner="Contando colonias...")
def contar_colonias_guardado(imagen, usar_rf, sensibilidad, diam_min, separar):
    if usar_rf:
        return contar_colonias_ml(imagen, separar=separar)
    return contar_colonias(imagen, factor_umbral=1 / sensibilidad, diam_min_frac=diam_min / 100,
                           separar=separar)


# 2. La foto que se muestra se reduce (máx. 1100 px de ancho) y se envía como JPEG.
#    Una foto de celular de 4000 x 3000 px enviada como PNG sin comprimir pesa decenas de MB
#    y el navegador tarda mucho en mostrarla (o no la muestra). Los clics se siguen
#    convirtiendo a píxeles de la foto original, porque se escalan con su ancho y alto.
def foto_para_mostrar(foto, ancho_max=1100):
    if foto.shape[1] > ancho_max:
        factor = ancho_max / foto.shape[1]
        foto = cv2.resize(foto, None, fx=factor, fy=factor, interpolation=cv2.INTER_AREA)
    return foto


st.title("Inhibia")
st.caption("Plataforma de análisis de antagonismo y respuesta antimicrobiana")

modulo = st.sidebar.radio(
    "Elige un módulo",
    ["Inicio", "Dosis-respuesta (CMI)", "Conteo de UFC", "Halos de inhibición"],
)

if modulo == "Inicio":
    st.write("Bienvenid@ a **Inhibia**. Elige un módulo en la barra lateral.")

elif modulo == "Dosis-respuesta (CMI)":
    st.header("Dosis-respuesta (CMI)")

    # ---------- 1. Escoger los datos ----------
    fuente = st.radio(
        "¿Qué datos quieres analizar?",
        ["Ejemplo: ciprofloxacina (E. coli)", "Ejemplo: tetraciclina (E. coli)", "Subir mi propio CSV"],
    )

    if fuente == "Ejemplo: ciprofloxacina (E. coli)":
        datos_crudos = pd.read_csv("datos/cipro_20h.csv")
        unidad = "ng/mL"
    elif fuente == "Ejemplo: tetraciclina (E. coli)":
        datos_crudos = pd.read_csv("datos/tetra_20h.csv")
        unidad = "µg/mL"
    else:
        st.caption(
            "El CSV debe tener las columnas `concentracion` y `crecimiento_pct` "
            "(crecimiento en % del control sin antibiótico)."
        )
        st.download_button("Descargar plantilla CSV", plantilla_csv(),
                           file_name="plantilla_cmi.csv", mime="text/csv")
        archivo = st.file_uploader("Sube tu CSV", type="csv")
        unidad = st.text_input("Unidad de concentración", value="µg/mL")
        if archivo is None:
            st.stop()  # detiene la página aquí hasta que suban un archivo
        try:
            datos_crudos = leer_csv(archivo)
        except Exception:
            st.error("No se pudo leer el archivo. Verifica que sea un CSV de texto (no un Excel renombrado).")
            st.stop()

    if fuente.startswith("Ejemplo"):
        st.caption(
            "Fuente: Broughton, J., Goossens, L., El Karoui, M., & Fraisse, A. (2024). "
            "Cell growth dataset (Version v2) [Dataset]. Zenodo. "
            "https://doi.org/10.5281/zenodo.15311905 — lectura a las 20 h."
        )

    # ---------- 2. Validar los datos ----------
    try:
        datos, avisos = validar_datos(datos_crudos)
    except ValueError as error:
        st.error(f"Los datos no sirven para el análisis: {error}")
        st.stop()
    for aviso in avisos:
        st.warning(aviso)

    # ---------- 3. Opciones del análisis ----------
    umbral = st.slider("Umbral de inhibición para la CMI (% del control)", 5, 50, 10)

    x = datos["concentracion"]
    y = datos["crecimiento_pct"]

    # ---------- 4. Cálculos ----------
    cmi = calcular_cmi(x, y, umbral)

    resultado = None
    if not hay_transicion(y):
        if y.min() >= 50:
            st.info("El crecimiento nunca bajó del 50 %: no se puede estimar el IC50 ni ajustar la curva.")
        else:
            st.info("El crecimiento ya estaba por debajo del 50 % en la concentración más baja: "
                    "no se puede estimar el IC50. Prueba concentraciones más bajas.")
    else:
        try:
            resultado = ajustar_4pl(x, y)
        except (RuntimeError, ValueError):
            st.warning("El modelo 4PL no logró ajustarse a estos datos. Se muestra solo la CMI.")

    # ---------- 5. Resultados en tarjetas ----------
    if cmi is not None and cmi == x.min():
        # Si ya la concentración más baja inhibe, la CMI real puede ser aún menor
        texto_cmi = f"≤ {cmi} {unidad}"
    elif cmi is not None:
        texto_cmi = f"{cmi} {unidad}"
    else:
        texto_cmi = f"> {x.max()} {unidad}"

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("CMI", texto_cmi)
    if resultado is not None:
        p, e = resultado["parametros"], resultado["errores"]
        col2.metric("IC50", f"{p['ic50']:.3g} ± {e['ic50']:.2g} {unidad}")
        col3.metric("Pendiente de Hill", f"{p['h']:.3g} ± {e['h']:.2g}")
        col4.metric("R²", f"{resultado['r2']:.4f}")

        # Aviso si la pendiente quedó mal determinada (error > 50 % del valor)
        if not np.isfinite(e["h"]) or e["h"] > 0.5 * abs(p["h"]):
            st.warning(
                "La pendiente de Hill tiene un error muy grande: faltan concentraciones "
                "en la zona donde cae el crecimiento. La CMI sigue siendo válida porque "
                "se lee directamente de los datos."
            )
    else:
        col2.metric("IC50", "No estimable")
        col3.metric("Pendiente de Hill", "No estimable")
        col4.metric("R²", "—")

    # ---------- 6. Gráfica ----------
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=x, y=y, mode="markers", name="Datos medidos",
                             marker=dict(size=10)))
    fig.add_hline(y=umbral, line_dash="dot", annotation_text=f"Umbral {umbral} %")

    # Líneas verticales dibujadas como trazos (evita un fallo de Plotly en ejes log)
    y_min, y_max = min(y.min(), 0) - 5, max(y.max(), 100) + 5
    if resultado is not None:
        x_curva = np.logspace(np.log10(x.min() / 2), np.log10(x.max() * 2), 300)
        y_curva = modelo_4pl(x_curva, *p.values())
        fig.add_trace(go.Scatter(x=x_curva, y=y_curva, mode="lines", name="Ajuste 4PL"))
        fig.add_trace(go.Scatter(x=[p["ic50"], p["ic50"]], y=[y_min, y_max], mode="lines",
                                 name=f"IC50 = {p['ic50']:.3g}", line=dict(dash="dash", color="gray")))
    if cmi is not None:
        fig.add_trace(go.Scatter(x=[cmi, cmi], y=[y_min, y_max], mode="lines",
                                 name=f"CMI = {cmi}", line=dict(color="red")))
    fig.update_layout(
        xaxis_title=f"Concentración ({unidad})",
        yaxis_title="Crecimiento (% del control)",
        xaxis_type="log",
        height=450,
    )
    st.plotly_chart(fig, width="stretch")

    # ---------- 7. Tabla y descarga ----------
    with st.expander("Ver datos"):
        st.dataframe(datos)

    filas = {"CMI": cmi if cmi is not None else f"> {x.max()}"}
    if resultado is not None:
        filas.update({"IC50": p["ic50"], "error_IC50": e["ic50"], "Hill": p["h"],
                      "error_Hill": e["h"], "arriba": p["arriba"], "abajo": p["abajo"],
                      "R2": resultado["r2"]})
    filas.update({"umbral_pct": umbral, "unidad": unidad})
    reporte = pd.DataFrame({"parametro": list(filas.keys()), "valor": list(filas.values())})
    # Informe en PDF con los mismos resultados (informes.py)
    avisos_pdf = list(avisos)
    if resultado is not None and (not np.isfinite(e["h"]) or e["h"] > 0.5 * abs(p["h"])):
        avisos_pdf.append("La pendiente de Hill tiene un error muy grande (faltan concentraciones en la "
                          "zona de caída); la CMI sigue siendo válida porque se lee de los datos.")
    origen = archivo.name if fuente == "Subir mi propio CSV" else fuente
    pdf = informe_cmi(origen, unidad, umbral, texto_cmi, list(x), list(y),
                      p if resultado is not None else None, e if resultado is not None else None,
                      resultado["r2"] if resultado is not None else None, modelo_4pl, avisos_pdf)
    c1, c2 = st.columns(2)
    c1.download_button("Descargar reporte (CSV)", reporte.to_csv(index=False),
                       file_name="reporte_cmi.csv", mime="text/csv")
    c2.download_button("Descargar informe (PDF)", pdf, file_name="informe_cmi.pdf",
                       mime="application/pdf")

elif modulo == "Conteo de UFC":
    st.header("Conteo de UFC")

    # ---------- 1. Escoger la foto ----------
    ejemplos = sorted(glob.glob("datos/agar_demo/*.jpg"))
    opciones = ["Subir mi propia foto"] + [f"Ejemplo AGAR: {os.path.basename(e)}" for e in ejemplos]
    fuente = st.selectbox("¿Qué foto quieres analizar?", opciones)

    conteo_experto = None
    if fuente == "Subir mi propia foto":
        st.caption("Consejos: foto desde arriba, placa centrada, fondo oscuro y sin reflejos fuertes.")
        archivo = st.file_uploader("Sube la foto de la placa", type=["jpg", "jpeg", "png"])
        if archivo is None:
            st.stop()
        imagen = cv2.imdecode(np.frombuffer(archivo.read(), np.uint8), cv2.IMREAD_COLOR)
        if imagen is None:
            st.error("No se pudo leer la imagen. Prueba con un archivo JPG o PNG.")
            st.stop()
    else:
        ruta = ejemplos[opciones.index(fuente) - 1]
        imagen = cv2.imread(ruta)
        if os.path.exists(ruta[:-4] + ".json"):
            with open(ruta[:-4] + ".json") as f:
                conteo_experto = json.load(f)["colonies_number"]
        st.caption("Fuente: AGAR dataset (NeuroSYS), Majchrowska et al. (2021), arXiv:2108.01234. "
                   "Licencia CC BY-NC.")

    # ---------- 2. Ajustes ----------
    with st.expander("⚙️ Ajustes del conteo (sensibilidad, tamaño mínimo)", expanded=True):
        sensibilidad = st.slider(
            "Sensibilidad", 0.5, 1.5, 1.0, 0.05,
            help="Más alto = detecta colonias más tenues (pero también más ruido). "
                 "1.0 es el valor con el que se validó la app.")
        diam_min = st.slider("Tamaño mínimo de colonia (% del radio de la placa)", 1.0, 5.0, 1.0, 0.5)  # 1 % elegido con Makrai (369 fotos)
        separar = st.checkbox("Separar colonias pegadas", value=True)
        # Random Forest de colonias (entrenar_colonias.py). En la validación mejoró el conteo en
        # fotos tipo Makrai (celular, agar sangre/chocolate) pero empeoró en fotos tipo AGAR.
        usar_rf = st.checkbox("Usar Random Forest (machine learning)", value=False,
                              disabled=not modelo_disponible(),
                              help="Recomendado para fotos de celular sobre agar sangre o chocolate (tipo Makrai): "
                                   "error típico del conteo 17 % vs. 30 % del método clásico. No recomendado para "
                                   "fotos tipo AGAR. Con esta opción no se usan la sensibilidad ni el tamaño mínimo.")

    # ---------- 3. Conteo automático ----------
    # Si la foto no es una placa de Petri, contar_colonias avisa con un ValueError
    # y la app se detiene aquí en vez de contar cosas que no son colonias.
    try:
        n_auto, etiquetas, info = contar_colonias_guardado(imagen, usar_rf, sensibilidad, diam_min, separar)
    except ValueError as error:
        st.error(str(error))
        st.stop()
    if info["aviso_placa"]:
        st.warning("No es seguro que esta foto sea una placa de Petri (el borde de la placa se ve poco). "
                   "Revisa con cuidado el resultado antes de usarlo.")

    # Correcciones manuales: se guardan en la "memoria" de la sesión (st.session_state)
    # y se borran si cambia la foto o los ajustes, porque el conteo automático cambia.
    clave = f"{fuente}|{getattr(archivo, 'name', '') if fuente == 'Subir mi propia foto' else ''}|{sensibilidad}|{diam_min}|{separar}|{usar_rf}"
    if st.session_state.get("clave_conteo") != clave:
        st.session_state.clave_conteo = clave
        st.session_state.removidas = set()
        st.session_state.agregadas = []
        st.session_state.divisiones = []
        st.session_state.ultimo_clic = None
    removidas = st.session_state.removidas
    agregadas = st.session_state.agregadas

    # Las divisiones se vuelven a aplicar en el mismo orden cada vez que corre la página
    for (dx, dy) in st.session_state.divisiones:
        etiquetas, _ = dividir_colonia(etiquetas, dx, dy)
    n_divididas = len(st.session_state.divisiones)

    col_img, col_res = st.columns([3, 2])
    with col_img:
        st.markdown("**Corrige el conteo haciendo clic en la foto:** clic sobre una colonia roja "
                    "la quita · clic en un lugar vacío agrega una colonia (verde) · "
                    "clic sobre una marca verde o gris la deshace.")
        # Modo del clic: "Dividir" sirve para separar colonias pegadas contadas como una
        modo = st.radio(
            "Al hacer clic:",
            ["Quitar / agregar (automático)", "Dividir colonia pegada"],
            horizontal=True,
            help="En el modo 'Dividir', haz clic sobre una de las colonias de una pareja que quedó "
                 "marcada como una sola: la app la parte en dos contornos.")
        foto = dibujar_resultado(imagen, etiquetas, info, removidas=removidas, agregadas=agregadas)
        clic = streamlit_image_coordinates(foto_para_mostrar(foto), key="foto_placa", width="stretch",
                                           image_format="JPEG", jpeg_quality=85)
        if clic is not None and clic.get("unix_time") != st.session_state.ultimo_clic:
            st.session_state.ultimo_clic = clic.get("unix_time")
            # de coordenadas en pantalla -> coordenadas de la imagen de trabajo
            x0, y0 = info["recorte"]
            x = clic["x"] * foto.shape[1] / clic["width"] + x0
            y = clic["y"] * foto.shape[0] / clic["height"] + y0
            if modo.startswith("Dividir"):
                nuevas, mensaje = dividir_colonia(etiquetas, x, y)
                if nuevas is not etiquetas:  # solo se guarda si de verdad se dividió
                    st.session_state.divisiones.append((x, y))
                st.session_state.mensaje_clic = mensaje
            else:
                st.session_state.mensaje_clic = corregir_con_clic(etiquetas, x, y, removidas, agregadas)
            st.rerun()  # volver a dibujar con la corrección
        st.caption("Rojo: detectadas · Verde: agregadas a mano · Gris con X: quitadas · "
                   "Celeste: zona analizada (se excluye el borde).")
        if removidas or agregadas or st.session_state.divisiones:
            if st.button("Deshacer todas las correcciones"):
                st.session_state.removidas = set()
                st.session_state.agregadas = []
                st.session_state.divisiones = []
                st.rerun()

    n = n_auto + n_divididas - len(removidas) + len(agregadas)

    with col_res:
        st.metric("Colonias (conteo final)", n,
                  delta=None if conteo_experto is None else f"{n - conteo_experto:+d} vs. experto")
        st.caption(f"Automático: {n_auto} · divididas: {n_divididas} · quitadas a mano: {len(removidas)} · "
                   f"agregadas a mano: {len(agregadas)}")
        if st.session_state.get("mensaje_clic"):
            st.caption(f"Último clic: {st.session_state.mensaje_clic}")
        if conteo_experto is not None:
            st.caption(f"Conteo del experto (archivo .json del dataset): {conteo_experto}")

        # Rango contable: con menos de 30 o más de 300 colonias el conteo es poco confiable
        if n < 30:
            st.warning("Menos de 30 colonias: fuera del rango contable habitual (30–300). "
                       "El resultado de UFC/mL es poco preciso.")
        elif n > 300:
            st.warning("Más de 300 colonias: placa demasiado poblada. Usa una dilución mayor.")


        # ---------- 4. UFC/mL ----------
        st.subheader("Cálculo de UFC/mL")
        volumen_ul = st.number_input("Volumen sembrado (µL)", min_value=1.0, value=100.0, step=10.0)
        exponente = st.selectbox("Dilución sembrada", [0, 1, 2, 3, 4, 5, 6, 7, 8], index=4,
                                 format_func=lambda k: "sin diluir" if k == 0 else f"10⁻{k}")
        ufc = ufc_por_ml(n, volumen_ul / 1000, 10.0 ** -exponente)
        st.metric("UFC/mL", f"{ufc:.2e}")
        st.caption("UFC/mL = colonias / (volumen sembrado en mL × dilución)")

    st.info("El conteo automático es una ayuda: revisa la imagen. Si ves colonias sin marcar o "
            "marcas que no son colonias, ajusta la sensibilidad.")

    # ---------- 5. Descargas ----------
    tabla = pd.DataFrame(tabla_colonias(etiquetas, info))
    if not tabla.empty:
        tabla["origen"] = "automática"
        tabla = tabla[~tabla["colonia"].isin(removidas)]
    if agregadas:
        e = info["escala"]
        manuales = pd.DataFrame([{"colonia": f"m{k + 1}", "x_px": round(ax / e, 1), "y_px": round(ay / e, 1),
                                  "diametro_px": None, "origen": "agregada a mano"}
                                 for k, (ax, ay) in enumerate(agregadas)])
        tabla = pd.concat([tabla, manuales], ignore_index=True)
    with st.expander("Ver tabla de colonias"):
        st.dataframe(tabla)
    resumen = pd.DataFrame({
        "parametro": ["colonias_final", "colonias_automaticas", "divididas_a_mano", "quitadas_a_mano",
                      "agregadas_a_mano",
                      "volumen_uL", "dilucion", "UFC_por_mL", "sensibilidad", "diam_min_pct", "random_forest"],
        "valor": [n, n_auto, n_divididas, len(removidas), len(agregadas), volumen_ul, f"1e-{exponente}", ufc,
                  sensibilidad, diam_min, usar_rf],
    })
    origen = archivo.name if fuente == "Subir mi propia foto" else fuente
    ajustes = {"Sensibilidad": sensibilidad, "Tamaño mínimo de colonia": f"{diam_min} % del radio de la placa",
               "Separar colonias pegadas": "Sí" if separar else "No",
               "Random Forest": "Sí" if usar_rf else "No"}
    pdf = informe_ufc(origen, foto, n, n_auto, n_divididas, len(removidas), len(agregadas),
                      volumen_ul, exponente, ufc, conteo_experto, ajustes)
    c1, c2, c3 = st.columns(3)
    c1.download_button("Descargar resumen (CSV)", resumen.to_csv(index=False),
                       file_name="reporte_ufc.csv", mime="text/csv")
    c2.download_button("Descargar tabla de colonias (CSV)", tabla.to_csv(index=False),
                       file_name="colonias.csv", mime="text/csv")
    c3.download_button("Descargar informe (PDF)", pdf, file_name="informe_ufc.pdf",
                       mime="application/pdf")

elif modulo == "Halos de inhibición":
    st.header("Halos de inhibición (difusión en disco)")

    # ---------- 1. Escoger la foto ----------
    carpeta_sirscan = os.path.join("datos", "halos_sirscan")
    ejemplos = sorted(glob.glob(os.path.join(carpeta_sirscan, "originales", "*.jpg")))[:15]
    opciones = ["Subir mi propia foto"] + [f"Ejemplo SIRscan: {os.path.basename(e)}" for e in ejemplos]
    fuente = st.selectbox("¿Qué foto quieres analizar?", opciones)

    # Puntos de corte EUCAST (vienen en las tablas del dataset SIRscan, Enterobacterales)
    cortes = {}
    referencia = None
    if os.path.exists(os.path.join(carpeta_sirscan, "referencia_halos.csv")):
        referencia = pd.read_csv(os.path.join(carpeta_sirscan, "referencia_halos.csv"))
        for _, f in referencia.dropna(subset=["corte_R_mm", "corte_S_mm"]).iterrows():
            cortes.setdefault(f["abreviatura"], (f["corte_R_mm"], f["corte_S_mm"], f["antibiotico"]))

    if fuente == "Subir mi propia foto":
        st.caption("Consejos: foto desde arriba, fondo oscuro, sin reflejos fuertes y con la placa completa.")
        archivo = st.file_uploader("Sube la foto de la placa", type=["jpg", "jpeg", "png"], key="foto_halos")
        if archivo is None:
            st.stop()
        imagen = cv2.imdecode(np.frombuffer(archivo.read(), np.uint8), cv2.IMREAD_COLOR)
        if imagen is None:
            st.error("No se pudo leer la imagen. Prueba con un archivo JPG o PNG.")
            st.stop()
        placa_ejemplo = None
    else:
        ruta = ejemplos[opciones.index(fuente) - 1]
        imagen = cv2.imread(ruta)
        placa_ejemplo = os.path.basename(ruta).split(" ")[0].rstrip(".")
        st.caption("Fuente: Egli et al., Image dataset of disk diffusion assay scanned with the SIRscan "
                   "system, Dryad, doi:10.5061/dryad.5dv41nsfj (CC0).")

    # ---------- 2. Ajustes ----------
    with st.expander("⚙️ Ajustes", expanded=False):
        diam_disco = st.number_input("Diámetro del disco (mm)", 3.0, 15.0, 6.0, 0.5,
                                     help="6 mm es el disco estándar (EUCAST/CLSI). Cámbialo si usas "
                                          "discos de papel filtro u otro tamaño: la escala sale de aquí.")
        forma = st.radio("Forma de la placa", ["cuadrada", "redonda"], horizontal=True)
        cuadricula = st.checkbox("Los discos están en filas y columnas", value=(forma == "cuadrada"),
                                 help="Si se activa, la app busca discos que falten en los cruces de la cuadrícula.")

    try:
        resultado = analizar_placa_guardado(imagen, diam_disco, forma, cuadricula)
    except ValueError as error:
        st.error(str(error))
        st.stop()
    n_discos = len(resultado["discos"])
    st.success(f"Se encontraron {n_discos} discos · escala: {resultado['px_por_mm']:.1f} píxeles por mm")

    # ---------- 3. Valores iniciales de cada disco (se guardan para poder corregirlos) ----------
    # Para los ejemplos SIRscan se sabe qué antibiótico va en cada lugar de la cuadrícula
    cuadricula_sirscan = [["AM10", "FEP", "FOX", "MEM"], ["CPD", "AMC", "CRO", "TPZ"],
                          ["CAZ", ("FF", "AK"), ("F100", "TOB"), "CN"], ["ETP", "CIP", "PEF", "SXT"]]
    posiciones = [0.14, 0.385, 0.63, 0.875]
    tabla_ref = None
    if placa_ejemplo and referencia is not None:
        tabla_ref = referencia[referencia["placa"] == placa_ejemplo].set_index("abreviatura")
    alto, ancho = imagen.shape[:2]

    # Si cambia la foto o los ajustes, se empieza de nuevo; si no, se conservan las correcciones
    # La clave incluye el nombre y tamaño de la foto subida: si se sube otra foto, se empieza
    # de nuevo (antes se conservaban las medidas de la foto anterior y la tabla no cuadraba)
    foto_id = f"{archivo.name}|{archivo.size}" if fuente == "Subir mi propia foto" else ""
    clave = f"{fuente}|{foto_id}|{diam_disco}|{forma}|{cuadricula}"
    if st.session_state.get("halos_clave") != clave:
        antibioticos, referencias = [], []
        for x, y, _ in resultado["discos"]:
            antibiotico, ref = "(sin asignar)", None
            if tabla_ref is not None:
                lugar = cuadricula_sirscan[int(np.argmin(np.abs(np.array(posiciones) - y / alto)))][
                    int(np.argmin(np.abs(np.array(posiciones) - x / ancho)))]
                lugar = lugar if isinstance(lugar, tuple) else (lugar,)
                presentes = [a for a in lugar if a in tabla_ref.index]
                if presentes:
                    antibiotico, ref = presentes[0], tabla_ref.loc[presentes[0], "halo_mm"]
            antibioticos.append(antibiotico)
            referencias.append(ref)
        st.session_state.halos_clave = clave
        st.session_state.halos_diam = list(resultado["diametros_mm"])  # se modifican con clics o en la tabla
        st.session_state.halos_ab = antibioticos
        st.session_state.halos_ref = referencias
        st.session_state.halos_version = 0      # cambia con cada clic para refrescar la tabla
        st.session_state.halos_ultimo_clic = None

    nombres = [a if a != "(sin asignar)" else str(k + 1) for k, a in enumerate(st.session_state.halos_ab)]

    # ---------- 4. Corregir con el mouse ----------
    st.markdown("**Corrige con el mouse:** haz clic donde debería estar el **borde** del halo y el "
                "círculo más cercano se ajusta a ese punto. Para un disco sin halo, haz clic sobre el disco.")
    elegido = st.selectbox("Halo a ajustar con el clic",
                           ["Automático (el círculo más cercano al clic)"]
                           + [f"{k + 1}. {n}" for k, n in enumerate(nombres)])
    resultado_dibujo = dict(resultado, diametros_mm=st.session_state.halos_diam)
    foto = dibujar_halos(imagen, resultado_dibujo, nombres)
    clic = streamlit_image_coordinates(foto_para_mostrar(foto), key="foto_halos_clic", width="stretch",
                                       image_format="JPEG", jpeg_quality=85)
    if clic is not None and clic.get("unix_time") != st.session_state.halos_ultimo_clic:
        st.session_state.halos_ultimo_clic = clic.get("unix_time")
        x = clic["x"] * foto.shape[1] / clic["width"]   # de pantalla a píxeles de la foto
        y = clic["y"] * foto.shape[0] / clic["height"]
        escala = resultado["px_por_mm"]
        distancias = [np.hypot(x - cx, y - cy) for cx, cy, _ in resultado["discos"]]
        if elegido.startswith("Automático"):
            # el disco cuyo círculo actual pasa más cerca del clic (o el disco clicado)
            radios_px = [(d or 6) / 2 * escala for d in st.session_state.halos_diam]
            k = int(np.argmin([abs(dist - r) if dist > r_d * 1.1 else -1
                               for dist, r, (_, _, r_d) in zip(distancias, radios_px, resultado["discos"])]))
        else:
            k = int(elegido.split(".")[0]) - 1
        disco_r = resultado["discos"][k][2]
        nuevo = 6.0 if distancias[k] <= disco_r * 1.1 else round(2 * distancias[k] / escala, 1)
        st.session_state.halos_diam[k] = nuevo
        st.session_state.halos_version += 1
        st.rerun()
    st.caption("Verde: halo medido o corregido. Número = diámetro en mm.")

    # ---------- 5. Tabla editable: antibiótico de cada disco (y corrección escribiendo el valor) ----------
    tabla = pd.DataFrame({"disco": range(1, len(nombres) + 1), "antibiotico": st.session_state.halos_ab,
                          "halo_mm": pd.Series(st.session_state.halos_diam, dtype=float), "SIRscan_mm": st.session_state.halos_ref})
    if tabla_ref is None:
        tabla = tabla.drop(columns="SIRscan_mm")
    st.markdown("**Revisa la tabla:** escoge el antibiótico de cada disco. También puedes escribir el "
                "diámetro correcto en *Halo (mm)*.")
    tabla = st.data_editor(
        tabla, hide_index=True, width="stretch",
        key=f"tabla_halos_{clave}_{st.session_state.halos_version}",
        disabled=["disco", "SIRscan_mm"],
        column_config={
            "antibiotico": st.column_config.SelectboxColumn(
                "Antibiótico", options=["(sin asignar)"] + sorted(cortes)),
            "halo_mm": st.column_config.NumberColumn("Halo (mm)", min_value=0.0, max_value=90.0, step=0.5),
            "SIRscan_mm": st.column_config.NumberColumn("SIRscan (mm)"),
        })
    # lo editado en la tabla se guarda; si cambió algo, se redibuja la foto
    # (se comparan como Series para que dos valores vacíos cuenten como iguales)
    if (list(tabla["antibiotico"]) != st.session_state.halos_ab
            or not tabla["halo_mm"].reset_index(drop=True).equals(
                pd.Series(st.session_state.halos_diam, dtype=float))):
        st.session_state.halos_ab = list(tabla["antibiotico"])
        st.session_state.halos_diam = [None if pd.isna(d) else float(d) for d in tabla["halo_mm"]]
        st.rerun()
    if st.button("Deshacer todas las correcciones de halos"):
        st.session_state.halos_clave = None
        st.rerun()

    # Interpretación S / I / R con los puntos de corte EUCAST
    tabla["corte_R_mm"] = tabla["antibiotico"].map(lambda a: cortes.get(a, (None,) * 3)[0])
    tabla["corte_S_mm"] = tabla["antibiotico"].map(lambda a: cortes.get(a, (None,) * 3)[1])
    tabla["interpretacion"] = [interpretar(d, r, s) for d, r, s in
                               zip(tabla["halo_mm"], tabla["corte_R_mm"], tabla["corte_S_mm"])]
    tabla["corregido_a_mano"] = [d != a for d, a in zip(tabla["halo_mm"], resultado["diametros_mm"])]

    col1, col2, col3 = st.columns(3)
    col1.metric("Sensible (S)", int((tabla["interpretacion"] == "S").sum()))
    col2.metric("Sensible, exposición aumentada (I)", int((tabla["interpretacion"] == "I").sum()))
    col3.metric("Resistente (R)", int((tabla["interpretacion"] == "R").sum()))
    st.caption("S: halo ≥ corte S · R: halo < corte R · I: entre los dos. Puntos de corte EUCAST para "
               "Enterobacterales tomados del dataset SIRscan. Medición validada contra SIRscan "
               "(3511 discos): error mediano ≈ 1,3 mm; revisa siempre los halos de las esquinas y bordes.")

    # ---------- 6. Perfil de susceptibilidad ----------
    # Una barra por disco (largo = diámetro del halo) sobre franjas con las zonas R / I / S de
    # cada antibiótico. Muestra de un vistazo la categoría y qué tan cerca del punto de corte
    # quedó cada halo (los que están en el borde son los que más fácil cambian de categoría).
    st.subheader("Perfil de susceptibilidad")
    colores = {"S": "#2E8B57", "I": "#E0A030", "R": "#C0392B"}
    halos_validos = tabla["halo_mm"].dropna()
    x_max = max(40.0, (halos_validos.max() + 5) if len(halos_validos) else 40.0)
    fig_perfil = go.Figure()
    etiquetas_y = [f"{d}. {a}" if a != "(sin asignar)" else f"{d}. (sin asignar)"
                   for d, a in zip(tabla["disco"], tabla["antibiotico"])]
    for k, fila in enumerate(tabla.itertuples()):
        r_mm, s_mm = fila.corte_R_mm, fila.corte_S_mm
        if r_mm is not None and s_mm is not None and not (pd.isna(r_mm) or pd.isna(s_mm)):
            # franjas de fondo: R (de 0 al corte R), I (entre los cortes) y S (del corte S en adelante)
            for x0, x1, cat in [(0, r_mm, "R"), (r_mm, s_mm, "I"), (s_mm, x_max, "S")]:
                if x1 > x0:
                    fig_perfil.add_shape(type="rect", x0=x0, x1=x1, y0=k - 0.45, y1=k + 0.45,
                                         fillcolor=colores[cat], opacity=0.15, line_width=0, layer="below")
    for cat, nombre in [("S", "Sensible (S)"), ("I", "Exposición aumentada (I)"), ("R", "Resistente (R)"),
                        (None, "Sin puntos de corte")]:
        filas_cat = [(k, f) for k, f in enumerate(tabla.itertuples())
                     if (f.interpretacion if isinstance(f.interpretacion, str) else None) == cat
                     and not pd.isna(f.halo_mm)]
        if not filas_cat:
            continue
        fig_perfil.add_trace(go.Bar(
            x=[f.halo_mm for _, f in filas_cat], y=[k for k, _ in filas_cat], orientation="h",
            name=nombre, marker_color=colores.get(cat, "#9E9E9E"), width=0.5,
            text=[f"{f.halo_mm:.1f} mm" + (f" · {cat}" if cat else "") for _, f in filas_cat],
            textposition="outside", cliponaxis=False))
    fig_perfil.add_vline(x=diam_disco, line_dash="dot", line_color="gray",
                         annotation_text="disco", annotation_position="top")
    fig_perfil.update_layout(
        height=90 + 32 * len(tabla), barmode="overlay", margin=dict(t=30, b=40),
        xaxis=dict(title="Diámetro del halo (mm)", range=[0, x_max + 6]),
        yaxis=dict(tickvals=list(range(len(tabla))), ticktext=etiquetas_y, autorange="reversed"),
        legend=dict(orientation="h", y=-0.15 if len(tabla) > 8 else -0.3))
    st.plotly_chart(fig_perfil, width="stretch")
    st.caption("Franjas de fondo: zona R (roja), I (amarilla) y S (verde) según los puntos de corte de cada "
               "antibiótico. Los discos sin antibiótico asignado aparecen en gris y sin franjas.")

    origen = archivo.name if fuente == "Subir mi propia foto" else fuente
    ajustes = {"Diámetro del disco": f"{diam_disco:g} mm", "Forma de la placa": forma,
               "Discos en cuadrícula": "Sí" if cuadricula else "No"}
    pdf = informe_halos(origen, foto, tabla, resultado["px_por_mm"], ajustes)
    c1, c2 = st.columns(2)
    c1.download_button("Descargar resultados (CSV)", tabla.to_csv(index=False).encode("utf-8"),
                       file_name="halos_resultados.csv", mime="text/csv")
    c2.download_button("Descargar informe (PDF)", pdf, file_name="informe_halos.pdf",
                       mime="application/pdf")
