##
# Informes en PDF de cada módulo de Inhibia.
# Cada función recibe los resultados que ya calculó la app y devuelve el PDF como bytes,
# listo para st.download_button. No vuelve a hacer ningún análisis.
#
# Librerías: fpdf2 (arma el PDF) y matplotlib (dibuja la curva de CMI; la gráfica de Plotly de
# la app no se puede exportar a imagen en Streamlit Cloud sin instalar un navegador).
# La letra es DejaVu Sans, que viene incluida con matplotlib y tiene símbolos como µ, ±, ≤ y ⁻.
##

import io
import os
from datetime import datetime

import cv2
import matplotlib
import numpy as np
from fpdf import FPDF

matplotlib.use("Agg")  # dibujar sin pantalla (necesario en un servidor)
import matplotlib.pyplot as plt  # noqa: E402

CARPETA_LETRAS = os.path.join(os.path.dirname(matplotlib.__file__), "mpl-data", "fonts", "ttf")
AZUL = (34, 48, 79)      # color de los títulos
GRIS = (90, 90, 90)      # color de las notas


class _Informe(FPDF):
    ##
    # Hoja base: encabezado con el nombre de la app y pie de página con la advertencia y el número.
    ##
    def __init__(self, titulo):
        super().__init__(format="A4")
        self.titulo = titulo
        self.add_font("DejaVu", "", os.path.join(CARPETA_LETRAS, "DejaVuSans.ttf"))
        self.add_font("DejaVu", "B", os.path.join(CARPETA_LETRAS, "DejaVuSans-Bold.ttf"))
        self.set_auto_page_break(True, margin=20)
        self.add_page()

    def header(self):
        self.set_font("DejaVu", "B", 16)
        self.set_text_color(*AZUL)
        self.cell(0, 8, "Inhibia", new_x="LMARGIN", new_y="NEXT")
        self.set_font("DejaVu", "", 9)
        self.set_text_color(*GRIS)
        self.cell(0, 5, "Plataforma de análisis de antagonismo y respuesta antimicrobiana",
                  new_x="LMARGIN", new_y="NEXT")
        self.cell(0, 5, f"{self.titulo} · generado el {datetime.now():%Y-%m-%d %H:%M}",
                  new_x="LMARGIN", new_y="NEXT")
        self.set_draw_color(*AZUL)
        self.line(self.l_margin, self.get_y() + 2, self.w - self.r_margin, self.get_y() + 2)
        self.ln(6)
        self.set_text_color(0, 0, 0)

    def footer(self):
        self.set_y(-15)
        self.set_font("DejaVu", "", 8)
        self.set_text_color(*GRIS)
        self.cell(0, 5, "Resultado orientativo generado automáticamente; no reemplaza la lectura "
                        "por personal de laboratorio.", align="C", new_x="LMARGIN", new_y="NEXT")
        self.cell(0, 5, f"Página {self.page_no()}", align="C")

    # --- piezas que se repiten en los tres informes ---
    def seccion(self, texto):
        if self.get_y() > self.h - 50:   # que el título no quede solo al final de la hoja
            self.add_page()
        self.ln(2)
        self.set_font("DejaVu", "B", 12)
        self.set_text_color(*AZUL)
        self.cell(0, 7, texto, new_x="LMARGIN", new_y="NEXT")
        self.set_text_color(0, 0, 0)
        self.set_font("DejaVu", "", 10)

    def nota(self, texto):
        self.set_font("DejaVu", "", 9)
        self.set_text_color(*GRIS)
        self.multi_cell(0, 5, texto, new_x="LMARGIN", new_y="NEXT")
        self.set_text_color(0, 0, 0)
        self.set_font("DejaVu", "", 10)

    def tabla(self, filas, encabezado=None, anchos=None):
        # filas: lista de listas de textos
        self.set_font("DejaVu", "", 9)
        with self.table(col_widths=anchos, text_align="LEFT", line_height=6,
                        first_row_as_headings=encabezado is not None) as t:
            for fila in ([encabezado] if encabezado else []) + filas:
                r = t.row()
                for valor in fila:
                    r.cell("" if valor is None else str(valor))
        self.set_font("DejaVu", "", 10)
        self.ln(2)

    def imagen(self, imagen_rgb, ancho_mm=170, alto_max_mm=150):
        # Se reduce y se guarda como JPEG para que el PDF no pese demasiado
        alto, ancho = imagen_rgb.shape[:2]
        if ancho > 1400:
            f = 1400 / ancho
            imagen_rgb = cv2.resize(imagen_rgb, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
            alto, ancho = imagen_rgb.shape[:2]
        ok, buf = cv2.imencode(".jpg", cv2.cvtColor(imagen_rgb, cv2.COLOR_RGB2BGR),
                               [cv2.IMWRITE_JPEG_QUALITY, 85])
        w = min(ancho_mm, alto_max_mm * ancho / alto)   # que no se salga de la hoja a lo alto
        self.image(io.BytesIO(buf.tobytes()), x=(self.w - w) / 2, w=w)
        self.ln(2)


def _numero(v, cifras=3):
    return "—" if v is None or (isinstance(v, float) and not np.isfinite(v)) else f"{v:.{cifras}g}"


# ------------------------------------------------------------------ CMI
def informe_cmi(origen, unidad, umbral, texto_cmi, x, y, parametros=None, errores=None,
                r2=None, curva=None, avisos=()):
    ##
    # origen: de dónde salieron los datos (ejemplo o nombre del archivo)
    # parametros / errores: diccionarios del ajuste 4PL (None si no se pudo ajustar)
    # curva: función modelo_4pl, para dibujar la curva ajustada
    ##
    pdf = _Informe("Informe de dosis-respuesta (CMI)")

    pdf.seccion("Datos analizados")
    pdf.tabla([["Origen de los datos", origen],
               ["Concentraciones probadas", f"{len(x)} ({min(x):g} a {max(x):g} {unidad})"],
               ["Umbral de inhibición para la CMI", f"{umbral} % del control"]], anchos=(60, 110))

    pdf.seccion("Resultados")
    filas = [["CMI", texto_cmi]]
    if parametros is not None:
        filas += [["IC50", f"{_numero(parametros['ic50'])} ± {_numero(errores['ic50'], 2)} {unidad}"],
                  ["Pendiente de Hill", f"{_numero(parametros['h'])} ± {_numero(errores['h'], 2)}"],
                  ["Meseta superior / inferior",
                   f"{_numero(parametros['arriba'])} % / {_numero(parametros['abajo'])} %"],
                  ["R²", f"{r2:.4f}"]]
    else:
        filas += [["IC50 / Hill / R²", "No estimables (no hay transición de crecimiento en los datos)"]]
    pdf.tabla(filas, anchos=(60, 110))
    for aviso in avisos:
        pdf.nota(f"Aviso: {aviso}")

    # Gráfica de la curva con matplotlib
    fig, ax = plt.subplots(figsize=(8, 4.2), dpi=150)
    ax.scatter(x, y, color="#1f5fbf", zorder=3, label="Datos medidos")
    if parametros is not None and curva is not None:
        xc = np.logspace(np.log10(min(x) / 2), np.log10(max(x) * 2), 300)
        ax.plot(xc, curva(xc, *parametros.values()), color="#7fb3ec", label="Ajuste 4PL")
        ax.axvline(parametros["ic50"], color="gray", ls="--", label=f"IC50 = {parametros['ic50']:.3g}")
    if not texto_cmi.startswith(">"):
        valor_cmi = float(texto_cmi.replace("≤", "").split()[0])
        ax.axvline(valor_cmi, color="red", label=f"CMI = {texto_cmi.split(' ' + unidad)[0]}")
    ax.axhline(umbral, color="black", ls=":", lw=1, label=f"Umbral {umbral} %")
    ax.set_xscale("log")
    ax.set_xlabel(f"Concentración ({unidad})")
    ax.set_ylabel("Crecimiento (% del control)")
    ax.legend(fontsize=8, loc="upper right")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png")
    plt.close(fig)
    pdf.seccion("Curva dosis-respuesta")
    pdf.image(io.BytesIO(buf.getvalue()), x=pdf.l_margin, w=pdf.w - 2 * pdf.l_margin)

    pdf.seccion("Datos")
    pdf.tabla([[f"{c:g}", f"{g:.1f}"] for c, g in zip(x, y)],
              encabezado=[f"Concentración ({unidad})", "Crecimiento (% del control)"], anchos=(60, 60))

    pdf.seccion("Método")
    pdf.nota("Modelo logístico de 4 parámetros: crecimiento = abajo + (arriba − abajo) / (1 + (x/IC50)^h), "
             "ajustado por mínimos cuadrados no lineales (scipy.optimize.curve_fit). Los errores son la raíz "
             "de la diagonal de la matriz de covarianza. La CMI es la menor concentración probada con "
             "crecimiento por debajo del umbral, leída de los datos.")
    return bytes(pdf.output())


# ------------------------------------------------------------------ UFC
def informe_ufc(origen, foto_rgb, n_final, n_auto, divididas, quitadas, agregadas,
                volumen_ul, exponente, ufc, conteo_experto=None, ajustes=None):
    pdf = _Informe("Informe de conteo de UFC")

    pdf.seccion("Imagen analizada")
    pdf.tabla([["Origen", origen]], anchos=(60, 110))
    pdf.imagen(foto_rgb, alto_max_mm=140)
    pdf.nota("Rojo: colonias detectadas · Verde: agregadas a mano · Gris con X: quitadas a mano · "
             "Celeste: zona analizada.")

    pdf.seccion("Conteo")
    filas = [["Colonias (conteo final)", n_final],
             ["Detectadas automáticamente", n_auto],
             ["Correcciones manuales",
              f"{divididas} divididas · {quitadas} quitadas · {agregadas} agregadas"]]
    if conteo_experto is not None:
        filas.append(["Conteo del experto (dataset)", conteo_experto])
    pdf.tabla(filas, anchos=(60, 110))
    if n_final < 30:
        pdf.nota("Aviso: menos de 30 colonias, fuera del rango contable habitual (30–300). "
                 "El resultado de UFC/mL es poco preciso.")
    elif n_final > 300:
        pdf.nota("Aviso: más de 300 colonias; placa demasiado poblada. Se recomienda una dilución mayor.")

    pdf.seccion("Cálculo de UFC/mL")
    dilucion = "sin diluir" if exponente == 0 else f"10⁻{exponente}"
    pdf.tabla([["Volumen sembrado", f"{volumen_ul:g} µL"],
               ["Dilución sembrada", dilucion],
               ["UFC/mL", f"{ufc:.2e}"]], anchos=(60, 110))
    pdf.nota("UFC/mL = colonias / (volumen sembrado en mL × dilución).")

    if ajustes:
        pdf.seccion("Ajustes del conteo")
        pdf.tabla([[k, v] for k, v in ajustes.items()], anchos=(60, 110))
    return bytes(pdf.output())


def _figura_perfil(tabla):
    ##
    # Misma gráfica del perfil de susceptibilidad de la app, dibujada con matplotlib para el PDF.
    # Devuelve la imagen PNG como bytes.
    ##
    colores = {"S": "#2E8B57", "I": "#E0A030", "R": "#C0392B"}
    validos = tabla["halo_mm"].dropna()
    x_max = max(40.0, (validos.max() + 5) if len(validos) else 40.0)
    n = len(tabla)
    fig, ax = plt.subplots(figsize=(8, 0.9 + 0.32 * n), dpi=150)
    for k, f in enumerate(tabla.itertuples()):
        r_mm, s_mm = f.corte_R_mm, f.corte_S_mm
        if r_mm is not None and s_mm is not None and not (np.isnan(r_mm) or np.isnan(s_mm)):
            for x0, x1, cat in [(0, r_mm, "R"), (r_mm, s_mm, "I"), (s_mm, x_max, "S")]:
                if x1 > x0:
                    ax.add_patch(plt.Rectangle((x0, k - 0.45), x1 - x0, 0.9, color=colores[cat],
                                               alpha=0.15, lw=0))
        if f.halo_mm is not None and not np.isnan(f.halo_mm):
            cat = f.interpretacion if isinstance(f.interpretacion, str) else None
            ax.barh(k, f.halo_mm, height=0.5, color=colores.get(cat, "#9E9E9E"))
            ax.text(f.halo_mm + 0.5, k, f"{f.halo_mm:.1f} mm" + (f" · {cat}" if cat else ""),
                    va="center", fontsize=7)
    ax.set_yticks(range(n))
    ax.set_yticklabels([f"{d}. {a}" for d, a in zip(tabla["disco"], tabla["antibiotico"])], fontsize=7)
    ax.set_ylim(n - 0.5, -0.5)
    ax.set_xlim(0, x_max + 6)
    ax.set_xlabel("Diámetro del halo (mm)", fontsize=8)
    ax.tick_params(axis="x", labelsize=7)
    for lado in ("top", "right"):
        ax.spines[lado].set_visible(False)
    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png")
    plt.close(fig)
    return buf.getvalue()


# ------------------------------------------------------------------ Halos
def informe_halos(origen, foto_rgb, tabla, px_por_mm, ajustes=None):
    ##
    # tabla: DataFrame con disco, antibiotico, halo_mm, corte_R_mm, corte_S_mm,
    #        interpretacion y corregido_a_mano (la misma que muestra la app)
    ##
    pdf = _Informe("Informe de antibiograma por difusión en disco")

    pdf.seccion("Imagen analizada")
    pdf.tabla([["Origen", origen],
               ["Discos encontrados", len(tabla)],
               ["Escala (calibrada con el disco)", f"{px_por_mm:.1f} píxeles por mm"]], anchos=(60, 110))
    pdf.imagen(foto_rgb, alto_max_mm=130)

    pdf.seccion("Resultados")
    filas = []
    for _, f in tabla.iterrows():
        cortes = ("—" if f["corte_R_mm"] is None or (isinstance(f["corte_R_mm"], float)
                                                    and np.isnan(f["corte_R_mm"]))
                  else f"R < {f['corte_R_mm']:g} · S ≥ {f['corte_S_mm']:g}")
        halo = "—" if f["halo_mm"] is None or np.isnan(f["halo_mm"]) else f"{f['halo_mm']:.1f}"
        filas.append([f["disco"], f["antibiotico"], halo, cortes,
                      f["interpretacion"] if isinstance(f["interpretacion"], str) else "—",
                      "Sí" if f["corregido_a_mano"] else "No"])
    pdf.tabla(filas, encabezado=["Disco", "Antibiótico", "Halo (mm)", "Puntos de corte (mm)",
                                 "S/I/R", "Corregido a mano"],
              anchos=(14, 30, 22, 50, 16, 30))
    conteo = tabla["interpretacion"].value_counts()
    pdf.nota(f"Sensibles (S): {conteo.get('S', 0)} · Sensibles con exposición aumentada (I): "
             f"{conteo.get('I', 0)} · Resistentes (R): {conteo.get('R', 0)}. "
             "S: halo ≥ corte S; R: halo < corte R; I: entre los dos. Puntos de corte EUCAST tomados "
             "del dataset SIRscan (principalmente Enterobacterales); verificar para otros organismos.")

    pdf.seccion("Perfil de susceptibilidad")
    alto_mm = min(200, 25 + 7 * len(tabla))
    if pdf.get_y() + alto_mm > pdf.h - 25:
        pdf.add_page()
    pdf.image(io.BytesIO(_figura_perfil(tabla)), x=pdf.l_margin, w=pdf.w - 2 * pdf.l_margin)
    pdf.nota("Franjas de fondo: zona R (roja), I (amarilla) y S (verde) según los puntos de corte de cada "
             "antibiótico; discos sin puntos de corte en gris.")

    if ajustes:
        pdf.seccion("Ajustes")
        pdf.tabla([[k, v] for k, v in ajustes.items()], anchos=(60, 110))

    pdf.seccion("Método")
    pdf.nota("Los discos se detectan como círculos claros del tamaño esperado y se usan como referencia de "
             "escala. Desde cada disco se trazan 180 rayos; en cada uno se ubica el inicio del césped "
             "bacteriano con un umbral local, y el diámetro se calcula con el percentil 75 de esas "
             "distancias. Validación frente a SIRscan (3511 discos): error absoluto mediano ≈ 1,3 mm.")
    return bytes(pdf.output())
