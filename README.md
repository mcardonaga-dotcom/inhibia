# Inhibia

**Plataforma de análisis de antagonismo y respuesta antimicrobiana**

Aplicación web (Streamlit) que automatiza tres análisis de rutina en microbiología: la concentración mínima inhibitoria a partir de curvas dosis-respuesta, el conteo de unidades formadoras de colonias en fotografías de placas y la lectura de antibiogramas por difusión en disco. Cada módulo se validó con datos públicos y frente a mediciones de referencia, permite la corrección manual de los resultados y genera un informe en PDF.

**Usar la app:** https://inhibia.streamlit.app/

Proyecto final del curso *Fundamentos de programación para ciencias biológicas*, Universidad Nacional de Colombia, sede Medellín (2026).

---

## Módulos

### 1. Dosis-respuesta y concentración mínima inhibitoria (CMI)

**Entrada:** archivo CSV con la concentración del antibiótico y el crecimiento expresado como porcentaje del control sin antibiótico (DO₆₀₀ del pozo / DO₆₀₀ promedio de los controles × 100).

**Modelo:** la curva se ajusta con un modelo logístico de cuatro parámetros (4PL):

$$y = \text{abajo} + \frac{\text{arriba} - \text{abajo}}{1 + (x/\text{IC}_{50})^{h}}$$

donde *abajo* y *arriba* son las mesetas de crecimiento, IC₅₀ es la concentración que reduce el crecimiento al 50 % y *h* es la pendiente de Hill. Los parámetros se estiman por mínimos cuadrados no lineales (`scipy.optimize.curve_fit`) con límites físicos; la incertidumbre de cada parámetro se obtiene de la matriz de covarianza del ajuste y la bondad del ajuste se reporta con R².

**CMI:** se lee directamente de los datos como la menor concentración cuyo crecimiento queda por debajo de un umbral (10 % del control por defecto, ajustable), no de la curva ajustada. Las lecturas corresponden a 20 h de incubación, dentro de las 18 ± 2 h que establece la norma ISO 20776-1 para microdilución en caldo.

**Validación de entrada:** el archivo se revisa antes del ajuste (columnas, valores no numéricos, concentraciones no positivas, número mínimo de concentraciones, datos de DO sin normalizar) y se rechaza con un mensaje explicativo cuando no es válido.

**Validación del modelo:**
- Los parámetros coinciden con los del paquete `drc` de R (modelo LL.4), la herramienta de referencia para curvas dosis-respuesta. Por ejemplo, IC₅₀ de tetraciclina: 0,615 ± 0,019 µg/mL en ambos; IC₅₀ de ciprofloxacina: 9,96 ng/mL (app) frente a 9,93 ng/mL (R); el R² es idéntico.
- La CMI de tetraciclina para *E. coli* (0,8 µg/mL) cae dentro del rango de control de calidad de EUCAST.
- Se comprobó con un segundo conjunto de datos independiente (Liu et al., 2023), en otras unidades (µM).

---

### 2. Conteo de unidades formadoras de colonias (UFC)

**Entrada:** fotografía de una placa de Petri.

**Procesamiento de imagen (visión por computador clásica):**
1. Detección del borde de la placa con la transformada de Hough; solo se analiza su interior.
2. Conversión al espacio de color CIELAB y sustracción del fondo (filtro de mediana de gran tamaño), para corregir la iluminación no uniforme.
3. Segmentación por umbral de Otsu y limpieza con operaciones morfológicas.
4. Filtrado de objetos por tamaño, circularidad (4πA/P²) y solidez (área / área de la envolvente convexa), y descarte de reflejos.
5. Separación de colonias en contacto mediante *watershed* sobre la transformada de distancia.

**Modelos de aprendizaje automático (Random Forest):**
- **Verificación de placa:** clasifica si la imagen corresponde a una placa de Petri a partir de 16 descriptores de la imagen, para no reportar conteos en fotografías que no lo son. Exactitud: 99,3 % con validación cruzada agrupada.
- **Colonias por objeto:** estima cuántas colonias contiene cada objeto segmentado (0 a 4 o más) y divide los agregados con K-Means. En placas del mismo origen que el entrenamiento (Makrai et al.), el error relativo mediano del conteo bajó de 30 % (método clásico) a 17 %. En placas de otro laboratorio (AGAR) no generaliza, por lo que su uso es opcional.

**Resultado:** UFC/mL = colonias / (volumen sembrado en mL × dilución). La app advierte cuando el conteo está fuera del rango contable habitual (30–300 colonias) y permite corregir el conteo manualmente (quitar, agregar o dividir colonias) sobre la imagen.

**Evaluación:** precisión, exhaustividad y F1 emparejando las colonias detectadas con las anotaciones de expertos de los conjuntos de datos.

---

### 3. Halos de inhibición (antibiograma por difusión en disco)

**Entrada:** fotografía de la placa con los discos de antibiótico (placas cuadradas o redondas).

**Medición:**
1. **Detección de discos:** círculos claros de tamaño compatible con un disco, verificados por su contraste con el entorno y su forma; en placas con discos en cuadrícula se completan las posiciones faltantes.
2. **Calibración espacial:** el disco (6 mm) se usa como referencia de escala, por lo que cada fotografía se calibra sin importar la resolución ni la distancia de la cámara.
3. **Medición radial:** desde cada disco se trazan 180 rayos y en cada uno se localiza el inicio del césped bacteriano con un umbral local por disco (punto medio entre el nivel del agar y el del césped). Se exige que el crecimiento se mantenga al menos 1,5 mm para no confundir colonias aisladas con el borde.
4. **Diámetro:** se calcula a partir del percentil 75 de las distancias de borde de los 180 rayos. En fotografías de placas redondas se aplica una corrección de −1,5 mm, estimada en un subconjunto de imágenes y comprobada en otro independiente, debido al borde difuso del halo.

**Interpretación:** cada diámetro se clasifica como sensible (S), sensible con exposición aumentada (I) o resistente (R) según los puntos de corte de EUCAST. El usuario puede corregir cualquier halo con un clic sobre la imagen o editando la tabla de resultados.

**Perfil de susceptibilidad:** los resultados se presentan en una gráfica de barras (diámetro de cada halo) sobre las zonas R, I y S de cada antibiótico, que muestra la categoría y la distancia de cada halo a su punto de corte.

**Validación:**

| Conjunto de datos | Discos | Error absoluto mediano | Dentro de ±3 mm | Concordancia S/I/R |
|---|---|---|---|---|
| SIRscan (placas cuadradas, escáner) | 3.511 | 1,31 mm | 73 % | 78,4 % |
| AST Annotator (placas redondas, celular; validación externa) | ~550 | 1,06 mm | 83 % | 90,9 % |

Como referencia, el sistema comercial ADAGIO reporta 81,4 % de concordancia categórica en modo automático (PMC4938495). Se evaluaron modelos de aprendizaje automático (Random Forest, *gradient boosting*) para corregir el diámetro, pero no superaron a la medición por reglas, por lo que no se incluyeron.

---

## Informes

Cada módulo permite descargar los resultados en CSV y un informe en PDF con los datos de entrada, los parámetros usados, los resultados (incluidas las correcciones manuales), las figuras y una descripción breve del método.

## Limitaciones

- **Puntos de corte:** la app no solicita el organismo; usa los puntos de corte del conjunto SIRscan (principalmente Enterobacterales). Para otros grupos la interpretación S/I/R debe verificarse con la tabla EUCAST vigente.
- **Conteo de UFC:** el desempeño depende del tipo de placa y de fotografía; en condiciones distintas a las de entrenamiento se recomienda revisar y corregir el conteo.
- **Halos:** los halos muy pequeños y los que se superponen con halos vecinos son los casos con mayor error.
- Los resultados son orientativos y no reemplazan la lectura por personal de laboratorio.

---

## Uso local

Requiere Python 3.10 o superior.

```bash
git clone https://github.com/mcardonaga-dotcom/inhibia.git
cd inhibia
pip install -r requirements.txt
streamlit run app.py
```

## Estructura del repositorio

| Archivo | Función |
|---|---|
| `app.py` | Interfaz de la aplicación |
| `analisis_cmi.py`, `validacion.py` | Ajuste 4PL, cálculo de la CMI y validación del archivo de entrada |
| `conteo_ufc.py`, `placa_ml.py`, `colonias_ml.py` | Segmentación de colonias y modelos Random Forest |
| `analisis_halos.py` | Detección de discos y medición de halos |
| `informes.py` | Generación de los informes en PDF |
| `modelo_placa.joblib`, `modelo_colonias.joblib` | Modelos entrenados (comprimidos con `comprimir_modelos.py`) |
| `preparar_*.py`, `entrenar_*.py`, `evaluar_*.py` | Preparación de datos, entrenamiento y evaluación (requieren descargar los conjuntos de datos completos) |
| `datos/` | Datos de ejemplo que usa la app |

## Datos y créditos

| Conjunto de datos | Uso | Fuente | Licencia |
|---|---|---|---|
| Broughton et al. (2024) | Curvas dosis-respuesta (ejemplos de CMI) | Zenodo, doi:10.5281/zenodo.15311905 | Ver registro |
| Liu et al. (2023), *Nat. Commun.* 14 | Validación de CMI | Zenodo, doi:10.5281/zenodo.7552218 | CC BY 4.0 |
| Makrai et al. (2023), *Sci. Data* 10:497 | Entrenamiento y evaluación del conteo | Figshare, doi:10.6084/m9.figshare.22022540 | CC BY 4.0 |
| AGAR, Majchrowska et al. (2021) | Ejemplos y evaluación del conteo | NeuroSYS, arXiv:2108.01234 | Ver registro |
| Caltech 101, Fei-Fei et al. (2004) | Imágenes negativas para la verificación de placa | CaltechDATA | Ver registro |
| SIRscan, Egli et al. | Ejemplos y validación de halos | Dryad, doi:10.5061/dryad.5dv41nsfj | CC0 |
| AST Annotator image database | Validación externa de halos | Zenodo, doi:10.5281/zenodo.24350800 | CC BY-NC 4.0 |

Referencias metodológicas: ISO 20776-1 (microdilución en caldo); tablas de puntos de corte de EUCAST; evaluación del sistema ADAGIO (PMC4938495).

## Autora

María Celeste Cardona Gallo — Ingeniería Biológica, Universidad Nacional de Colombia, sede Medellín.

El código se distribuye bajo licencia MIT. Los datos conservan la licencia de su fuente original.
