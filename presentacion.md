# 🎞️ Guion y Estructura de Diapositivas: Framework Híbrido SVM-RF Multi-Biométrico

> **Propósito:** Guía lista para trasladar a PowerPoint, Google Slides, Canva o Beamer (LaTeX).
> **Duración sugerida de exposición:** 12 a 15 minutos (aprox. 1 minuto por diapositiva).
> **Base científica:** *Sonal, Singh A., & Kant C. (2025). Optimized hybrid SVM-RF multibiometric framework for enhanced authentication using fingerprint, iris, and face recognition. PeerJ Computer Science, 11:e2699.*

---

## Diapositiva 1: Portada

**Contenido en pantalla:**

* **Título:** Implementación y Análisis de un Framework Híbrido SVM-RF para Autenticación Multi-Biométrica
* **Subtítulo:** Extracción Espacial-Frecuencial con Filtros de Gabor y Optimización Metaheurística (GA + BFO)
* **Materia:** Reconocimiento de Patrones (Maestría en Ciencias de la Computación — FCC, BUAP)
* **Referencia Base:** Sonal et al. (2025), *PeerJ Computer Science*
* **Presenta:** [Tu Nombre] | Fecha: [Fecha de exposición]

**Elemento visual sugerido:**

* Iconografía minimalista combinando los tres rasgos biométricos (rostro, huella dactilar e iris) conectados hacia un escudo o nodo de decisión.

**Notas del orador:**

> "Buenos días/tardes. Hoy presentaré la implementación, optimización y evaluación experimental de un sistema de autenticación multi-biométrica basado en el framework híbrido SVM-RF propuesto por Sonal et al. (2025), contrastando nuestros resultados contra los reportados en el artículo original."

---

## Diapositiva 2: Motivación y Planteamiento del Problema

**Contenido en pantalla:**

* **Limitaciones de la Biometría Unimodal:**
  * Sensibilidad a ruido del sensor, iluminación y oclusiones (ej. pestañas en iris, cortes en huellas).
  * Vulnerabilidad ante ataques de suplantación (*spoofing* facial o huellas alteradas).
  * Alta Tasa de Falsa Aceptación (FAR) o Falso Rechazo (FRR) al depender de un solo rasgo.
* **Propuesta de Solución:**
  * Integrar **3 modalidades complementarias** (Rostro + Huella + Iris) mediante fusión a nivel de características.
  * Reducir dimensionalidad ruidosa con metaheurísticas (**GA + BFO**).
  * Combinar fronteras lineales (**SVM**) con resistencia al ruido no lineal (**Random Forest**).

**Notas del orador:**

> "Un sistema basado únicamente en rostro o huella puede fallar ante condiciones adversas o ataques de presentación. La hipótesis del artículo —y de nuestra implementación— es que al extraer texturas robustas y combinar múltiples rasgos biométricos, se compensan las debilidades individuales."

---

## Diapositiva 3: Datasets Biométricos Utilizados

**Contenido en pantalla:**

* Tabla resumen de los conjuntos de datos:

| Modalidad                      | Dataset                           | Tarea                          |   Muestras Totales   |          Test Ciego (30%)          |
| :----------------------------- | :-------------------------------- | :----------------------------- | :------------------: | :--------------------------------: |
| **Rostro (Face)**        | *Real and Fake Face Detection*  | Binaria (Real vs. Fake)        |        2,041        |                613                |
| **Huella (Fingerprint)** | *SOCOFing* (balanceado 50/50)   | Binaria (Real vs. Alterada)    | 12,000 *(6k / 6k)* |               3,600               |
| **Iris**                 | *MMU Iris Database*             | Multiclase (45 sujetos)        |         450         |                135                |
| **Multimodal**           | Fusión Face + Fingerprint + Iris | Binaria (Genuino vs. Impostor) |        2,330        | **699** *(igual al paper)* |

**Elemento visual sugerido:**

* 3 ejemplos de imágenes reales del dataset (una cara, una huella de SOCOFing y un ojo de MMU Iris).

**Notas del orador:**

> "Trabajamos con tres corpus públicos estándar. Un punto crítico que detectamos durante el desarrollo fue que SOCOFing tiene 49,270 huellas alteradas frente a solo 6,000 reales (89.14% desbalance); por ello realizamos un balanceo 50/50 para evitar que el modelo colapsara prediciendo siempre la clase mayoritaria. Para el caso multimodal, construimos 2,330 perfiles fusionados para igualar exactamente las 699 muestras de prueba del artículo."

---

## Diapositiva 4: Arquitectura General del Pipeline

**Contenido en pantalla:**

* Pipeline modular en Python (`main.py` + `src/`):
  1. `01_image_preprocessing.py` $\rightarrow$ Limpieza y estandarización ($128 \times 128$, Mediana, CLAHE).
  2. `02_feature_extraction.py` $\rightarrow$ Banco de 12 filtros de Gabor (`CV_32F`, rejilla $4 \times 4$).
  3. `03_optimization.py` $\rightarrow$ Selección GA + BFO y Fusión Multimodal.
  4. `04_model_training.py` $\rightarrow$ `StandardScaler` + SVM + RF + *Soft Voting*.
  5. `05_evaluation.py` $\rightarrow$ Métricas científicas, Matrices de Confusión y Curvas ROC.

**Elemento visual sugerido:**

* Diagrama de flujo horizontal con las 5 cajas conectadas por flechas (puedes copiar el diagrama Mermaid del `README.md` o dibujarlo con bloques limpios).

**Notas del orador:**

> "El sistema se diseñó bajo una arquitectura modular de cinco etapas ejecutables de forma reproducible desde `main.py`, aprovechando procesamiento paralelo en CPU tanto en la extracción de características como en el entrenamiento."

---

## Diapositiva 5: Etapa 1 — Preprocesamiento Imagenológico

**Contenido en pantalla:**

* **Objetivo:** Homogeneizar imágenes provenientes de sensores heterogéneos.
* **Secuencia aplicada:**
  1. Conversión a **escala de grises**.
  2. **Filtro de Mediana ($3 \times 3$):** Elimina ruido impulsional (*sal y pimienta*) sin difuminar bordes críticos.
  3. **Redimensionamiento ($128 \times 128$ px):** Interpolación bilineal (`cv2.INTER_LINEAR`).
  4. **Ecualización Adaptativa (CLAHE):** `clipLimit = 2.0`, `tileGridSize = (8, 8)` para resaltar micro-texturas locales (crestas papilares y estroma del iris).

**Elemento visual sugerido:**

* Comparativa "Antes vs. Después" de una huella o iris mostrando cómo CLAHE resalta las texturas.

**Notas del orador:**

> "Antes de extraer patrones matemáticos, estandarizamos todas las imágenes a 128 por 128 píxeles, limpiamos el ruido impulsional con un filtro de mediana 3x3 y aplicamos CLAHE para normalizar la iluminación local."

---

## Diapositiva 6: Etapa 2 — Extracción Gabor Espacial-Frecuencial

**Contenido en pantalla:**

* **Banco de Filtros de Gabor (12 Kernels $31 \times 31$):**
  * $4$ orientaciones ($\theta \in \{0^\circ, 45^\circ, 90^\circ, 135^\circ\}$) $\times$ $3$ frecuencias ($\lambda$).
* **Mejoras técnicas implementadas:**
  * Convolución en **`cv2.CV_32F`** (evita recortar a cero las respuestas armónicas negativas).
  * **Rejilla espacial $4 \times 4$ ($16$ cuadrantes de $32 \times 32$ px):** Conserva la ubicación topológica de ojos, boca, minucias y anillos del iris.
  * Estadísticas globales ($24$) + locales ($384$) = **408 dimensiones por imagen**.
  * Paralelizado con `ProcessPoolExecutor`.

**Elemento visual sugerido:**

* Esquema de una imagen $128 \times 128$ dividida en una cuadrícula $4 \times 4$ con los 4 ángulos de Gabor.

**Notas del orador:**

> "En una primera versión, calcular solo media y varianza globales (24 números) borraba la geometría del rostro y del iris, dando resultados cercanos al azar. Al corregir el tipo de dato a punto flotante `CV_32F` y extraer estadísticas sobre una rejilla espacial 4x4, pasamos a 408 características ricas que preservan la estructura espacial."

---

## Diapositiva 7: Etapa 3 — Optimización Híbrida (GA + BFO) y Fusión

**Contenido en pantalla:**

* **Problema:** 408 dimensiones (y >1,000 al fusionar) generan colinealidad (*maldición de la dimensionalidad*).
* **Estrategia Metaheurística Híbrida:**
  1. **Algoritmo Genético (`PyGAD`):** Exploración global binaria.
  2. **Bacterial Foraging Optimization (BFO):** Refinamiento quimiotáctico local (voltereta y nado) sobre el mejor cromosoma.
* **Función de Aptitud Multiobjetivo (con `StandardScaler`):**
  $$
  \text{Fitness}(\mathbf{v}) = 0.90 \cdot \text{Accuracy}(\mathbf{v}) + 0.10 \cdot \left(1 - \frac{k}{D}\right)
  $$
* **Fusión Multimodal:** Concatenación $[X_{\text{face}}, X_{\text{fingerprint}}, X_{\text{iris}}]$ en un único vector por perfil.

**Notas del orador:**

> "Para seleccionar únicamente las características discriminantes, combinamos un Algoritmo Genético para búsqueda global con una fase local de Bacterial Foraging Optimization. La función de fitness premia un 90% la exactitud de clasificación y un 10% la compacidad del vector."

---

## Diapositiva 8: Etapa 4 — Clasificación Híbrida SVM-RF

**Contenido en pantalla:**

* **Protocolo de Validación:** Split estratificado **70% Train / 30% Test ciego**.
* **Estandarización obligatoria (`Pipeline` con `StandardScaler`):**
  * Normaliza medias y varianzas a $\mu=0, \sigma=1$ sin fuga de datos hacia el conjunto de prueba.
* **Arquitectura del Ensamble (`VotingClassifier`):**
  * **SVM:** `LinearSVC` (`class_weight='balanced'`) + calibración sigmoidal (`CalibratedClassifierCV`).
  * **Random Forest:** `100` árboles (`max_depth=20`, `class_weight='balanced'`).
  * **Híbrido (Soft Voting):** Promedio ponderado de probabilidades a posteriori:
    $$
    P_{\text{híb}}(y=c \mid \mathbf{x}) = \frac{1}{2}\left[P_{\text{SVM}}(y=c \mid \mathbf{x}) + P_{\text{RF}}(y=c \mid \mathbf{x})\right]
    $$

**Notas del orador:**

> "Sin escalar los datos, la varianza —que crece cuadráticamente— domina por completo el margen euclidiano del SVM. Al encapsular `StandardScaler` en pipelines independientes para SVM y Random Forest y combinarlos mediante votación suave, estabilizamos las probabilidades finales."

---

## Diapositiva 9: Resultados Unimodales — Face y Fingerprint

**Contenido en pantalla:**

* **Comparativa vs. Artículo Original (Sonal et al., 2025):**

| Modalidad                          | Modelo           | Exactitud (Nuestro) | Exactitud (Paper) |    Diferencia    | AUC (Nuestro) |
| :--------------------------------- | :--------------- | :-----------------: | :---------------: | :---------------: | :------------: |
| **FACE** ($N=613$)         | SVM              |  **57.42%**  |      54.52%      | **+2.90%** |      0.64      |
|                                    | RF               |  **59.71%**  |      56.44%      | **+3.27%** |      0.63      |
|                                    | **HYBRID** |  **60.36%**  |      58.92%      | **+1.44%** | **0.65** |
| **FINGERPRINT** ($N=3600$) | SVM              |  **76.31%**  |      50.26%      | **+26.05%** |      0.84      |
|                                    | RF               |  **72.19%**  |      62.21%      | **+9.98%** |      0.79      |
|                                    | **HYBRID** |  **76.81%**  |      64.41%      | **+12.40%** | **0.84** |

**Elemento visual sugerido:**

* Insertar `results/confusion_matrix_fingerprint.png` y `results/roc_curve_fingerprint.png`.

**Notas del orador:**

> "En ambas modalidades superamos los resultados del artículo original. Destaca especialmente Fingerprint: el SVM del artículo obtenía apenas 50.26% (con un recall de 17.41%), mientras que nuestra extracción por rejilla y escalado alcanza 76.81% de exactitud con 0.84 de AUC en un conjunto perfectamente balanceado."

---

## Diapositiva 10: Resultados Unimodales — Iris (45 Clases)

**Contenido en pantalla:**

* **Comparativa vs. Artículo Original (MMU Iris, $N_{\text{test}}=135$):**

| Modelo                  | Exactitud (Nuestro) | Exactitud (Paper) | Precisión (Nuestro) | F1-Score (Nuestro) |      AUC      |
| :---------------------- | :-----------------: | :---------------: | :------------------: | :----------------: | :------------: |
| SVM                     |  **74.07%**  |      55.18%      |        75.70%        |       71.32%       |      0.97      |
| RF                      |  **75.56%**  |      58.31%      |        74.89%        |       72.49%       |      0.98      |
| **HYBRID SVM-RF** |  **83.70%**  |      60.12%      |   **86.15%**   |  **82.03%**  | **0.99** |

* **Ganancia neta frente al artículo:** **+23.58 puntos porcentuales** en exactitud.

**Elemento visual sugerido:**

* Insertar `results/confusion_matrix_iris.png` (se observa claramente la diagonal dominante de las 45 clases).

**Notas del orador:**

> "En la modalidad de Iris —la más exigente por tener 45 clases con pocas muestras por persona— el ensamble híbrido logra un 83.70% de exactitud y un AUC de 0.99, superando ampliamente el 60.12% reportado en el artículo."

---

## Diapositiva 11: Resultados Multimodales ($N_{\text{test}} = 699$)

**Contenido en pantalla:**

* **Comparativa en el Dataset Multi-Biométrico Combinado:**

| Modelo                  | Exactitud (Nuestro) | Exactitud (Paper) | Precisión (Nuestro) | F1-Score (Nuestro) |      AUC      |
| :---------------------- | :-----------------: | :---------------: | :------------------: | :----------------: | :------------: |
| SVM                     |  **70.96%**  |      65.03%      |   **71.53%**   |       65.96%       |      0.75      |
| RF                      |  **78.25%**  |      65.99%      |   **78.07%**   |  **77.05%**  |      0.82      |
| **HYBRID SVM-RF** |       76.82%       | **97.56%** |        78.45%        |       74.12%       | **0.83** |

* **Discusión crítica de la brecha (76.82% vs. 97.56%):**
  1. **Perfiles quiméricos vs. sujetos reales correlacionados:** Al fusionar 3 datasets públicos de personas distintas, la modalidad facial (~60%) aporta ruido no correlacionado.
  2. **Descriptores GLCM y ponderación:** El paper incluye descriptores GLCM (energía, entropía, homogeneidad) y ajuste fino; en nuestra fusión 50/50, el `LinearSVC` (Spec: 24.90%) atenúa ligeramente al RF (78.25%).

**Elemento visual sugerido:**

* Insertar `results/confusion_matrix_multimodal.png` y `results/roc_curve_multimodal.png`.

**Notas del orador:**

> "En el escenario multimodal, nuestros modelos base SVM y RF superan nuevamente a los del artículo (70.96% y 78.25% frente a 65%). Sin embargo, nuestro híbrido llega a 76.82% (AUC 0.83) frente al 97.56% del artículo. Esto se explica científicamente porque al combinar tres datasets independientes en perfiles quiméricos no existe correlación intra-sujeto real, y además el peso equiponderado del SVM lineal arrastra parcialmente al Random Forest."

---

## Diapositiva 12: Hallazgos Técnicos y Mejoras Clave Logradas

**Contenido en pantalla:**

* **4 Decisiones de Ingeniería que transformaron el rendimiento:**
  1. **Detección del espejismo de desbalance:** Identificamos que el 89.14% inicial en Huella era un colapso de clase mayoritaria y lo corregimos con balanceo 50/50.
  2. **Precisión en Gabor (`CV_32F` + Rejilla $4 \times 4$):** Pasamos de 24 a 408 dimensiones preservando la topología espacial.
  3. **Escalado Z-Score (`StandardScaler`):** Indispensable para que la escala cuadrática de la varianza no anule a las medias en el SVM.
  4. **Paralelización CPU:** Extracción y entrenamiento acelerados con `ProcessPoolExecutor` y `n_jobs=-1`.

**Notas del orador:**

> "Más allá de las cifras, el mayor aprendizaje de ingeniería en este proyecto fue diagnosticar errores silenciosos clásicos en Machine Learning: desbalance oculto en métricas globales, truncamiento de filtros en OpenCV y falta de normalización antes de SVM."

---

## Diapositiva 13: Conclusiones y Trabajo a Futuro (SSI + ZKP)

**Contenido en pantalla:**

* **Conclusiones:**
  * Se replicó y mejoró la etapa de extracción y clasificación unimodal de Sonal et al. (2025), superando al paper en **Face (60.36%)**, **Fingerprint (76.81%)** e **Iris (83.70%, AUC 0.99)**.
  * La optimización híbrida **GA + BFO** redujo la dimensionalidad manteniendo capacidad discriminante.
* **Trabajo Futuro — Biometría Descentralizada (Tesis):**
  * **Soberanía de Datos (SSI):** Emitir el *embedding* biométrico optimizado como una **Credencial Verificable** en la billetera móvil del usuario (*Hyperledger Indy / Aries*), eliminando *honeypots* centralizados.
  * **Privacidad Criptográfica:** Autenticación en el borde mediante **Pruebas de Conocimiento Cero (ZKP)** sin almacenar jamás la imagen ni el vector en servidores.

**Notas del orador:**

> "Como conclusión, demostramos que una extracción textural cuidadosa y un correcto escalado permiten superar las líneas base del estado del arte en modalidades individuales. Como trabajo futuro vinculado a mi tesis, estos embeddings optimizados están diseñados para almacenarse en billeteras de Identidad Auto-Soberana y verificarse con Pruebas de Conocimiento Cero sin exponer datos biométricos en servidores centrales. Muchas gracias, quedo atento a sus preguntas."
