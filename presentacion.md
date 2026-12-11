# Guion y estructura de diapositivas

> **Propósito:** Guía para preparar la exposición del artículo en PowerPoint, Google Slides, Canva o Beamer.
> **Duración sugerida:** 12–15 minutos.
> **Referencia principal:** Sonal, A., Singh, A., & Kant, C. (2025). *Optimized hybrid SVM-RF multibiometric framework for enhanced authentication using fingerprint, iris, and face recognition*. PeerJ Computer Science, 11:e2699.

---

## Diapositiva 1: Portada

**Contenido en pantalla:**

* **Título:** Implementación y análisis de un framework híbrido SVM-RF para reconocimiento biométrico multimodal
* **Subtítulo:** Características Gabor, selección GA+BFO y evaluación crítica
* **Materia:** Reconocimiento de Patrones
* **Presenta:** [Nombre(s)] | [Institución] | [Fecha]

**Elemento visual sugerido:**

* Iconos de rostro, huella e iris conectados a un bloque de clasificación.

**Notas del orador:**

> "Presentaremos una implementación en Python inspirada en el framework de Sonal et al. (2025). Explicaremos el pipeline, los resultados obtenidos y, en particular, las diferencias entre nuestra evaluación y las cifras publicadas."

---

## Diapositiva 2: Motivación y objetivo

**Contenido en pantalla:**

* Los sistemas unimodales pueden verse afectados por variaciones de captura, ruido o suplantación.
* La fusión de modalidades podría aportar información complementaria, pero requiere datos con identidades correctamente vinculadas.
* **Objetivo:** implementar y evaluar un pipeline de rostro, huella e iris que combina:
  * Descriptores Gabor.
  * Selección de características con GA y una búsqueda local inspirada en BFO.
  * SVM, Random Forest y votación suave.
* Comparar los resultados con el artículo de referencia sin asumir que ambos experimentos son equivalentes.

**Notas del orador:**

> "La pregunta no es solo si la fusión aumenta una métrica, sino si el protocolo permite evaluar autenticación multimodal real. Por eso distinguimos nuestros resultados de los publicados y señalamos las limitaciones de los datos."

---

## Diapositiva 3: Datos y tareas

| Modalidad | Colección utilizada | Tarea | Muestras procesadas | Prueba (30 %) |
| :-- | :-- | :-- | --: | --: |
| Rostro | 140k Real and Fake Faces (subconjunto) | Binaria: real/falso | 2,041 | 613 |
| Huella | SOCOFing, balanceado | Binaria: genuina/alterada | 12,000 | 3,600 |
| Iris | MMU Iris procesado | Identificación de 45 clases | 450 | 135 |
| Multimodal | Fusión sintética de las tres colecciones | Binaria: genuino/impostor | 2,330 | 699 |

**Puntos que deben quedar claros:**

* Las 2,041 imágenes faciales son el subconjunto procesado en este proyecto; no representan las 140,000 imágenes de la colección completa.
* SOCOFing contiene 6,000 huellas originales y muchas más alteradas; para este experimento se seleccionaron 6,000 de cada clase.
* MMU Iris aporta 450 imágenes de 45 clases en la versión procesada.
* Las colecciones no comparten identidades verificadas. Por eso, los 2,330 perfiles multimodales son sintéticos; igualar el tamaño de prueba de 699 al del artículo no significa que se hayan usado las mismas muestras ni el mismo protocolo.

**Elemento visual sugerido:**

* Una muestra de cada modalidad y un esquema que diferencie colecciones independientes de identidades enlazadas.

**Notas del orador:**

> "La fusión es una concatenación de vectores etiquetados mediante reglas programáticas, no una base real de personas con rostro, iris y huella asociados. Esta distinción es importante para interpretar las métricas."

---

## Diapositiva 4: Pipeline experimental

**Contenido en pantalla:**

1. `01_image_preprocessing.py` — escala de grises, mediana, redimensionamiento y CLAHE.
2. `02_feature_extraction.py` — banco Gabor y vectores de características.
3. `03_optimization.py` — selección GA+BFO y construcción de la fusión sintética.
4. `04_model_training.py` — partición y entrenamiento de SVM, RF e híbrido.
5. `05_evaluation.py` — métricas, matrices de confusión, curvas ROC y contrastes.

**Elemento visual sugerido:**

* Flujo de cinco etapas con entradas y archivos de salida principales.

**Notas del orador:**

> "El pipeline es modular y guarda los resultados de cada etapa. En la ejecución reportada se preprocesaron 115,072 imágenes y se generaron 115,072 vectores Gabor."

---

## Diapositiva 5: Etapa 1 — Preprocesamiento

**Contenido en pantalla:**

* Conversión a escala de grises.
* Filtro de mediana de $3\times3$ para reducir ruido impulsional.
* Redimensionamiento a $128\times128$ píxeles mediante interpolación bilineal.
* CLAHE: `clipLimit=2.0`, `tileGridSize=(8,8)`.
* **Resultado de la ejecución:** 115,072 imágenes procesadas.

**Elemento visual sugerido:**

* Comparación antes/después de una imagen real, mostrando el efecto del contraste local.

**Notas del orador:**

> "El preprocesamiento homogeneiza las dimensiones y el contraste de entrada. La cifra reportada corresponde a las imágenes procesadas por esta ejecución, no al tamaño completo anunciado por las fuentes de datos."

---

## Diapositiva 6: Etapa 2 — Características Gabor

**Contenido en pantalla:**

* Banco de **12 kernels** de $31\times31$: cuatro orientaciones por tres longitudes de onda.
* Respuestas calculadas en `CV_32F`.
* Para cada filtro se calculan media y varianza globales, más ambas estadísticas en una rejilla espacial de $4\times4$.
* $12\times(2+16\times2)=408$ características por imagen.
* **Resultado:** 115,072 vectores de 408 atributos.

**Elemento visual sugerido:**

* Imagen $128\times128$ dividida en 16 regiones y ejemplos de respuestas a orientaciones distintas.

**Notas del orador:**

> "Las estadísticas locales conservan información espacial que se perdería con un único resumen global. Los vectores se guardan para la etapa de selección y se procesan en paralelo."

---

## Diapositiva 7: Etapa 3 — Selección y fusión

**Contenido en pantalla:**

* La búsqueda genética representa cada subconjunto como una máscara binaria sobre 408 características.
* Aptitud: $0.90\,\mathrm{Acc}_{val}+0.10(1-k/D)$.
* Refinamiento local inspirado en BFO: invierte uno o dos bits y conserva el cambio solo si mejora la aptitud; hasta 20 pasos.
* Características retenidas:
  * Rostro: 183.
  * Huella: 197.
  * Iris: 209.
* Concatenación final: **589 dimensiones** y **2,330 perfiles** (1,527 genuinos; 803 impostores).

**Advertencia metodológica:**

* La máscara GA+BFO se seleccionó antes de la partición final de entrenamiento/prueba; por ello, el test no es completamente independiente de la selección de características.
* La implementación BFO es un refinamiento local codicioso inspirado en la quimiotaxis, no una implementación completa de todos los ciclos canónicos de BFO.

**Elemento visual sugerido:**

* Tres vectores reducidos concatenándose en un vector de 589 dimensiones, con una etiqueta que diga "fusión sintética".

**Notas del orador:**

> "La optimización usa una partición interna para evaluar candidatos, pero la selección final se realiza antes del split 70/30. Esto puede introducir fuga de información hacia la prueba y debe corregirse en una nueva evaluación."

---

## Diapositiva 8: Etapa 4 — Entrenamiento y evaluación

**Contenido en pantalla:**

* Partición estratificada 70/30 con semilla 42:
  * Rostro: 1,428 train / 613 test.
  * Huella: 8,400 / 3,600.
  * Iris: 315 / 135.
  * Multimodal: 1,631 / 699.
* SVM lineal: `StandardScaler` y calibración de probabilidades con tres pliegues.
* Random Forest: 100 árboles, profundidad máxima 20.
* Híbrido: `VotingClassifier` con votación suave y pesos iguales.
* Métricas: exactitud, precisión, recall, F1, AUC, log-loss y especificidad en tareas binarias.

**Notas del orador:**

> "Los tres clasificadores usan la misma partición por tarea. Aunque la partición es estratificada, no debe describirse como una prueba completamente ciega: la selección de características ocurrió previamente y la fusión reutiliza componentes de las colecciones."

---

## Diapositiva 9: Resultados — Rostro y huella

**Exactitud propia y valores de la Tabla 2 del artículo**
(las diferencias se expresan en puntos porcentuales y son descriptivas):

| Modalidad | Modelo | Proyecto | Artículo | Diferencia |
| :-- | :-- | --: | --: | --: |
| Rostro | SVM | 57.42 % | 54.52 % | +2.90 pp |
|  | RF | 59.71 % | 56.44 % | +3.27 pp |
|  | Híbrido | 60.36 % | 58.92 % | +1.44 pp |
| Huella | SVM | 76.31 % | 50.26 % | +26.05 pp |
|  | RF | 72.19 % | 62.21 % | +9.98 pp |
|  | Híbrido | 76.81 % | 64.41 % | +12.40 pp |

**Elemento visual sugerido:**

* Curvas ROC de rostro y huella; matriz de confusión de huella.

**Notas del orador:**

> "En nuestras particiones, el híbrido obtuvo la mayor exactitud de los tres modelos en ambas tareas. Las diferencias respecto al artículo no demuestran superioridad directa: en particular, para rostro se usó una colección alternativa y no se comparten necesariamente los datos ni las particiones."

---

## Diapositiva 10: Resultados — Iris

**Comparación de exactitud con la Tabla 2 del artículo**
(las diferencias son proyecto menos artículo, en puntos porcentuales):

| Modelo | Exactitud: proyecto | Exactitud: artículo | Diferencia | Precisión proyecto | F1 proyecto | AUC proyecto |
| :-- | --: | --: | --: | --: | --: | --: |
| SVM | 74.07 % | 55.18 % | +18.89 pp | 75.70 % | 71.32 % | 0.97 |
| RF | 75.56 % | 58.31 % | +17.25 pp | 74.89 % | 72.49 % | 0.98 |
| Híbrido SVM-RF | 83.70 % | 60.12 % | +23.58 pp | 86.15 % | 82.03 % | 0.99 |

* 45 clases; 135 muestras de prueba. Precisión y F1 son promedios ponderados; AUC es el promedio multiclase uno-contra-el-resto de nuestro experimento.
* La comparación con el artículo se limita a exactitud, pues las métricas adicionales mostradas corresponden a nuestra evaluación.
* Las diferencias son descriptivas, no una comparación controlada. El AUC alto no basta para afirmar generalización; hay pocas muestras por clase y el log-loss del híbrido fue 2.04.

**Elemento visual sugerido:**

* Tabla de métricas; no usar la matriz de confusión de 45 clases como figura principal porque sus etiquetas se superponen.

**Notas del orador:**

> "El híbrido alcanzó 83.70% de exactitud frente al 60.12% que el artículo reporta para su híbrido en la Tabla 2, una diferencia descriptiva de 23.58 puntos porcentuales. SVM y Random Forest también presentan exactitudes propias mayores que las cifras de esa tabla. No es una comparación controlada y las otras métricas de la tabla son solo las de nuestro experimento. La lectura debe ser prudente: el test contiene 135 imágenes distribuidas en 45 clases."

---

## Diapositiva 11: Resultados — Fusión multimodal

**Comparación con los resultados finales de 100 épocas del artículo:**

| Modelo | Exactitud: proyecto / artículo | F1: proyecto / artículo | AUC: proyecto / artículo |
| :-- | :--: | :--: | :--: |
| SVM | 70.96 / 54.52 % | 65.96 / 65.35 % | 0.75 / 0.68 |
| RF | 78.25 / 66.00 % | 77.05 / 67.45 % | 0.82 / 0.69 |
| Híbrido SVM-RF | 76.82 / 97.56 % | 74.12 / 98.12 % | 0.83 / 0.94 |

* Brecha del híbrido: **−20.74 puntos porcentuales** en exactitud y **−24.00 pp** en F1; AUC **−0.11**.
* Los resultados finales del artículo se presentan por separado de su Tabla 2, que contiene cifras multimodales distintas.
* La fusión propia es sintética: no hay identidades compartidas entre modalidades y se reutilizan algunos vectores de origen.

**Elemento visual sugerido:**

* Matriz de confusión y curva ROC multimodales, junto a la tabla de comparación.

**Notas del orador:**

> "El híbrido quedó muy por debajo de la exactitud publicada. No podemos atribuir la brecha a una sola causa: cambian los datos, las particiones y el protocolo, y nuestra fusión no representa identidades reales enlazadas. Las pruebas Z del CSV son exploratorias, no una comparación estadística controlada con el artículo."

---

## Diapositiva 12: Comparaciones estadísticas entre modelos

**Prueba de McNemar pareada** sobre las predicciones de cada par de modelos en la misma partición de prueba:

| Tarea | Híbrido vs. SVM | Híbrido vs. RF | RF vs. SVM |
| :-- | :-- | :-- | :-- |
| Rostro | ns ($p=0.1923$) | ns ($p=0.7237$) | ns ($p=0.4033$) |
| Huella | ns ($p=0.3551$) | **Significativa** ($p<0.001$) | **Significativa** ($p<0.001$) |
| Iris | **Significativa** ($p=0.0311$) | **Significativa** ($p=0.0034$) | ns ($p=0.8676$) |
| Multimodal | **Significativa** ($p<0.001$) | ns ($p=0.2821$) | **Significativa** ($p<0.001$) |

* **Lectura principal:** en multimodal, el híbrido difiere de SVM, pero no se detectó diferencia significativa frente a RF.
* **Alcance:** McNemar compara los desacuerdos de cada par sobre las mismas muestras; una diferencia significativa no indica por sí sola cuál modelo es mejor, por lo que debe leerse junto con las métricas.
* Los valores $p$ son nominales y no tienen ajuste por comparaciones múltiples.

**Elemento visual sugerido:**

* Tabla tipo mapa de calor: verde para diferencia significativa y gris para “ns”; conservar los valores $p$ visibles y aclarar que no hay corrección por comparaciones múltiples.

**Notas del orador:**

> "No basta con comparar porcentajes de exactitud. McNemar toma en cuenta qué ejemplos clasificó correctamente cada modelo y cuáles fueron sus desacuerdos. En la fusión multimodal, aunque RF tiene mayor exactitud que el híbrido, la diferencia pareada no resultó significativa ($p=0.2821$). En cambio, el híbrido sí difirió de SVM. Son contrastes sobre esta partición y sin ajuste por comparaciones múltiples, así que no prueban generalización a otros datos."

---

## Diapositiva 13: Qué revela la evaluación y cuáles son sus límites

**Contenido en pantalla:**

* Test multimodal: 458 genuinos y 241 impostores.
* Un clasificador que siempre predijera "genuino" alcanzaría **65.52 %** de exactitud.
* Híbrido: **76.82 %** de exactitud (+11.30 pp sobre ese referente).
* Sensibilidad: **96.07 %**; especificidad: **40.25 %**.
* Aceptó erróneamente **144 de 241 impostores**.
* McNemar híbrido–RF: $p=0.2821$ (sin diferencia significativa en esta prueba).

**Limitaciones para explicar en voz alta:**

* La selección GA+BFO ocurrió antes del split final.
* Los perfiles sintéticos pueden compartir componentes entre entrenamiento y prueba.
* Las pruebas Z frente al artículo asignan a sus proporciones el tamaño de prueba propio y suponen independencia; son exploratorias.
* No se aplicó corrección por comparaciones múltiples ni se evaluaron varias semillas.

**Notas del orador:**

> "La exactitud por sí sola puede ocultar un problema de seguridad: el modelo detecta la mayoría de los genuinos, pero también acepta muchos impostores. El AUC de 0.83 resume varios umbrales, mientras que la matriz refleja el umbral de decisión usado. No debemos ajustar ese umbral mirando el test."

---

## Diapositiva 14: Conclusiones y trabajo futuro

**Conclusiones:**

* Se completó un pipeline de cinco etapas para procesar, representar, seleccionar y clasificar datos biométricos.
* El híbrido obtuvo los mejores resultados propios de exactitud en rostro, huella e iris, pero no fue consistentemente superior en la fusión multimodal.
* La exactitud multimodal de 76.82 % y la especificidad de 40.25 % no sustentan todavía una afirmación de autenticación fiable en personas reales.
* La brecha frente al 97.56 % del artículo debe interpretarse considerando que los experimentos no usan datos y protocolos equivalentes.

**Trabajo futuro:**

* Utilizar una base multimodal con identidades verificadas y separar los conjuntos por sujeto.
* Realizar la selección de características dentro de validación cruzada anidada.
* Ajustar umbrales en validación y evaluar una sola vez en un test independiente.
* Repetir con varias semillas, intervalos de confianza y tasas de falsa aceptación/falso rechazo.
* Reproducir los datos y el protocolo del artículo para poder comparar de forma controlada.

**Notas del orador:**

> "El aporte principal es la implementación y el análisis crítico de sus resultados, no una reproducción exacta ni una validación clínica o de seguridad. Una base con identidades enlazadas y un protocolo sin fuga de información son requisitos para la siguiente etapa."
