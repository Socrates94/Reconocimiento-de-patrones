# 🎯 Estrategia Integral de Preparación, Presentación y Defensa (Meta: 14 de Diciembre de 2026)

**Proyecto:** Framework Híbrido SVM-RF para Autenticación Multi-Biométrica  
**Referencia Base:** Sonal, Singh A., & Kant C. (2025). *Optimized hybrid SVM-RF multibiometric framework for enhanced authentication using fingerprint, iris, and face recognition.* PeerJ Computer Science, 11:e2699.  
**Contexto:** Reconocimiento de Patrones — Maestría en Ciencias de la Computación (FCC, BUAP)

---

## 🚨 0. Diagnóstico Actual del Repositorio (¡Alerta Roja antes del 14!)

Al auditar tu repositorio hoy (**3 de diciembre**), el código en `src/` y los resultados en `results/` ya están implementados y funcionan, **pero existe una inconsistencia crítica entre tu código/diapositivas y tu artículo en LaTeX (`Articulo RP/`)**:

1. **Inconsistencia de métricas en `Articulo RP/04-Experimental.tex`:**
   * Tu código real (`src/05_evaluation.py`), `README.md` y `presentacion.md` reportan:
     * **Face:** `60.36%` (Hybrid, AUC `0.65`)
     * **Fingerprint:** `76.81%` (Hybrid, AUC `0.84`)
     * **Iris (45 clases):** `83.70%` (Hybrid, AUC `0.99`)
     * **Multimodal ($N_{\text{test}}=699$):** SVM `70.96%`, RF `78.25%`, Hybrid `76.82%` (AUC `0.83`)
   * En cambio, `Articulo RP/04-Experimental.tex` **todavía tiene números y texto del artículo original** (`97.56%`, pérdida `0.02`, AUC `0.94`, `446 TP / 236 TN / 5 FP / 12 FN`, y menciona *"100 épocas"* —cuando SVM y Random Forest **no entrenan por épocas**).
2. **Inconsistencia en `Articulo RP/03-Method.tex`:**
   * Aún describe la extracción Gabor como solo "media y varianza" sin mencionar la **rejilla espacial $4 \times 4$ (408 dimensiones)** ni el tipo **`cv2.CV_32F`**, y menciona `DEAP` y `Mealpy` cuando tu `src/03_optimization.py` usa `PyGAD` y BFO implementado manualmente en NumPy.
3. **Posible pregunta sobre *Data Leakage* en `src/03_optimization.py`:**
   * En `03_optimization.py` (líneas 314–316), la función de fitness de GA+BFO hace un `train_test_split(..., test_size=0.25, random_state=42)` sobre `X_sub` (que en Face e Iris es todo el dataset), y después `04_model_training.py` hace otro `train_test_split(..., test_size=0.30, random_state=42)`. Esto significa que algunas muestras del test ciego final pudieron haber sido vistas indirectamente durante la selección de características. **Si el profesor revisa el código, te lo puede preguntar.**

> **Regla de oro:** Si sincronizas el LaTeX con tus resultados reales y entiendes estas decisiones de diseño, **nada te tomará por sorpresa**.

---

## 📅 1. Plan Estratégico Día a Día (3 al 14 de Diciembre)

Tienes **11 días** efectivos. Divide el trabajo en 4 bloques claros:

### Bloque A: Sincronización Código ↔ Artículo LaTeX (Días 1–3 | Dic 3–5)
* **Día 1 (Hoy, Dic 3):**
  * Leer completo este documento y verificar que puedes correr `python main.py` (o al menos `04_model_training.py` y `05_evaluation.py`) en tu entorno `.venv` sin errores.
* **Día 2 (Dic 4):**
  * Actualizar `Articulo RP/03-Method.tex` para que describa **exactamente** lo que hace tu código:
    * 12 kernels de Gabor ($4$ orientaciones $\times 3$ frecuencias), convolución `cv2.CV_32F`, rejilla espacial $4 \times 4$ ($408$ características).
    * Optimización con `PyGAD` (GA) + BFO quimiotáctico en NumPy.
    * `LinearSVC` con `StandardScaler` + `CalibratedClassifierCV` + `RandomForestClassifier` + `VotingClassifier(voting='soft')`.
* **Día 3 (Dic 5):**
  * Actualizar `Articulo RP/04-Experimental.tex` y `05-Conclusions.tex` con tus **métricas reales**, copiar las figuras reales de `results/` a `Articulo RP/Figuras/` (y eliminar referencias a "100 épocas" o cifras de `97.56%` como si fueran tuyas; en su lugar, incluir la **tabla comparativa Nuestro vs. Sonal et al. 2025**).
  * Compilar `Articulo RP/main.tex` a PDF y revisar que no haya tablas cortadas, referencias rotas (`??`) ni faltas de ortografía.

### Bloque B: Opcional de Alto Impacto + Diapositivas (Días 4–6 | Dic 6–8)
* **Día 4 (Dic 6) — Opcional técnico (si quieres blindar el proyecto):**
  * *Blindaje contra Data Leakage:* Separar el `train_test_split` 70/30 **antes** de correr GA+BFO para que el optimizador solo vea el 70% de entrenamiento (si decides no re-entrenar por tiempo, prepara la explicación crítica como "trabajo futuro / limitación metodológica").
  * *Mejora rápida en Multimodal:* Probar `weights=[1, 2]` o `[0.35, 0.65]` en el `VotingClassifier` (dando más peso a RF que tiene 78.25% vs SVM 70.96%) para ver si el Híbrido supera a ambos en Multimodal.
* **Día 5–6 (Dic 7–8):**
  * Pasar `presentacion.md` (13 diapositivas) a tu herramienta visual (Beamer, PowerPoint, Google Slides o Canva).
  * **Regla visual:** Poco texto, ecuaciones limpias, diagramas claros y tus gráficas reales de `results/` (matrices de confusión y curvas ROC). Incluye una imagen real de ejemplo de Face, SOCOFing y MMU Iris en la Diapositiva 3.

### Bloque C: Dominio Conceptual y Simulacro de Preguntas (Días 7–9 | Dic 9–11)
* **Día 7 (Dic 9):** Estudiar Niveles 1, 2 y 3 del mapa de conceptos (Preprocesamiento, Gabor, GA+BFO). Explicarlo en voz alta sin ver notas.
* **Día 8 (Dic 10):** Estudiar Niveles 4, 5 y 6 (SVM, RF, Soft Voting, Métricas, Crítica al Paper y SSI+ZKP).
* **Día 9 (Dic 11):** Practicar exclusivamente el **Banco de Preguntas en Curva** (Sección 3). Pide a un compañero o usa este chat para hacerte un examen oral simulado.

### Bloque D: Ensayo General y Logística Final (Días 10–11 | Dic 12–13)
* **Día 10 (Dic 12):** 2 ensayos completos cronometrados (meta: **12–14 minutos** de exposición, dejando tiempo para preguntas). Ajustar transiciones.
* **Día 11 (Dic 13):** Verificar PDF del artículo, PDF/PPTX de diapositivas, respaldo en USB/nube y comprobar que el entorno en tu laptop abre las gráficas y scripts al instante por si el profesor pide ver código. **Descansar bien.**
* **Día D (Dic 14):** Presentación y defensa.

---

## 🧠 2. Mapa de Conceptos Clave (De lo Básico a lo Complejo)

Domina estos 6 niveles en orden. Si entiendes la intuición + la matemática básica + por qué está en tu código, podrás responder cualquier pregunta.

### Nivel 1: Fundamentos de Reconocimiento de Patrones y Preprocesamiento
1. **¿Qué es un patrón y un vector de características?**
   * Un *patrón* es una entidad física o señal (rostro, huella, iris). Una imagen cruda de $128 \times 128$ tiene $16,384$ píxeles; meter eso directo a un clasificador clásico genera ruido e invarianzas pobres. Por eso transformamos la imagen en un **vector de características** $\mathbf{x} \in \mathbb{R}^D$ más compacto y discriminante.
2. **Preprocesamiento en `01_image_preprocessing.py`:**
   * **Escala de grises:** Reduce de 3 canales (RGB) a 1 canal de intensidad (la textura de huellas, iris y micro-texturas faciales vive en la luminancia, no en el color).
   * **Filtro de Mediana ($3 \times 3$):** Filtro *no lineal* que reemplaza cada píxel por la mediana de su vecindad. **¿Por qué Mediana y no Gaussiano?** Porque el filtro Gaussiano *promedia* y difumina los bordes (crestas de la huella, bordes pupilares), mientras que la mediana elimina ruido impulsional (*sal y pimienta*) **preservando bordes nítidos**.
   * **Redimensionamiento ($128 \times 128$):** Estandariza la dimensión espacial usando **interpolación bilineal** (`cv2.INTER_LINEAR`), indispensable para que todos los vectores tengan exactamente el mismo tamaño.
   * **CLAHE (*Contrast Limited Adaptive Histogram Equalization*):** A diferencia de la ecualización global (que puede quemar zonas claras u oscuras), CLAHE divide la imagen en bloques (`tileGridSize=(8,8)`) y ecualiza localmente limitando la amplificación de ruido (`clipLimit=2.0`). Esto resalta crestas dactilares y fibras del estroma del iris bajo iluminación desigual.

### Nivel 2: Extracción de Características Espacial-Frecuenciales (Filtros de Gabor)
1. **¿Qué es un Filtro de Gabor?**
   * Es una **onda sinusoidal plana modulada por una envolvente Gaussiana**. Actúa como un detector de bordes y texturas sintonizado a una **orientación** ($\theta$) y una **frecuencia/longitud de onda** ($\lambda$) específicas (similar a cómo funcionan las células simples de la corteza visual humana).
2. **Tu banco de filtros en `02_feature_extraction.py`:**
   * **12 kernels** de $31 \times 31$: $4$ orientaciones ($\theta \in \{0^\circ, 45^\circ, 90^\circ, 135^\circ\}$) $\times$ $3$ escalas/longitudes de onda ($\lambda$).
3. **Las 2 decisiones críticas de ingeniería que debes presumir:**
   * **¿Por qué `cv2.CV_32F` (punto flotante de 32 bits) y no `uint8`?** Una convolución con Gabor produce respuestas tanto positivas como negativas (fases de la onda). Si usas `uint8` (0 a 255), OpenCV **trunca a cero** todas las respuestas negativas, perdiendo la mitad de la información textural. `CV_32F` conserva el espectro completo.
   * **¿Por qué rejilla espacial $4 \times 4$ (408 dimensiones) en lugar de solo media y varianza globales (24 dimensiones)?** Si sacas media y varianza de toda la imagen, destruyes la **topología espacial** (no sabes si la textura está en los ojos, la boca o el fondo). Dividiendo la imagen $128 \times 128$ en $16$ cuadrantes de $32 \times 32$:
     $$24 \text{ (globales: } 12 \text{ filtros} \times 2\text{)} + 384 \text{ (locales: } 16 \text{ bloques} \times 12 \text{ filtros} \times 2\text{)} = \mathbf{408 \text{ dimensiones}}$$

### Nivel 3: Selección de Características y Metaheurísticas (GA + BFO)
1. **Maldición de la dimensionalidad:**
   * Con 408 dimensiones (y $>1,200$ al concatenar 3 modalidades), muchas características son redundantes o ruidosas. Esto aumenta el costo computacional y el riesgo de sobreajuste (*overfitting*), especialmente en datasets pequeños como MMU Iris (450 imágenes).
2. **Tipos de selección de características:**
   * *Filter* (ej. correlación de Pearson, Chi-cuadrado): rápidas pero ignoran al clasificador.
   * *Wrapper* (como **GA + BFO**): usan el desempeño real de un clasificador (`LinearSVC`) para evaluar subconjuntos de características. Son más precisos aunque más costosos.
   * *Embedded* (ej. LASSO, importancia en Random Forest).
3. **¿Cómo funciona tu optimizador híbrido en `03_optimization.py`?**
   * **Representación:** Cada solución es un vector binario (cromosoma) de longitud $D$, donde `1` = característica seleccionada y `0` = descartada.
   * **Función de Aptitud (*Fitness*) Multiobjetivo:**
     $$\text{Fitness}(\mathbf{v}) = 0.90 \cdot \text{Accuracy}(\mathbf{v}) + 0.10 \cdot \left(1 - \frac{k}{D}\right)$$
     Maximiza la exactitud (peso 90%) mientras premia la compacidad (peso 10%, donde $k$ es el número de características activas y $D$ el total).
   * **Algoritmo Genético (`PyGAD`):** Realiza **exploración global** del espacio combinatorio ($2^D$ posibles subconjuntos) mediante selección de padres, cruce y mutación.
   * **BFO (*Bacterial Foraging Optimization*):** Realiza **explotación/refinamiento local** sobre el mejor cromosoma del GA simulando la **quimiotaxis** bacteriana:
     * *Voltereta (Tumble):* Perturba aleatoriamente 1 o 2 bits del vector.
     * *Nado (Swim):* Si el fitness mejora, acepta la nueva posición y sigue buscando en esa vecindad. Así evita quedar atrapado en óptimos locales subóptimos.

### Nivel 4: Clasificación Base e Híbrida (SVM, Random Forest y Soft Voting)
1. **Estandarización obligatoria (`StandardScaler`):**
   * Tus vectores mezclan **medias** y **varianzas** de respuestas de Gabor. Las varianzas crecen cuadráticamente y tienen órdenes de magnitud mucho mayores que las medias.
   * **SVM** calcula distancias y márgenes euclidianos: sin `StandardScaler`, las varianzas dominan por completo el hiperplano y el SVM colapsa.
   * Se encapsula dentro de `sklearn.pipeline.Pipeline` para que la media y desviación estándar se calculen **únicamente sobre `X_train`** y se apliquen a `X_test`, evitando **fuga de datos (*data leakage*)**.
2. **Support Vector Machine (`LinearSVC` + `CalibratedClassifierCV`):**
   * Busca el **hiperplano óptimo que maximiza el margen** geométrico entre clases. Se usa kernel lineal por eficiencia computacional en alta dimensión (como en el paper).
   * **¿Por qué `CalibratedClassifierCV`?** `LinearSVC` por sí solo solo entrega la distancia al hiperplano (`decision_function`), **no probabilidades**. La calibración sigmoidal (*Platt scaling*, `cv=3`) transforma esas distancias en probabilidades bien calibradas $P_{\text{SVM}}(y=c \mid \mathbf{x})$ para poder combinarlas con Random Forest.
   * **`class_weight='balanced'`:** Penaliza más los errores en clases minoritarias de forma inversamente proporcional a su frecuencia.
3. **Random Forest (`RandomForestClassifier`):**
   * Ensamble de **100 árboles de decisión** (`max_depth=20`) entrenados mediante *Bagging* (muestreo con reemplazo) y selección aleatoria de atributos en cada nodo usando **Impureza de Gini**.
   * **Complementariedad con SVM:** Mientras SVM traza fronteras lineales rígidas de máximo margen, Random Forest captura relaciones **no lineales** y es muy robusto al ruido, reduciendo la varianza del modelo.
4. **Modelo Híbrido (`VotingClassifier(voting='soft')`):**
   * Promedia las probabilidades a posteriori de ambos clasificadores:
     $$P_{\text{híbrido}}(y=c \mid \mathbf{x}) = \frac{1}{2} \left[ P_{\text{SVM}}(y=c \mid \mathbf{x}) + P_{\text{RF}}(y=c \mid \mathbf{x}) \right]$$
   * **¿Por qué *Soft Voting* y no *Hard Voting*?** Porque en *Hard Voting* con solo 2 clasificadores, cualquier desacuerdo es un empate 1 a 1. El *Soft Voting* aprovecha la **certeza probabilística** de cada modelo (si uno duda 51/49 y el otro está seguro 90/10, gana el consenso de mayor confianza).

### Nivel 5: Evaluación Científica y Protocolo Experimental
1. **Split Estratificado 70% / 30%:** Mantiene la misma proporción de clases en entrenamiento y prueba ciega.
2. **Métricas clave que debes saber definir al instante:**
   * **Accuracy (Exactitud):** $(TP + TN) / \text{Total}$. Engañosa si hay desbalance (ej. 89% alteradas en SOCOFing).
   * **Precision:** $TP / (TP + FP)$. De los que el sistema dejó pasar como genuinos, ¿cuántos lo eran realmente? (Clave para seguridad).
   * **Recall (Sensibilidad):** $TP / (TP + FN)$. De todos los usuarios genuinos, ¿a cuántos aceptó?
   * **Especificidad:** $TN / (TN + FP)$. Capacidad de rechazar impostores. Complementaria a la **FAR** (*False Acceptance Rate* $= 1 - \text{Especificidad}$).
   * **F1-Score:** Media armónica entre Precision y Recall: $2 \cdot \frac{P \cdot R}{P + R}$.
   * **Curva ROC y AUC:** Grafica Sensibilidad ($TPR$) vs $1 - \text{Especificidad}$ ($FPR$) variando el umbral de decisión. Un $\text{AUC}=0.5$ es azar; $\text{AUC}=1.0$ es separación perfecta. *(En Iris multiclase de 45 clases se calcula en esquema One-vs-Rest).*
   * **Log-Loss (Entropía Cruzada):** Penaliza predicciones seguras pero equivocadas; mide qué tan bien calibradas están las probabilidades.

### Nivel 6: Análisis Crítico (Tu Implementación vs. Paper + Visión SSI/ZKP)
* **¿Por qué superamos al paper en todas las modalidades individuales?**
  1. Balanceo 50/50 de SOCOFing (eliminando el colapso de clase mayoritaria donde el SVM del paper tenía `17.41%` de recall).
  2. Extracción Gabor en `CV_32F` con rejilla espacial $4 \times 4$ (408 dims) + `StandardScaler` antes de SVM.
* **¿Por qué el Multimodal da `76.82%` (AUC `0.83`) frente al `97.56%` del paper?**
  1. **Perfiles quiméricos:** Al unir 3 datasets públicos de *personas diferentes*, no hay correlación biológica intra-sujeto entre cara, huella e iris.
  2. **Ruido facial:** *Real and Fake Face* (~60%) aporta ruido que no ayuda en la concatenación directa.
  3. **Descriptores GLCM y ponderación:** El paper agrega descriptores estadísticos GLCM (energía, entropía, contraste, homogeneidad) y ajusta el ensamble; en nuestro `VotingClassifier` 50/50, la baja especificidad del `LinearSVC` (`24.90%`) jala hacia abajo al Random Forest (`78.25%`).
* **Conexión con Tesis (SSI + ZKP en `CONTEXTO_TESIS.md`):**
  * Los *embeddings* optimizados no se guardan en una base de datos central (*honeypot*), sino como **Credenciales Verificables** en la billetera móvil del usuario (*Hyperledger Indy / Aries*). La verificación en borde se realiza en memoria efímera o mediante **Pruebas de Conocimiento Cero (ZKP)** para proteger la privacidad del rasgo biológico.

---

## 🔥 3. Banco de "Preguntas en Curva" del Profesor (y Respuestas Modelo)

Prepárate para estas 12 preguntas difíciles. Si respondes con seguridad y honestidad científica, el profesor quedará impresionado:

### 1. *"¿Por qué en tu código Multimodal el Híbrido (76.82%) saca menos que Random Forest solo (78.25%), y por qué estás lejos del 97.56% del artículo?"*
> **Respuesta:** "Primero, aunque el accuracy puntual de RF es 78.25% frente a 76.82% del híbrido, en **AUC-ROC el híbrido sí es superior (0.83 vs 0.82)**, lo que indica mejor separación probabilística global. Segundo, en el `VotingClassifier` usamos pesos iguales `[1, 1]` y el `LinearSVC` tuvo baja especificidad (`24.90%`), atenuando al RF. Respecto al `97.56%` del artículo, se debe a que nosotros construimos perfiles quiméricos combinando 3 datasets de sujetos independientes (donde Face aporta ~60% por ser detección de *spoofing*), además de que el paper incluye características GLCM adicionales y un acoplamiento secuencial distinto."

### 2. *"¿Por qué usaron algoritmos genéticos (GA) y BFO en lugar de un simple PCA?"*
> **Respuesta:** "PCA es una transformación lineal no supervisada que proyecta los datos hacia direcciones de máxima varianza, pero **no garantiza separabilidad entre clases** y mezcla todas las características originales dificultando saber qué filtro de Gabor sirvió. GA + BFO funcionan como un método *wrapper* supervisado: seleccionan un subconjunto binario exacto de características optimizando directamente la exactitud del SVM más un término de compacidad ($0.90 \cdot \text{Acc} + 0.10 \cdot (1 - k/D)$)."

### 3. *"Veo que en `03_optimization.py` hiciste un `train_test_split` para evaluar el fitness del GA, y luego otro en `04_model_training.py`. ¿No hay fuga de datos (data leakage) hacia tu conjunto de prueba?"*
> **Respuesta:** *(La pregunta más brava de todas — respóndela con madurez científica)*:  
> "Es una observación muy acertada. Efectivamente, en la versión actual `03_optimization.py` selecciona la máscara global de características usando un split interno (`test_size=0.25`) antes de la partición 70/30 de la etapa 4, por lo que existe una fuga indirecta en la selección de atributos (no en el escalado ni en el entrenamiento de pesos, que sí están aislados en `Pipeline`). Para una publicación formal o trabajo futuro inmediato, la corrección es ejecutar GA+BFO **estrictamente dentro del 70% de entrenamiento** (idealmente con validación cruzada interna) antes de tocar el 30% ciego."

### 4. *"¿Por qué usaron `LinearSVC` y no un SVM con kernel RBF (Gaussiano)?"*
> **Respuesta:** "Por dos razones: primero, fidelidad al artículo de Sonal et al. (2025), que prioriza eficiencia computacional con kernel lineal; segundo, escalabilidad. En conjuntos como SOCOFing (12,000 muestras $\times$ cientos de dimensiones), un SVM con kernel RBF tiene complejidad cuadrática/cúbica en memoria y tiempo, mientras que `LinearSVC` escala linealmente y se complementa bien con Random Forest, que ya aporta la capacidad no lineal al ensamble."

### 5. *"¿Cómo logras sacar probabilidades de un SVM si un SVM es un clasificador geométrico de margen máximo?"*
> **Respuesta:** "Un SVM estándar entrega la distancia con signo al hiperplano (`decision_function`). Para convertir esa distancia en una probabilidad calibrada entre 0 y 1 y poder hacer *Soft Voting* con Random Forest, aplicamos `CalibratedClassifierCV` con validación cruzada (`cv=3`), que ajusta una función sigmoidea sobre las salidas del SVM (*Platt scaling*)."

### 6. *"¿Por qué tu primera versión de Gabor dio resultados cercanos al azar y cómo lo arreglaste?"*
> **Respuesta:** "Por dos errores clásicos de implementación: primero, OpenCV por defecto puede truncar valores negativos si no se especifica `cv2.CV_32F`, perdiendo la mitad de la respuesta armónica del filtro; segundo, calcular solo media y varianza globales (24 atributos) destruye la ubicación espacial. Al cambiar a `CV_32F` y dividir la imagen $128 \times 128$ en una rejilla $4 \times 4$ (408 atributos), preservamos dónde ocurren las texturas y el rendimiento subió drásticamente (por ejemplo, Iris llegó a 83.70% con AUC 0.99)."

### 7. *"En el dataset de Iris (MMU) tienen 45 clases y solo 450 imágenes (10 por persona). ¿No es muy poco para entrenar y evaluar?"*
> **Respuesta:** "Sí, con 70/30 quedan apenas 7 imágenes para entrenar y 3 para probar por cada sujeto ($N_{\text{test}}=135$). Por eso usamos partición estratificada (`stratify=y`) para garantizar representación de las 45 clases en ambos conjuntos y reportamos el AUC One-vs-Rest (`0.99`), donde además se observa una diagonal muy limpia en la matriz de confusión."

### 8. *"¿Por qué balancearon SOCOFing a 6,000 y 6,000? ¿No están alterando la distribución real del dataset?"*
> **Respuesta:** "SOCOFing tiene 6,000 huellas reales y 49,270 alteradas (89.14% alteradas). Cuando entrenamos sin balancear, el modelo obtenía ~89% de accuracy prediciendo casi siempre 'alterada', colapsando en la clase minoritaria (lo cual explica por qué en el paper el SVM tenía apenas 17.41% de recall). Al hacer submuestreo balanceado 50/50 junto con `class_weight='balanced'`, obligamos al modelo a aprender la frontera real entre huella genuina y alterada."

### 9. *"¿En qué consiste exactamente la fusión a nivel de características (feature-level) vs fusión a nivel de decisión?"*
> **Respuesta:** "En nuestro sistema hacemos **dos niveles**: primero, *fusión a nivel de características* en `03_optimization.py`, concatenando los vectores optimizados de rostro, huella e iris en un solo vector $[X_{\text{face}}, X_{\text{fp}}, X_{\text{iris}}]$; segundo, *fusión a nivel de decisión/puntuación* en el ensamble `VotingClassifier`, donde promediamos las probabilidades de SVM y Random Forest."

### 10. *"¿Por qué usar `StandardScaler` antes de Random Forest si los árboles de decisión son invariantes a escalas monotónicas?"*
> **Respuesta:** "Correcto, Random Forest por sí solo no necesita `StandardScaler` porque divide por umbrales en cada variable. Lo incluimos en ambos pipelines por uniformidad arquitectónica y para que ambos modelos reciban exactamente la misma representación numérica dentro del `VotingClassifier`, aunque donde es **estrictamente indispensable** es en `LinearSVC` debido a las varianzas cuadráticas."

### 11. *"¿Cómo se relaciona este proyecto de Gabor + SVM-RF con tu propuesta de tesis de SSI y ZKP?"*
> **Respuesta:** "Este proyecto valida la etapa de **extracción y compactación matemática del rasgo biométrico** (de imagen cruda a un vector compacto y discriminante). En la arquitectura de tesis, ese vector optimizado actúa como el *embedding* que se firma en una Credencial Verificable dentro de la billetera móvil del usuario (*Hyperledger Indy/Aries*), eliminando bases de datos centrales y permitiendo verificación en borde con Pruebas de Conocimiento Cero."

### 12. *"¿Qué harías diferente si tuvieras 3 meses más?"*
> **Respuesta:** "Tres cosas concretas: 1) Corregir el split para hacer optimización GA+BFO estrictamente dentro de *Nested Cross-Validation* sin tocar el test; 2) Agregar descriptores GLCM y ajustar pesos del `VotingClassifier` o probar *Stacking*; 3) Evaluar sobre un dataset multimodal genuino (mismos sujetos en las 3 modalidades, no quimérico) o comparar contra *embeddings* profundos (ArcFace/ResNet)."

---

## ✅ Checklist Final Pre-Presentación (13 de Diciembre)
- [ ] `Articulo RP/03-Method.tex` y `04-Experimental.tex` reflejan **exactamente** los resultados de `results/` y el código de `src/`.
- [ ] `Articulo RP/main.tex` compila a PDF sin errores ni referencias `??`.
- [ ] Diapositivas listas (12–13 slides) con figuras reales de `results/` y ejemplos visuales de los 3 datasets.
- [ ] Ensayo completo cronometrado en **12–14 minutos**.
- [ ] Respuestas a las 12 "preguntas en curva" dominadas sin leer apuntes.
