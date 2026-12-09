# 🧬 Framework Híbrido SVM-RF para Autenticación Multi-Biométrica

![Python](https://img.shields.io/badge/Python-3.12%2B-blue?logo=python&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-Gabor%20%26%20CLAHE-green?logo=opencv&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-SVM%20%2B%20RF-orange?logo=scikit-learn&logoColor=white)
![PyGAD](https://img.shields.io/badge/Metaheurística-GA%20%2B%20BFO-purple)

Implementación modular en Python de un sistema de **Reconocimiento de Patrones y Autenticación Biométrica Multimodal** (Rostro, Huella Dactilar e Iris), basado en el artículo científico:

> **Sonal, Singh A, Kant C. (2025).** *Optimized hybrid SVM-RF multibiometric framework for enhanced authentication using fingerprint, iris, and face recognition.* PeerJ Computer Science 11:e2699. DOI: [10.7717/peerj-cs.2699](https://doi.org/10.7717/peerj-cs.2699)

El proyecto transforma imágenes biométricas crudas en vectores de textura espacial-frecuencial mediante bancos de **Filtros de Gabor**, selecciona los atributos más discriminantes con una metaheurística híbrida (**Algoritmos Genéticos + Bacterial Foraging Optimization**) y entrena un ensamble **Híbrido SVM-RF** (*Soft Voting*) evaluado tanto de forma unimodal como mediante fusión a nivel de características (*feature-level fusion*).

---

## 🏗️ Arquitectura del Pipeline (5 Etapas)

```mermaid
flowchart LR
    A["1. Imágenes Crudas\n(Face, SOCOFing, MMU Iris)"] --> B["2. Preprocesamiento\nMediana 3x3 + 128x128 + CLAHE"]
    B --> C["3. Extracción Gabor\n12 Kernels CV_32F + Rejilla 4x4\n(408 dims/imagen)"]
    C --> D["4. Optimización GA + BFO\nBalanceo + Selección de Atributos\n+ Fusión Multimodal"]
    D --> E["5. Entrenamiento (70/30)\nStandardScaler + SVM + RF\n+ Hybrid Soft Voting"]
    E --> F["6. Evaluación Científica\nMétricas, Matrices de Confusión\ny Curvas ROC-AUC"]
```

### Desglose Técnico por Módulo ([`src/`](src/))

1. **Preprocesamiento Imagenológico ([`01_image_preprocessing.py`](src/01_image_preprocessing.py))**
   * Conversión a escala de grises.
   * **Filtro de Mediana ($3 \times 3$):** Elimina ruido impulsional (*sal y pimienta*) preservando crestas dactilares y bordes pupilares.
   * **Redimensionamiento:** Estandarización geométrica a $128 \times 128$ píxeles mediante interpolación bilineal (`cv2.INTER_LINEAR`).
   * **Ecualización Adaptativa (CLAHE):** `clipLimit=2.0` y `tileGridSize=(8,8)` para potenciar el contraste local sin sobreexponer regiones homogéneas.

2. **Extracción de Características Gabor Espacial-Frecuencial ([`02_feature_extraction.py`](src/02_feature_extraction.py))**
   * Banco de **12 filtros de Gabor** ($4$ orientaciones $\theta \in \{0^\circ, 45^\circ, 90^\circ, 135^\circ\} \times 3$ longitudes de onda $\lambda$, kernel $31 \times 31$).
   * Convolución en punto flotante **`cv2.CV_32F`** para conservar las respuestas armónicas negativas sin truncamiento.
   * **Preservación espacial:** Se extraen media y varianza globales ($24$ atributos) más media y varianza por cuadrante sobre una **rejilla espacial $4 \times 4$** ($16$ bloques de $32 \times 32$ px $\times 12 \times 2 = 384$ atributos), conformando un vector robusto de **408 dimensiones**.
   * Ejecución paralelizada multinúcleo mediante `ProcessPoolExecutor`.

3. **Optimización Metaheurística Híbrida GA + BFO y Fusión ([`03_optimization.py`](src/03_optimization.py))**
   * **Balanceo y unificación semántica:** Se equilibra *SOCOFing* a $6,000$ huellas reales y $6,000$ alteradas ($50/50$) para evitar el colapso por clase mayoritaria, unificando las etiquetas (`1 = Genuino/Real`, `0 = Alterado/Ataque`).
   * **Algoritmo Genético (`PyGAD`):** Búsqueda global con función de aptitud multiobjetivo escalada (`StandardScaler` + `LinearSVC`):
     $$\text{Fitness}(\mathbf{v}) = 0.90 \cdot \text{Accuracy}(\mathbf{v}) + 0.10 \cdot \left(1 - \frac{k}{D}\right)$$
   * **Refinamiento BFO (*Bacterial Foraging Optimization*):** Fase quimiotáctica local (voltereta y nado sobre el cromosoma ganador) para escapar de óptimos locales.
   * **Fusión Multimodal:** Concatenación $[X_{\text{face}}, X_{\text{fingerprint}}, X_{\text{iris}}]$ generando $N = 2,330$ perfiles ($N_{\text{test}} = 699$, replicando exactamente el tamaño de prueba del artículo).

4. **Entrenamiento Base e Híbrido ([`04_model_training.py`](src/04_model_training.py))**
   * Partición estratificada estricta: **70% Entrenamiento / 30% Prueba ciega**.
   * Estandarización z-score (`StandardScaler`) encapsulada en `Pipeline` para evitar fuga de datos (*data leakage*).
   * Entrenamiento paralelo de tres arquitecturas con `class_weight='balanced'`:
     * **SVM:** `LinearSVC` con calibración sigmoidal (`CalibratedClassifierCV`, `cv=3`).
     * **Random Forest (RF):** `RandomForestClassifier` (`n_estimators=100`, `max_depth=20`).
     * **Híbrido SVM-RF:** `VotingClassifier(voting='soft')` que promedia las probabilidades a posteriori de ambos clasificadores.

5. **Evaluación Científica ([`05_evaluation.py`](src/05_evaluation.py))**
   * Cálculo automatizado de **Accuracy, Precision, Recall, F1-Score, Especificidad, Log-Loss y AUC-ROC**.
   * Generación de matrices de confusión y curvas ROC comparativas en [`results/`](results/).

---

## 📊 Datasets Biométricos

| Modalidad | Dataset Público | Tarea | Muestras Totales | Conjunto Test (30%) |
| :--- | :--- | :--- | :---: | :---: |
| **Rostro (Face)** | [*140k Real and Fake Faces*](https://www.kaggle.com/datasets/xhlulu/140k-real-and-fake-faces?utm_source=chatgpt.com) | Binaria (Real vs. Fake) | 2,041 | 613 |
| **Huella (Fingerprint)** | [*SOCOFing*](https://www.kaggle.com/datasets/ruizgara/socofing?utm_source=chatgpt.com) (balanceado) | Binaria (Real vs. Alterada) | 12,000 | 3,600 |
| **Iris** | [*MMU Iris Database*](https://www.kaggle.com/datasets/naureenmohammad/mmu-iris-dataset?utm_source=chatgpt.com) | Multiclase (45 sujetos) | 450 | 135 |
| **Multimodal** | Fusión Face + Fingerprint + Iris | Binaria (Genuino vs. Impostor) | 2,330 | 699 |

---

## 📈 Comparativa de Resultados: Nuestra Implementación vs. Artículo Original

A continuación se contrastan las métricas obtenidas en el conjunto de prueba ciego ($30\%$) frente a la **Tabla 2** del artículo original (*Sonal et al., 2025*).

### 1. Comparativa Global por Modalidad y Modelo

| Biometría | Modelo | Accuracy (Nuestro vs. Paper) | Precision (Nuestro vs. Paper) | Recall (Nuestro vs. Paper) | F1-Score (Nuestro vs. Paper) | AUC (Nuestro) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **FACE**<br>*(N_test = 613)* | SVM | **57.42%** vs 54.52% | **58.42%** vs 57.20% | 57.42% vs 58.25% | 53.49% vs 57.72% | 0.64 |
| | RF | **59.71%** vs 56.44% | **59.83%** vs 56.87% | 59.71% vs 66.35% | 59.74% vs 61.24% | 0.63 |
| | **HYBRID** | **60.36%** vs 58.92% | **60.22%** vs 59.10% | 60.36% vs 73.27% | 60.04% vs 65.43% | **0.65** |
| **FINGERPRINT**<br>*(N_test = 3600)* | SVM | **76.31%** vs 50.26% | **76.36%** vs 53.12% | **76.31%** vs 17.41% | **76.29%** vs 26.23% | 0.84 |
| | RF | **72.19%** vs 62.21% | **72.28%** vs 64.59% | **72.19%** vs 59.39% | **72.17%** vs 61.88% | 0.79 |
| | **HYBRID** | **76.81%** vs 64.41% | **76.99%** vs 66.12% | **76.81%** vs 62.43% | **76.77%** vs 64.29% | **0.84** |
| **IRIS**<br>*(N_test = 135)* | SVM | **74.07%** vs 55.18% | **75.70%** vs 58.99% | **74.07%** vs 54.11% | **71.32%** vs 56.44% | 0.97 |
| | RF | **75.56%** vs 58.31% | **74.89%** vs 60.88% | **75.56%** vs 62.14% | **72.49%** vs 61.50% | 0.98 |
| | **HYBRID** | **83.70%** vs 60.12% | **86.15%** vs 69.34% | **83.70%** vs 68.80% | **82.03%** vs 69.06% | **0.99** |
| **MULTIMODAL**<br>*(N_test = 699)* | SVM | **70.96%** vs 65.03% | **71.53%** vs 65.31% | **70.96%** vs 68.90% | 65.96% vs 67.06% | 0.75 |
| | RF | **78.25%** vs 65.99% | **78.07%** vs 67.45% | **78.25%** vs 68.42% | **77.05%** vs 67.93% | 0.82 |
| | **HYBRID** | 76.82% vs **97.56%** | 78.45% vs **97.37%** | 76.82% vs **98.12%** | 74.12% vs **97.92%** | **0.83** |

### 2. Métricas Adicionales Obtenidas (Loss y Especificidad)

| Modalidad | Modelo | Log-Loss | Especificidad |
| :--- | :--- | :---: | :---: |
| **FACE** | SVM / RF / HYBRID | 0.68 / 0.67 / **0.67** | 27.08% / **59.38%** / 51.04% |
| **FINGERPRINT** | SVM / RF / HYBRID | **0.51** / 0.55 / **0.51** | **74.11%** / 69.06% / 72.67% |
| **IRIS** | SVM / RF / HYBRID | 2.42 / **1.85** / 2.04 | N/A *(Multiclase 45)* |
| **MULTIMODAL** | SVM / RF / HYBRID | 0.57 / **0.53** / 0.54 | 24.90% / **52.70%** / 40.25% |

---

### 🔍 Análisis Científico de la Comparativa

1. **Superación sistemática en todas las modalidades unimodales:**
   * En **Face**, nuestro modelo híbrido logra **60.36%** frente al **58.92%** del artículo (+1.44%).
   * En **Fingerprint**, tras corregir el desbalance original de SOCOFing, alcanzamos **76.81%** frente al **64.41%** del artículo (**+12.40%**). Incluso nuestro SVM unimodal (76.31%) supera ampliamente al SVM del artículo (50.26%, que sufría un recall de apenas 17.41%).
   * En **Iris** (45 clases), la extracción Gabor por rejilla $4 \times 4$ en `CV_32F` junto con `StandardScaler` elevó el rendimiento a **83.70%** con un **AUC de 0.99**, superando por **+23.58%** al **60.12%** reportado en el artículo.

2. **Modelos Base Multimodales vs. Ensamble Multimodal:**
   * Nuestros clasificadores individuales en el dataset combinado superan a los del artículo: **SVM (70.96% vs 65.03%)** y **Random Forest (78.25% vs 65.99%)**, logrando un **AUC de 0.83** en el modelo híbrido.
   * **¿Por qué existe una brecha en el Híbrido Multimodal (76.82% vs 97.56%)?**
     1. **Perfiles quiméricos vs. sujetos reales correlacionados:** Al combinar tres datasets públicos independientes (*Real/Fake Face*, *SOCOFing* y *MMU Iris*) que pertenecen a personas distintas, no existe correlación intra-sujeto real entre la textura facial, la huella y el iris; además, la señal facial (*spoofing* en `60.36%`) introduce ruido en la concatenación directa.
     2. **Descriptores adicionales y votación:** El artículo original complementa Gabor con matrices de co-ocurrencia (**GLCM**: contraste, correlación, energía, homogeneidad, entropía) y optimiza los pesos/hiperparámetros del ensamble. En nuestra implementación, `VotingClassifier` pondera 50/50 un `LinearSVC` con menor especificidad (24.90%), lo cual atenúa ligeramente la ganancia del Random Forest (78.25%).

---

## 🖼️ Gráficos Generados

Todos los resultados visuales se encuentran en [`results/`](results/):

| Modalidad | Matriz de Confusión | Curva ROC-AUC |
| :--- | :---: | :---: |
| **Face** | [confusion_matrix_face.png](results/confusion_matrix_face.png) | [roc_curve_face.png](results/roc_curve_face.png) |
| **Fingerprint** | [confusion_matrix_fingerprint.png](results/confusion_matrix_fingerprint.png) | [roc_curve_fingerprint.png](results/roc_curve_fingerprint.png) |
| **Iris** | [confusion_matrix_iris.png](results/confusion_matrix_iris.png) | [roc_curve_iris.png](results/roc_curve_iris.png) |
| **Multimodal** | [confusion_matrix_multimodal.png](results/confusion_matrix_multimodal.png) | [roc_curve_multimodal.png](results/roc_curve_multimodal.png) |

---

## 📂 Estructura del Repositorio

```text
Proyecto RP/
├── Articulo RP/                        # Manuscrito científico en LaTeX y figuras compiladas
├── Bibliografia/                       # Artículo base (Sonal et al., 2025) y literatura de apoyo
├── data/
│   ├── 1_raw_images/                   # Datasets originales (Face, SOCOFing, MMU Iris)
│   ├── 2_preprocessed/                 # Imágenes 128x128 normalizadas con Mediana + CLAHE
│   ├── 3_features/                     # Vectores Gabor espacial-frecuenciales (.npy, 408 dims)
│   ├── 4_optimized/                    # Máscaras, matrices GA+BFO y fusión multimodal
│   └── 5_splits/                       # Particiones Test (30%) y modelos entrenados (.joblib)
├── results/                            # Matrices de confusión y curvas ROC-AUC generadas
├── src/
│   ├── 01_image_preprocessing.py       # Etapa 1: Limpieza y estandarización de imágenes
│   ├── 02_feature_extraction.py        # Etapa 2: Banco Gabor (CV_32F + cuadrícula 4x4)
│   ├── 03_optimization.py              # Etapa 3: Balanceo, GA + BFO y Fusión Multimodal
│   ├── 04_model_training.py            # Etapa 4: Pipelines StandardScaler + SVM, RF e Híbrido
│   └── 05_evaluation.py                # Etapa 5: Métricas científicas y gráficos comparativos
├── main.py                             # Orquestador maestro del pipeline completo
├── requirements.txt                    # Dependencias del proyecto
├── CONTEXTO_TESIS.md                   # Proyección arquitectónica hacia SSI + ZKP
└── README.md                           # Documentación y presentación del proyecto
```

---

## ⚙️ Instalación y Ejecución

### 1. Configuración del Entorno Virtual

```bash
uv venv
source .venv/bin/activate
uv pip install -r requirements.txt
```

### 2. Ejecución del Pipeline Completo

El archivo [`main.py`](main.py) coordina las 5 etapas secuencialmente. Para ejecutar todo el flujo desde el preprocesamiento hasta la generación de métricas y gráficos:

```bash
python main.py
```

*(También puedes comentar o descomentar etapas individuales dentro de `main.py` si ya generaste los archivos intermedios en `data/`).*

---

## 🔮 Visión a Futuro: Biometría Descentralizada (SSI + ZKP)

Como línea de continuidad hacia investigación de posgrado (detallada en [`CONTEXTO_TESIS.md`](CONTEXTO_TESIS.md)), los *embeddings* matemáticos extraídos por este framework están concebidos para operar bajo el paradigma de **Identidad Auto-Soberana (SSI)**:

1. **Cero almacenamiento centralizado (*Zero Honeypots*):** El vector de características optimizado no se guarda en servidores centrales, sino que se emite como una **Credencial Verificable** hacia la billetera móvil del usuario (*Hyperledger Indy / Aries*).
2. **Verificación Efímera y ZKP:** La comparación espacial durante la autenticación se ejecuta en memoria volátil en el borde o mediante **Pruebas de Conocimiento Cero (ZKP)**, garantizando la privacidad criptográfica del rasgo biométrico.
