# Marco Teórico: Definiciones Formales, Ecuaciones y Referencias

Este documento reúne las definiciones formales, formulaciones matemáticas y referencias bibliográficas de los siete pilares teóricos del proyecto, extraídas de la literatura base del cuaderno (*Sonal et al., 2025*; *Bishop, 2006*; *Duda, Hart & Stork, 2000*; *Fieguth, 2022*; *Jain, Duin & Mao, 2000*), listas para integrarse en el Marco Teórico del artículo científico.

> **Nota de cobertura:** *Sonal et al. (2025)* es el documento base que aborda específicamente los **Filtros de Gabor** y **BFO**; los textos clásicos de *Fieguth (2022)*, *Duda, Hart y Stork (2000)*, *Bishop (2006)* y *Jain et al. (2000)* fundamentan formalmente **SVM**, **Árboles de Decisión**, **Ensambles**, **Random Forest** y **Algoritmos Genéticos**.

---

## 1. Filtros de Gabor (*Gabor Filters*)

Los filtros de Gabor se emplean para la extracción de características debido a su capacidad para analizar simultáneamente la información en el **dominio espacial y frecuencial**. Mediante la convolución de la imagen de entrada con un banco de filtros de Gabor, se identifican patrones texturales discriminativos (como crestas de huellas dactilares, texturas del iris y estructuras faciales) mientras se reducen redundancias.

La operación de convolución de una imagen de entrada $I(p, q)$ con un banco de filtros de Gabor $w(p, q)$ se define como:

$$G_{u,v}(p, q) = I(p, q) * w(p, q)$$

Considerando la acción de filtrado parametrizada por escala $u$ (o frecuencia $k_m$) y orientación ($h_n$), la convolución se calcula separadamente para la parte real e imaginaria:

$$\text{Re}\big(O(p, q)_{m,n}\big) = I(p, q) * \text{Re}\big(w(p, q; k_m, h_n)\big)$$

$$\text{Im}\big(O(p, q)_{m,n}\big) = I(p, q) * \text{Im}\big(w(x, y; k_m, h_n)\big)$$

Finalmente, la magnitud (amplitud) de la respuesta de Gabor combina ambas componentes:

$$O(p, q)_{m,n} = \left[ \Big(\text{Re}\big(O(p, q)_{m,n}\big)\Big)^2 + \Big(\text{Im}\big(O(p, q)_{m,n}\big)\Big)^2 \right]^{1/2}$$

Donde $O(p, q)_{m,n}$ conforma el vector de características multidimensional que encapsula la textura discriminativa de la biometría para alimentar al clasificador.

* **Fuente a citar:** Sonal, Singh & Kant (2025).

---

## 2. Máquinas de Vectores de Soporte (*Support Vector Machines - SVM*)

Las SVM son clasificadores discriminativos basados en la teoría del aprendizaje estadístico (minimización del riesgo estructural). Su objetivo es encontrar el **hiperplano óptimo** que separe dos clases en un espacio de características maximizando el **margen**, definido como la distancia perpendicular entre la frontera de decisión y las muestras de entrenamiento más cercanas, denominadas **vectores de soporte**.

### A. Formulación Lineal y Margen Máximo (*Hard-Margin*)

Dado un modelo lineal $y(\mathbf{x}) = \mathbf{w}^T\phi(\mathbf{x}) + b$ con etiquetas $t_n \in \{-1, 1\}$ (o $z_k = \pm 1$ en la notación de Duda et al.), la distancia de un punto $\mathbf{x}_n$ al hiperplano es $\frac{t_n(\mathbf{w}^T\phi(\mathbf{x}_n) + b)}{\|\mathbf{w}\|}$. Imponiendo la representación canónica $t_n(\mathbf{w}^T\phi(\mathbf{x}_n) + b) \ge 1$, maximizar el margen $\frac{1}{\|\mathbf{w}\|}$ equivale a minimizar $\|\mathbf{w}\|$ (o $\frac{1}{2}\|\mathbf{w}\|^2$):

$$\min_{\mathbf{w}, b} \frac{1}{2}\|\mathbf{w}\|^2 \quad \text{sujeto a:} \quad t_n(\mathbf{w}^T\phi(\mathbf{x}_n) + b) \ge 1, \quad \forall n$$

### B. Margen Suave (*Soft-Margin*) para Clases Solapadas

Cuando las clases no son linealmente separables, se introducen variables de holgura (*slack variables*) $\eta_i \ge 0$ (o $\xi_n \ge 0$) que permiten errores de clasificación penalizados por un parámetro de regularización $C > 0$:

$$\min \frac{1}{2}\|\mathbf{x}\|^2 + C \sum_{i=1}^{N} \eta_i$$

$$\text{sujeto a:} \quad y_i(\mathbf{x} \cdot \mathbf{x}_i + b) \ge 1 - \eta_i, \quad \eta_i \ge 0, \quad \forall i$$

Donde $\mathbf{x}$ denota el vector de pesos, $b$ el sesgo (*bias*), $y_i$ la etiqueta de clase, $\mathbf{x}_i$ el vector de características de entrada y $C$ controla el equilibrio entre maximizar el margen y minimizar el error de clasificación. De forma equivalente, esta función objetivo puede expresarse usando la pérdida bisagra (*Hinge Loss*) $E_{SV}(z) = [1 - z]_+$.

### C. Formulación Dual y Truco del Kernel (*Kernel Trick*)

Mediante multiplicadores de Lagrange $a_n \ge 0$ ($\alpha_n \ge 0$), el problema primal se transforma en su forma dual cuadrática:

$$\tilde{L}(\mathbf{a}) = \sum_{n=1}^{N} a_n - \frac{1}{2} \sum_{n=1}^{N} \sum_{m=1}^{N} a_n a_m t_n t_m k(\mathbf{x}_n, \mathbf{x}_m)$$

$$\text{sujeto a:} \quad 0 \le a_n \le C, \quad \sum_{n=1}^{N} a_n t_n = 0$$

La función de decisión final depende únicamente del subconjunto $S$ de vectores de soporte ($a_n > 0$) y de una función kernel $k(\mathbf{x}, \mathbf{x}') = \phi(\mathbf{x})^T\phi(\mathbf{x}')$, lo que permite operar en espacios de alta dimensión sin calcular $\phi(\mathbf{x})$ explícitamente:

$$D(\mathbf{x}) = \sum_{\mathbf{x}_i \in S} \alpha_i t_i k(\mathbf{x}_i, \mathbf{x}) + b$$

Los kernels principales son:
* **Lineal** (utilizado en Sonal et al. por su eficiencia computacional): $k(\mathbf{x}, \mathbf{x}') = \mathbf{x}^T\mathbf{x}'$.
* **Polinomial:** $k(\mathbf{x}, \mathbf{x}') = (\mathbf{x}^T\mathbf{x}' + c)^d$.
* **RBF / Gaussiano:** $k(\mathbf{x}, \mathbf{x}') = \exp\left(-\frac{\|\mathbf{x} - \mathbf{x}'\|^2}{2\sigma^2}\right)$.

* **Fuentes a citar:** Bishop (2006); Duda, Hart & Stork (2000); Fieguth (2022); Jain, Duin & Mao (2000); Sonal et al. (2025).

---

## 3. Árboles de Decisión (*Decision Trees*)

Los árboles de decisión son modelos no métricos que particionan recursivamente el espacio de características en regiones (cuboides alineados a los ejes en algoritmos como CART) mediante una secuencia jerárquica de pruebas binarias o múltiples desde el nodo raíz hasta los nodos hoja.

En cada nodo $N$, la división óptima se elige maximizando la reducción de la **impureza del nodo**. Las medidas formales de impureza son:

* **Índice de Impureza de Gini** (usado en CART y Random Forest):
  $$G = i(N) = 1 - \sum_{j=1}^{K} P^2(\omega_j)$$
  donde $P(\omega_j)$ es la proporción o probabilidad de la clase $\omega_j$ en el nodo $N$; representa la tasa de error esperada si la etiqueta se asignara aleatoriamente según la distribución de clases del nodo.

* **Impureza de Entropía:**
  $$i(N) = -\sum_{i=1}^{K} P(\omega_i) \log_2 P(\omega_i)$$

* **Impureza de Error de Clasificación:**
  $$i(N) = 1 - \max_j P(\omega_j)$$

Para evitar el sobreajuste (*overfitting*) que ocurre al crecer un árbol hasta hojas puras, se emplea la **poda (*pruning*)** minimizando una función de costo regularizada por el número de hojas $|T|$:

$$C(T) = \sum_{\tau=1}^{|T|} Q_\tau(T) + \lambda |T|$$

donde $Q_\tau(T)$ es la impureza o error residual en la región $\tau$ y $\lambda$ regula la complejidad del árbol.

* **Fuentes a citar:** Duda, Hart & Stork (2000); Bishop (2006); Fieguth (2022).

---

## 4. Bosques Aleatorios (*Random Forest - RF*)

Un Bosque Aleatorio es un método de aprendizaje por ensamble que construye múltiples árboles de decisión independientes durante el entrenamiento y fusiona sus predicciones para reducir el sobreajuste y mejorar la generalización. Su eficacia radica en que los árboles de decisión son clasificadores **inestables** (alta varianza frente a pequeñas perturbaciones de los datos), lo que los hace ideales para técnicas de remuestreo.

El proceso de construcción y clasificación se define formalmente en tres pasos:

1. **Remuestreo (*Bagging*):** A partir del conjunto $\mathcal{D}$, se generan $T$ (o $S$) subconjuntos mediante muestreo aleatorio con reemplazo.
2. **Submuestreo aleatorio de características:** En cada división de nodo, se selecciona aleatoriamente un subconjunto de características sin reemplazo (típicamente $\sqrt{n}$ de $n$ características totales) para evitar que una característica dominante genere árboles idénticos. Cada nodo se divide maximizando la separación de clases mediante el índice de Gini $G = 1 - \sum_{i=1}^N p_i^2$.
3. **Agregación por voto mayoritario:** Para clasificar una nueva instancia, la predicción final $\hat{y}$ es la moda de las salidas de los $T$ árboles individuales:

$$\hat{y} = \text{mode}(y_1, y_2, \dots, y_T)$$

En el marco híbrido, RF complementa a SVM manejando grandes volúmenes de datos, clases desbalanceadas y relaciones no lineales.

* **Fuentes a citar:** Sonal et al. (2025); Fieguth (2022).

---

## 5. Métodos de Ensamble y Combinación de Clasificadores (*Ensembles*)

Los sistemas multiclasificador combinan un conjunto de clasificadores base $\{g_1, \dots, g_S\}$ para superar el rendimiento de cualquier clasificador individual, reduciendo la varianza de la frontera de decisión. Según su arquitectura, se clasifican en **paralelos**, **en cascada (serial)** y **jerárquicos**.

Las estrategias formales principales documentadas en la literatura son:

1. **Votación Mayoritaria (*Voting*):** Asigna la clase $\kappa$ que recibe mayor número de votos entre los clasificadores:
   $$g_{\text{Combined}}(\mathbf{x}) = \arg\max_{\kappa} \sum_{j} \delta\big(\kappa, g_j(\mathbf{x})\big)$$

2. **Bagging (*Bootstrap Aggregation*):** Entrena $M$ copias del modelo sobre conjuntos *bootstrap* independientes y promedia sus salidas (o vota en clasificación):
   $$y_{\text{COM}}(\mathbf{x}) = \frac{1}{M} \sum_{m=1}^{M} y_m(\mathbf{x})$$

3. **Boosting y AdaBoost (*Adaptive Boosting*):** Entrena clasificadores débiles de forma **secuencial**, incrementando los pesos $w_n^{(m)}$ de las muestras mal clasificadas por el modelo anterior para que el siguiente se enfoque en los patrones más difíciles. La decisión final es una votación ponderada:
   $$g_{\text{AdaBoost}}(\mathbf{x}) = \text{sign}\left(\sum_{j=1}^{S} \alpha_j g_j(\mathbf{x})\right), \quad \text{con } \alpha_j = \frac{1}{2}\ln\left(\frac{1 - e_j}{e_j}\right)$$
   donde $e_j$ es el error ponderado del clasificador $g_j$.

4. **Stacking:** Emplea las salidas de $S$ clasificadores base (posiblemente heterogéneos) como entradas para entrenar un meta-clasificador $g_{\text{Stack}}$ que aprende las fortalezas y debilidades de cada modelo base.

5. **Mezcla de Expertos (*Mixture of Experts*):** Utiliza un subsistema de compuerta (*gating subsystem*) que pondera dinámicamente las salidas de $k$ clasificadores expertos locales según la región del espacio de entrada:
   $$P(\mathbf{y}|\mathbf{x}, \Theta^0) = \sum_{r=1}^{k} P(r|\mathbf{x}, \boldsymbol{\eta}^0)\, P(\mathbf{y}|\mathbf{x}, \boldsymbol{\theta}_r^0)$$

* **Fuentes a citar:** Jain, Duin & Mao (2000); Duda, Hart & Stork (2000); Bishop (2006); Fieguth (2022).

---

## 6. Algoritmos Genéticos (*Genetic Algorithms - GA*)

Los Algoritmos Genéticos son métodos de búsqueda estocástica y optimización inspirados en la evolución biológica y la selección natural. Son especialmente útiles para la selección de características en espacios complejos y discontinuos donde el descenso de gradiente no es aplicable.

Cada solución candidata se codifica como una cadena (generalmente binaria) llamada **cromosoma** dentro de una población. En el artículo base, se inicializa una población de $N = 72$ cromosomas y se evalúa su aptitud (*fitness*) mediante la **información mutua** entre las características seleccionadas y la variable de salida.

El ciclo evolutivo aplica tres operadores genéticos principales:

1. **Selección (*Survival of the Fittest*):** Elige a los padres con mayor aptitud (*fitness*) $f_i$. Una formulación probabilística clásica (selección proporcional de Boltzmann) asigna la probabilidad de selección como:
   $$P(i) = \frac{e^{f_i / T}}{E[e^{f_i / T}]}$$
   donde $T$ es un parámetro de control (temperatura) que regula el balance entre exploración inicial y explotación final.
2. **Cruce (*Crossover*):** Combina segmentos de dos cromosomas padres en un punto de corte aleatorio (con probabilidad $P_{co}$) para generar nuevos descendientes.
3. **Mutación (*Mutation*):** Invierte aleatoriamente bits individuales con una probabilidad baja $P_{\text{mut}}$ para mantener la diversidad genética.

En el sistema híbrido multi-biométrico, el GA se encarga de la **búsqueda global ($G_{\text{best}}$)** del subconjunto óptimo de características.

* **Fuentes a citar:** Duda, Hart & Stork (2000); Sonal et al. (2025); Fieguth (2022).

---

## 7. Optimización por Búsqueda Bacteriana (*Bacterial Foraging Optimization - BFO*)

BFO es una metaheurística bioinspirada empleada en conjunto con los Algoritmos Genéticos para optimizar la selección de características. Aunque BFO presenta una convergencia lenta debido a un tamaño de paso fijo durante su etapa de giro (*tumbling stage*), posee una sólida capacidad para **evitar mínimos locales**.

Por esta razón, en el marco híbrido, BFO se encarga de la **explotación local** determinando el mejor valor local ($P_{\text{best}}$), mientras que GA ejecuta la búsqueda global ($G_{\text{best}}$), mitigando así la convergencia lenta de BFO.

Las ecuaciones de actualización de posición y evaluación de aptitud local en BFO se expresan como:

$$h_i(j+1, k, l) = h_i(j, k, l) + C(i) \cdot h_j$$

$$P_{\text{best}} = f\big(h_i(j+1, k, l)\big)$$

Donde $h_i(j+1, k, l)$ representa la nueva posición de la $i$-ésima solución en el paso quimiotáctico $j+1$ (con índices de reproducción $k$ y eliminación-dispersión $l$), $h_j$ es la posición previa, $C(i)$ es el tamaño del paso y $P_{\text{best}}$ es el mejor valor de aptitud local encontrado.

* **Fuente a citar:** Sonal et al. (2025).

---

## Guía Rápida de Referencias Bibliográficas

* **Sonal, A. Singh & C. Kant (2025):** *Optimized hybrid SVM-RF multibiometric framework for enhanced authentication using fingerprint, iris, and face recognition.* (`PeerJ Computer Science`) — Para Filtros de Gabor, arquitectura híbrida SVM-RF, GA con información mutua y BFO.
* **Bishop, C. M. (2006):** *Pattern Recognition and Machine Learning.* Springer — Para formulación primal/dual de SVM, condiciones KKT, funciones kernel, CART, Bagging y AdaBoost.
* **Duda, R. O., Hart, P. E., & Stork, D. G. (2000):** *Pattern Classification.* Wiley — Para discriminantes lineales, SVM, impureza de Gini/entropía en árboles de decisión, ensambles y Algoritmos Genéticos.
* **Fieguth, P. (2022):** *An Introduction to Pattern Recognition and Machine Learning.* Springer — Para SVM (*soft-margin*), árboles de decisión, Random Forest, Stacking y extracción/selección de características.
* **Jain, A. K., Duin, R. P. W., & Mao, J. (2000):** *Statistical Pattern Recognition: A Review.* IEEE TPAMI — Para taxonomía de arquitecturas de combinación de clasificadores y propiedades de SVM.
