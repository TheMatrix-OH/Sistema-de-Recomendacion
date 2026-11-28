# Proyecto B4: Sistemas de Recomendación mediante Factorización de Matrices
**Asignatura:** Optimización y Heurística (Curso Académico 2026-2027)  
**Grado:** Grado en Ciencia e Ingeniería de Datos  
**Institución:** Universidad de Las Palmas de Gran Canaria (ULPGC)

## 1. Descripción del Proyecto
Un sistema de recomendación puede plantearse como el problema de completar una matriz usuarios × productos de la que solo se conocen unas pocas valoraciones. Se aproxima esa matriz como producto de dos matrices de baja dimensión minimizando el error regularizado, un problema no convexo que se resuelve con métodos como mínimos cuadrados alternados (ALS) o SGD.

Este estudio aborda el problema de completar una matriz dispersa de valoraciones ($\text{usuarios} \times \text{películas}$) aproximándola mediante el producto de dos matrices de factores latentes de baja dimensión ($R \approx P Q^T$). Se plantea como un problema de optimización no convexo que minimiza el error cuadrático regularizado ($L_2$):

$$\min_{P, Q} \sum_{(u, i) \in \mathcal{K}} \left(r_{ui} - p_u q_i^T\right)^2 + \lambda \left(\sum_u \|p_u\|_2^2 + \sum_i \|q_i\|_2^2\right)$$

Donde:
- $P \in \mathbb{R}^{m \times k}$ y $Q \in \mathbb{R}^{n \times k}$: Matrices de factores latentes de usuarios ($m$) y películas ($n$) en dimensión $k$.
- $\mathcal{K}$: Conjunto de pares $(u, i)$ cuyas valoraciones son conocidas en el conjunto de entrenamiento.
- $r_{ui}$: Valoración real otorgada por el usuario $u$ a la película $i$.
- $p_u, q_i \in \mathbb{R}^k$: Vectores de factores latentes del usuario $u$ y de la película $i$ (cuyo producto escalar $p_u q_i^T$ es la nota estimada $\hat{r}_{ui}$).
- $\lambda$: Parámetro de regularización $L_2$ que penaliza la magnitud de los pesos para evitar el sobreajuste.

Se implementan desde cero en **Python** dos métodos de optimización: **Descenso por Gradiente Estocástico (SGD)** y **Mínimos Cuadrados Alternados (ALS)**, comparando su velocidad de convergencia, escalabilidad, calidad de predicción (**RMSE**) y métricas de ranking (**Precision@10** y **NDCG@10**) frente a un modelo de referencia no personalizado (**Baseline**) basado en la media amortiguada de cada película:

$$\bar{r}_i = \frac{\sum_{u \in U_i} r_{ui} + d \cdot \mu}{|U_i| + d}$$

Donde:
- $\bar{r}_i$: Puntuación media amortiguada estimada para la película $i$.
- $U_i$ y $|U_i|$: Conjunto y número total de usuarios que han valorado la película $i$ en entrenamiento.
- $\mu$: Valoración media global de todas las películas del conjunto de entrenamiento ($\mu \approx 3.53$).
- $d$: Factor de amortiguación (*damping* $m = 10$) que suaviza las películas con muy pocas valoraciones hacia la media global.

## 2. Conjunto de Datos y Reproducibilidad
Para garantizar comparaciones justas y reproducibles entre el modelo base y todas las configuraciones evaluadas:
- **Origen de los datos:** Se utiliza el conjunto de datos público **MovieLens 100K**, recopilado por **GroupLens Research** (Universidad de Minnesota) y disponible oficialmente en [https://grouplens.org/datasets/movielens/100k/](https://grouplens.org/datasets/movielens/100k/).
- El dataset consta de $100.000$ valoraciones explícitas (escala de $1$ a $5$ estrellas) realizadas por $943$ usuarios sobre $1.682$ películas (ubicado en `SistemaRecomendacion/src/resources/ml-100k`).
- La partición oficial `u1.base` ($80.000$ valoraciones) se divide en entrenamiento ($72.000$) y validación ($8.000$), reservando `u1.test` ($20.000$ valoraciones) para la evaluación final.
- Se evalúa el impacto de la dimensión latente con $k = [5,10,20]$ y el parámetro de regularización con $\lambda = [0.05, 0.1, 0.5, 1.0, 5.0, 10.0]$.
- Todas las configuraciones utilizan semillas deterministas: la partición de datos y el entrenamiento principal se inicializan con la semilla `42`, y los experimentos de sensibilidad se repiten con las semillas `[21, 42, 123]` para obtener media y desviación típica.

## 3. Instrucciones de Instalación y Ejecución
Para ejecutar los experimentos completos:
1. Descarga el repositorio completo (que ya incluye `ml-100k` en `SistemaRecomendacion/src/resources/ml-100k`, o descárgalo desde la [web oficial de GroupLens](https://grouplens.org/datasets/movielens/100k/) y descomprímelo en dicha ruta).
2. En **Python (PyCharm)**, instala las dependencias necesarias:
   ```bash
   pip install numpy scipy pandas matplotlib
   ```
3. Marca la carpeta `SistemaRecomendacion/src` como **Sources Root** en PyCharm.
4. Ejecuta los siguientes módulos según el experimento que desees reproducir:
   - **`src/main/Main.py`**: Entrena **SGD**, **ALS** y **Baseline** durante 30 épocas, imprime en terminal la comparativa de `Test RMSE`, `Precision@10`, `NDCG@10`, tiempos de ejecución y el Top 5 de películas recomendadas, y genera **`convergence_results.csv`** y **`convergence_plot.png`** en `src/main/results/`.
   - **`src/test/KMain.py`**: Ejecuta el estudio de sensibilidad sobre la dimensión latente $k$ con múltiples semillas, generando **`k_results.csv`**, **`k_summary.csv`** y **`k_plot.png`** en `src/test/results/`.
   - **`src/test/LambdaMain.py`**: Ejecuta el estudio de sensibilidad sobre la regularización $\lambda$, generando **`lambda_results.csv`**, **`lambda_summary.csv`** y **`lambda_plot.png`** en `src/test/results/`.

## 4. Ejemplo de Resultados
<img width="3000" height="1800" alt="convergence_plot" src="https://github.com/user-attachments/assets/df1f7f4d-3d46-4c94-9b13-eb6b5b1d0f04" />
<img width="2700" height="1800" alt="lambda_plot" src="https://github.com/user-attachments/assets/a0d6e8a8-d222-4b16-8a10-b89e217a379a" />
<img width="2700" height="1800" alt="k_plot" src="https://github.com/user-attachments/assets/05ac7336-0f13-4f2a-8409-120847f14ae5" />
<img width="760" height="93" alt="image" src="https://github.com/user-attachments/assets/3e87d370-669f-4725-b84c-eaae817a4a88" />

## 5. Conclusiones
A partir de las gráficas obtenidas y de la evaluación final sobre el conjunto de test, se extraen las siguientes conclusiones:

1. **Convergencia y velocidad de entrenamiento (`convergence_plot.png`):**  
   **ALS** presenta una convergencia inicial muy rápida, reduciendo drásticamente el error entre las épocas 1 y 4 y siendo el mas rapido en terminar, aunque mostrando una mayor brecha entre el error de entrenamiento y el de test lo que supone mayor riesgo de overfitting. Por el contrario, **SGD** desciende de forma más constante a lo largo de las épocas y requiere de mucho más tiempo, pero su error es menor y generaliza mejor.

2. **Efecto del número de factores latentes (`k_plot.png`):**  
   En general, los valores $k$ no afectan mucho en los algoritmos, aun así, ambos algoritmos superan de forma consistente al **Baseline** para todos los valores evaluados ($k \in [5, 10, 20]$) y presentan bigotes de desviación típica muy estrechos entre semillas, lo que confirma su robustez frente a la inicialización aleatoria. Mientras que **SGD** aprovecha el aumento de dimensión latente para reducir ligeramente su error a costa de una mayor desviación tipica, **ALS** alcanza su mejor ajuste en dimensiones bajas y experimenta un ligero aumento del error en test al incrementar $k$ debido al mayor número de parámetros libres en cada subproblema lineal.

3. **Sensibilidad opuesta a la regularización (`lambda_plot.png`):**  
   Se aprecia un evidente cruce de curvas que refleja cómo actúa la penalización $L_2$ en cada algoritmo. En **SGD**, donde $\lambda$ se aplica en cada observación individual, el óptimo se logra en valores bajos, mientras que valores altos provocan un subajuste severo al encoger las matrices $P$ y $Q$ hacia cero. En cambio, en **ALS** la matriz $Q_u^T Q_u$ acumula todas las valoraciones de cada usuario/película, por lo que valores bajos sufren un fuerte sobreajuste y se requieren penalizaciones altas para batir al `Baseline`.


4. **Compromiso entre precisión de nota (RMSE) y calidad de recomendación (Top-10):**  
Los resultados finales en test demuestran que ambos métodos superan al **Baseline** en precision y RMSE, pero destacan en objetivos distintos: **SGD** es superior cuando el objetivo es predecir la calificación exacta de una película, mientras que **ALS** es claramente superior para generar listas de recomendación, ya que su regularización $\lambda = 10.0$ penaliza las películas con pocas valoraciones y prioriza en las primeras posiciones títulos consolidados de alta afinidad para el usuario.
