# Proyecto B4: Sistemas de Recomendación mediante Factorización de Matrices
**Asignatura:** Optimización y Heurística (Curso Académico 2026-2027)  
**Grado:** Grado en Ciencia e Ingeniería de Datos  
**Institución:** Universidad de Las Palmas de Gran Canaria (ULPGC)

## 1. Descripción del Proyecto
Este estudio aborda el problema de completar una matriz dispersa de valoraciones ($\text{usuarios} \times \text{películas}$) aproximándola mediante el producto de dos matrices de factores latentes de baja dimensión ($R \approx P Q^T$). Se plantea como un problema de optimización no convexo que minimiza el error cuadrático regularizado ($L_2$):

$$\min_{P, Q} \sum_{(u, i) \in \mathcal{K}} \left(r_{ui} - p_u q_i^T\right)^2 + \lambda \left(\sum_u \|p_u\|_2^2 + \sum_i \|q_i\|_2^2\right)$$

Donde:
- $P \in \mathbb{R}^{m \times k}$ y $Q \in \mathbb{R}^{n \times k}$: Matrices de factores latentes de usuarios ($m$) y películas ($n$) en dimensión $k$.
- $\mathcal{K}$: Conjunto de pares $(u, i)$ cuyas valoraciones son conocidas en el conjunto de entrenamiento.
- $r_{ui}$: Valoración real otorgada por el usuario $u$ a la película $i$.
- $p_u, q_i \in \mathbb{R}^k$: Vectores de factores latentes del usuario $u$ y de la película $i$ (cuyo producto escalar $p_u q_i^T$ es la nota estimada $\hat{r}_{ui}$).
- $\lambda$: Parámetro de regularización $L_2$ que penaliza la magnitud de los pesos para evitar el sobreajuste.

Se implementan desde cero en **Python** dos métodos de optimización: **Descenso por Gradiente Estocástico (SGD)** y **Mínimos Cuadrados Alternados (ALS)**, comparando su velocidad de convergencia, escalabilidad, calidad de predicción (**RMSE**) y métricas de ranking (**Precision@10** y **NDCG@10**) frente a un modelo de referencia no personalizado (**Baseline**) basado en la media amortiguada de cada película:

$$\bar{r}_i = \frac{\sum_{u \in U_i} r_{ui} + 10 \cdot \mu}{|U_i| + 10}$$

Donde:
- $\bar{r}_i$: Puntuación media amortiguada estimada para la película $i$.
- $U_i$ y $|U_i|$: Conjunto y número total de usuarios que han valorado la película $i$ en entrenamiento.
- $\mu$: Valoración media global de todas las películas del conjunto de entrenamiento ($\mu \approx 3.53$).
- $10$: Factor de amortiguación (*damping* $m = 10$) que suaviza las películas con muy pocas valoraciones hacia la media global.

## 2. Conjunto de Datos y Reproducibilidad
Para garantizar comparaciones justas y reproducibles entre el modelo base y todas las configuraciones evaluadas:
- **Origen de los datos:** Se utiliza el conjunto de datos público **MovieLens 100K**, recopilado por **GroupLens Research** (Universidad de Minnesota) y disponible oficialmente en [https://grouplens.org/datasets/movielens/100k/](https://grouplens.org/datasets/movielens/100k/).
- El dataset consta de $100.000$ valoraciones explícitas (escala de $1$ a $5$ estrellas) realizadas por $943$ usuarios sobre $1.682$ películas (ubicado en `SistemaRecomendacion/src/resources/ml-100k`).
- La partición oficial `u1.base` ($80.000$ valoraciones) se divide en entrenamiento ($72.000$) y validación ($8.000$), reservando `u1.test` ($20.000$ valoraciones) para la evaluación final.
- Se evalúa el impacto de la dimensión latente con $k = [2, 5, 10, 15, 20, 25]$ y el parámetro de regularización con $\lambda = [0.05, 0.1, 0.5, 1.0, 5.0, 10.0]$.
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
   - **`src/test/KMain.py`**: Ejecuta el estudio de sensibilidad sobre la dimensión latente $k$ con múltiples semillas, generando **`experiment_a_results.csv`**, **`experiment_a_summary.csv`** y **`experiment_a_plot.png`** en `src/test/results/`.
   - **`src/test/LambdaMain.py`**: Ejecuta el estudio de sensibilidad sobre la regularización $\lambda$, generando **`lambda_results.csv`**, **`lambda_summary.csv`** y **`lambda_plot.png`** en `src/test/results/`.

## 4. Ejemplo de Resultados

<img width="900" alt="Curva de convergencia por época" src="SistemaRecomendacion/src/main/results/convergence_plot.png" />
<img width="900" alt="Sensibilidad al número de factores latentes k" src="SistemaRecomendacion/src/test/results/experiment_a_plot.png" />
<img width="900" alt="Sensibilidad al parámetro de regularización lambda" src="SistemaRecomendacion/src/test/results/lambda_plot.png" />

## 5. Conclusiones
Los resultados experimentales permiten concluir que ambos métodos de factorización de matrices superan de forma consistente al modelo de referencia (**Baseline**, `Test RMSE = 1.0443`), demostrando el valor de personalizar las recomendaciones mediante factores latentes. **SGD** alcanza la mayor precisión en la predicción de nota exacta (`Test RMSE = 0.9474` con $k=20, \lambda=0.05$) al penalizar la regularización observación a observación, pero requiere más épocas para converger y presenta un mayor tiempo de ejecución en Python (~45 s) debido a su actualización secuencial muestra a muestra.

Por su parte, **ALS** converge en apenas 5–10 épocas con un tiempo de cómputo 3.5 veces menor (~12.7 s) gracias a la resolución vectorizada de sistemas lineales en cada subproblema, y obtiene las mejores métricas de ordenación de recomendaciones (**`Precision@10 = 0.2156`** y **`NDCG@10 = 0.2523`** con $\lambda=10.0$), al penalizar con mayor intensidad películas con pocas valoraciones y priorizar títulos consolidados de alta afinidad.
