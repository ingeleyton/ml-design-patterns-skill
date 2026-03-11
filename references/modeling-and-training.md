# Modelado y Entrenamiento

Patrones para replantear problemas, diseñar arquitecturas, tratar desbalance, transferir conocimiento y escalar entrenamiento.

## Contenido

- Reframing
- Multilabel
- Ensembles
- Cascade
- Neutral Class
- Rebalancing
- Useful Overfitting
- Checkpoints
- Transfer Learning
- Distribution Strategy
- Hyperparameter Tuning

---

## Reframing

### Qué Es

Técnica de arquitectura que cambia la representación de la salida (label) de un modelo de aprendizaje automático. Consiste en replantear un problema que intuitivamente es de regresión como uno de clasificación, o viceversa. Permite capturar distribuciones de probabilidad completas en lugar de predecir un único valor medio, evita sesgos de negocio introducidos por métricas discretas, o fuerza restricciones matemáticas estrictas en los rangos de predicción.

### Cuándo Usarlo

* SI el target continuo tiene una varianza inusualmente alta, es bimodal, o sigue una distribución de Tweedie (alta concentración de ceros), ENTONCES reformular como una tarea de clasificación (multiclase) para predecir una función de densidad de probabilidad discreta.

* SI el objetivo de clasificación (ej. predecir "clic" en un video) introduce un sesgo de etiqueta (*label bias*) que optimiza un comportamiento indeseado (ej. *clickbait*), ENTONCES reformular como regresión prediciendo una métrica continua de valor real (ej. tiempo de visualización).

* SI la arquitectura de red neuronal produce valores fuera de un rango lógico permitido `[MIN_Y, MAX_Y]`, ENTONCES reformular la capa de salida empleando una activación sigmoide seguida de un reescalado afín.

* SI los datos de entrenamiento son limitados y el problema está estructurado como regresión (heurística de 50x ejemplos por feature), ENTONCES evaluar si la precisión de la clasificación (heurística de 10x ejemplos por feature) es suficiente dadas las restricciones de datos.

### Reglas Arquitectónicas

1. Para Regresión $\rightarrow$ Clasificación: Bucketizar la variable objetivo antes del entrenamiento. El ancho de los buckets controla la precisión de la clasificación; intervalos más estrechos aumentan la precisión pero exigen más datos para evitar el sobreajuste.

2. Para Restricción de Rango: En la penúltima capa del modelo, aplicar una función de activación *Sigmoid* para llevar los valores al rango `[0,1]`, y en la última capa aplicar la transformación `lambda y: (y*(MAX_Y-MIN_Y) + MIN_Y)`.

3. Alternativa sin discretización (*Quantile Regression*): Estimar percentiles condicionales (ej. 10th, 20th, 90th) en lugar de la media para capturar la incertidumbre en problemas de regresión paramétrica.

4. Alternativa combinada (*Multitask Learning*): Diseñar modelos de dos cabezas predictivas (regresión y clasificación) utilizando *Hard Parameter Sharing* (capas ocultas compartidas) para que el gradiente informe a ambas salidas y mejore la generalización.

### Plantilla PySpark

```python
from pyspark.sql import DataFrame
from pyspark.ml import Pipeline, PipelineModel
from pyspark.ml.feature import QuantileDiscretizer
import pyspark.sql.functions as F
from pyspark.sql.types import FloatType

def build_reframe_regression_to_classification(
    df_train: DataFrame,
    continuous_label_col: str,
    num_buckets: int = 5
) -> PipelineModel:
    """
    Reformula una regresión a clasificación discretizando el label continuo.
    Utiliza QuantileDiscretizer para asegurar que los buckets generados
    tengan una distribución balanceada de ejemplos reales.
    """
    discretizer = QuantileDiscretizer(
        numBuckets=num_buckets,
        inputCol=continuous_label_col,
        outputCol=f"{continuous_label_col}_class",
        handleInvalid="skip"
    )

    # Se ajusta sobre el dataset para aprender los límites (splits) exactos
    return discretizer.fit(df_train)

def apply_range_restriction_postprocessing(
    df_predictions: DataFrame,
    raw_prediction_col: str,
    min_y: float,
    max_y: float
) -> DataFrame:
    """
    Aplica una restricción estricta de rango [MIN_Y, MAX_Y] sobre salidas continuas.
    Equivalente distribuido al uso de Sigmoid + Escalado en redes neuronales,
    forzando la salida a mantenerse dentro de los límites físicos/de negocio.
    """
    # Escala usando F.when para emular el clip distribuido sin UDFs
    df_bounded = df_predictions.withColumn(
        f"{raw_prediction_col}_bounded",
        F.when(F.col(raw_prediction_col) < min_y, min_y)
         .when(F.col(raw_prediction_col) > max_y, max_y)
         .otherwise(F.col(raw_prediction_col))
    )
    return df_bounded

def scale_sigmoid_to_range(
    df_predictions: DataFrame,
    sigmoid_prob_col: str,
    min_y: float,
    max_y: float
) -> DataFrame:
    """
    Toma una probabilidad [0,1] generada por un modelo (ej. LogisticRegression)
    y la mapea al espacio continuo [MIN_Y, MAX_Y] según la regla del patrón.
    """
    return df_predictions.withColumn(
        "scaled_regression_output",
        (F.col(sigmoid_prob_col) * (max_y - min_y)) + min_y
    )

```

### Anti-Patrón

* NO modelar problemas de negocio como regresiones de media (RMSE estándar) si la distribución de los datos subyacentes tiene múltiples picos (bimodal) o una varianza masiva; la predicción siempre apuntará a un centro inexistente o impreciso.

* NO cambiar el label a una métrica de clasificación simple (como "hizo clic" o "compró") si esto introduce *label bias* que destruya la calidad del objetivo final (ej. priorizar contenido irrelevante solo por CTR).

* NO permitir capas de salida con activaciones lineales crudas si el valor de negocio tiene una cota estricta conocida (ej. inventario $\ge 0$ o edades físicas).

---

## Multilabel

### Qué Es

Patrón de diseño arquitectónico que permite a un modelo de Machine Learning asignar más de una etiqueta válida a un mismo ejemplo de entrenamiento. A diferencia de la clasificación multiclase tradicional (donde una observación pertenece a una única categoría de entre muchas), este patrón evalúa la probabilidad de pertenencia a cada clase de forma independiente. A nivel matemático, transforma la capa de predicción en un conjunto de $N$ clasificadores binarios paralelos.

### Cuándo Usarlo

* SI un único registro de datos puede poseer simultáneamente múltiples etiquetas válidas (ej. un texto que abarca los temas "Python", "pandas" y "visualización").

* SI existen múltiples etiquetadores humanos que asignan descripciones diferentes pero correctas al mismo registro (ej. "maxi falda" y "falda plisada") y se necesita que el modelo aprenda ambas sin generar colisiones.

* SI el esquema de etiquetas tiene una estructura jerárquica y se decide aplanar el árbol (*flat approach*) prediciendo todas las etiquetas en un solo arreglo de salida.

* SI el algoritmo base solo soporta clasificación binaria pura (ej. SVM o Regresión Logística simple), ENTONCES aplicar este patrón mediante la variante *One-vs-Rest*.

* SI el problema es estrictamente de clasificación binaria (solo dos clases, un solo label por ejemplo), ENTONCES aplicar este patrón utilizando una única salida para evitar redundancia paramétrica.

### Reglas Arquitectónicas

1. **Activación de Salida:** En redes neuronales, utilizar la función de activación `Sigmoid` en la capa final en lugar de Softmax. Esto garantiza que cada valor del arreglo de salida sea un float independiente entre 0 y 1.

2. **Función de Pérdida:** Configurar la arquitectura para minimizar la Entropía Cruzada Binaria (`binary_crossentropy`), ya que el modelo está resolviendo $N$ problemas de clasificación binaria simultáneamente.

3. **Mecanismo de Umbralización (Thresholding):** Al parsear los resultados, evaluar cada probabilidad independientemente contra un umbral (`threshold`) calibrado por clase. Como heurística de inicialización, definir el umbral base como `n_specific_tag / n_total_examples` (frecuencia de la clase en el dataset).

4. **Codificación de Target:** El vector de la variable objetivo (label) debe estar codificado en formato *multi-hot* (ej. arreglo de ceros y unos indicando presencia).

5. **Orquestación Distribuida:** En ecosistemas MLOps basados en clúster (PySpark), orquestar la solución utilizando el enfoque *One-vs-Rest* encapsulando estimadores binarios para paralelizar el entrenamiento de los $N$ modelos.

### Plantilla PySpark

```python
from pyspark.sql import DataFrame
from pyspark.ml import Pipeline, PipelineModel
from pyspark.ml.classification import LogisticRegression, OneVsRest
from pyspark.ml.evaluation import MultilabelClassificationEvaluator
import pyspark.sql.functions as F
from pyspark.sql.types import ArrayType, DoubleType

def build_multilabel_one_vs_rest_pipeline(
    features_col: str = "features",
    label_col: str = "label_index"
) -> Pipeline:
    """
    Construye un pipeline distribuido para clasificación multilabel utilizando
    la estrategia One-vs-Rest. Instancia N clasificadores binarios independientes.
    """
    # 1. Definir el clasificador base binario (ej. Regresión Logística distribuida)
    # Se optimiza nativamente usando Entropía Cruzada Binaria
    lr = LogisticRegression(
        featuresCol=features_col,
        labelCol=label_col,
        maxIter=100,
        tol=1e-4
    )

    # 2. Orquestar el enfoque One-vs-Rest nativo de PySpark
    ovr = OneVsRest(
        classifier=lr,
        featuresCol=features_col,
        labelCol=label_col,
        predictionCol="raw_prediction"
    )

    return Pipeline(stages=[ovr])

def apply_custom_thresholds_for_multilabel(
    df_predictions: DataFrame,
    prob_array_col: str,
    thresholds: list
) -> DataFrame:
    """
    Aplica umbrales personalizados por clase sobre el arreglo de probabilidades
    generado por el modelo. Evita el uso de argmax y permite predicciones múltiples.
    """
    # PySpark UDF tipado para vectorización de thresholds (se asume array de Double)
    # Nota: Justificado al operar lógicas de threshold asimétrico por índice de array.
    @F.udf(returnType=ArrayType(DoubleType()))
    def threshold_logic(prob_array):
        if not prob_array: return []
        # Retorna 1.0 si supera el umbral específico de la clase, sino 0.0
        return [1.0 if prob >= thresh else 0.0 for prob, thresh in zip(prob_array, thresholds)]

    return df_predictions.withColumn(
        "final_multilabel_prediction",
        threshold_logic(F.col(prob_array_col))
    )

```

### Anti-Patrón

* NO utilizar la función de activación `Softmax` en la capa de salida para problemas multilabel; forzará a las probabilidades a sumar 1, destruyendo la evaluación independiente de las clases concurrentes.

* NO extraer la predicción final utilizando funciones tipo `argmax` (índice del valor más alto); esto truncará la salida a una sola clase, ignorando por completo el propósito del patrón.

* NO entrenar el modelo con un dataset donde la co-ocurrencia de etiquetas sea idéntica (ej. si `A` siempre ocurre junto a `B`); el modelo no podrá aprender las características únicas que diferencian a cada etiqueta.

* NO fijar un umbral (threshold) estático en 0.5 o 0.8 para todas las clases indiscriminadamente sin considerar la distribución subyacente de cada etiqueta en el dataset original.

---

## Ensembles

### Qué Es

Meta-algoritmo arquitectónico que combina múltiples modelos de Machine Learning y agrega sus predicciones para reducir el sesgo (underfitting), la varianza (overfitting) o ambos. Se basa en el principio estadístico de que los errores independientes generados por distintos modelos tienden a cancelarse al promediarse ("sabiduría de las multitudes"). Se clasifica en tres topologías primarias: Bagging (paralelo, reduce varianza) , Boosting (secuencial, reduce sesgo) , y Stacking (orquestación jerárquica mediante meta-modelo).

### Cuándo Usarlo

* SI el modelo individual exhibe alta varianza (sobreajuste / overfitting), ENTONCES instanciar arquitecturas de Bagging (ej. Random Forest) para promediar las salidas de submodelos entrenados sobre submuestras aleatorias.

* SI el modelo individual exhibe alto sesgo (subajuste / underfitting), ENTONCES instanciar arquitecturas de Boosting (ej. Gradient Boosting) para forzar al sistema a aprender iterativamente sobre los errores residuales del paso anterior.

* SI se requiere maximizar el poder predictivo combinando arquitecturas heterogéneas (ej. combinando un modelo lineal, un árbol y una red neuronal), ENTONCES aplicar Stacking.

* SI se entrena una red neuronal profunda y se busca el efecto reductor de varianza del Bagging sin el costo de entrenar $k$ modelos independientes, ENTONCES implementar capas de Dropout (apaga neuronas aleatoriamente, simulando un ensamble implícito).

### Reglas Arquitectónicas

1. **Regla de Diversidad (Bagging):** Garantizar que los modelos base cometan errores independientes; si los errores de los submodelos están perfectamente correlacionados, la covarianza anula la reducción de la varianza y el ensamble es inútil.

2. **Regla de Residuos (Boosting):** Configurar el optimizador iterativo de manera que el estimador $f_{i+1}$ no aprenda la etiqueta original, sino que aproxime el error residual $\Delta_i$ del estimador anterior.

3. **Regla de Stacking:** Entrenar los $k$ modelos base a convergencia completa sobre los datos de entrenamiento. Congelar sus pesos y utilizar sus salidas (predicciones) como características (features) de entrada para entrenar un meta-modelo secundario.

4. **Regla de Evaluación de Costos:** Antes de desplegar un ensamble a producción, evaluar obligatoriamente si la ganancia marginal en precisión justifica el incremento en latencia, uso de recursos y complejidad de inferencia frente a un modelo individual simple.

### Plantilla PySpark

```python
from pyspark.sql import DataFrame
from pyspark.ml import Pipeline, PipelineModel
from pyspark.ml.feature import VectorAssembler
from pyspark.ml.regression import RandomForestRegressor, GBTRegressor, LinearRegression

def build_pyspark_stacking_ensemble(
    df_train: DataFrame,
    features_col: str,
    label_col: str
) -> dict:
    """
    Orquesta un patrón Stacking distribuido en PySpark.
    Dado que PySpark ofrece Bagging (RandomForest) y Boosting (GBT) nativamente,
    esta plantilla enseña cómo acoplar modelos heterogéneos en un meta-ensamble.

    """

    # 1. Definir los K modelos base (Learners nivel 0) con diferentes sesgos inductivos
    rf = RandomForestRegressor(featuresCol=features_col, labelCol=label_col, predictionCol="pred_rf", numTrees=50)
    gbt = GBTRegressor(featuresCol=features_col, labelCol=label_col, predictionCol="pred_gbt", maxIter=20)

    # 2. Entrenar a convergencia los modelos base en el dataset original
    rf_model = rf.fit(df_train)
    gbt_model = gbt.fit(df_train)

    # 3. Generar predicciones (OOF - Out of Fold idealmente, pero simplificado aquí)
    # Estas predicciones serán las features del meta-modelo
    df_meta_train = rf_model.transform(df_train)
    df_meta_train = gbt_model.transform(df_meta_train)

    # 4. Ensamblar las predicciones base en un único vector de meta-características
    assembler = VectorAssembler(
        inputCols=["pred_rf", "pred_gbt"],
        outputCol="meta_features"
    )
    df_meta_assembled = assembler.transform(df_meta_train)

    # 5. Entrenar el meta-modelo secundario (Learner nivel 1)
    # Un modelo lineal simple funciona bien para aprender la combinación óptima (promedio ponderado)
    meta_lr = LinearRegression(featuresCol="meta_features", labelCol=label_col, predictionCol="final_prediction")
    meta_model = meta_lr.fit(df_meta_assembled)

    return {
        "base_models": [rf_model, gbt_model],
        "meta_assembler": assembler,
        "meta_model": meta_model
    }

def apply_stacking_inference(
    df_test: DataFrame,
    ensemble_artifacts: dict
) -> DataFrame:
    """
    Ejecuta la inferencia distribuida forzando el paso por los modelos base y luego el meta-modelo.
    """
    df_scoring = df_test
    # Congelar propagación y solo transformar
    for base_model in ensemble_artifacts["base_models"]:
        df_scoring = base_model.transform(df_scoring)

    df_scoring = ensemble_artifacts["meta_assembler"].transform(df_scoring)
    return ensemble_artifacts["meta_model"].transform(df_scoring)

```

### Anti-Patrón

* NO aplicar técnicas de Bagging a clasificadores muy estables (como SVMs lineales o Naive Bayes) o modelos con errores altamente correlacionados; la varianza no disminuirá y solo se incrementará el costo de cómputo inútilmente.

* NO utilizar Boosting para resolver problemas de alta varianza (sobreajuste), ya que el Boosting incrementa la capacidad del modelo secuencialmente (aprende más sobre el ruido) y agravará el sobreajuste.

* NO desplegar arquitecturas de Ensembles masivos en dominios que exijan estricta explicabilidad local (interpretability) o cumplimiento normativo sobre el árbol de decisiones, ya que el agregado destruye la transparencia de las reglas individuales.

* NO entrenar arquitecturas de Dropout evaluando la pérdida sobre múltiples epochs continuos sin percatarse de que los submodelos resultantes comparten parámetros (weights) y no son totalmente independientes como en el Bagging puro.

---

## Cascade

### Qué Es

Arquitectura de diseño que fragmenta un problema complejo de Machine Learning en una secuencia o árbol de modelos distribuidos. La salida (predicción) de un modelo inicial (*upstream*) actúa como entrada o mecanismo de enrutamiento condicional para uno o varios modelos secundarios (*downstream*). Resuelve la degradación de rendimiento que ocurre al forzar a un solo modelo a aprender simultáneamente comportamientos mayoritarios y casos extremos raros pero críticos.

### Cuándo Usarlo

* SI el problema presenta comportamientos altamente divergentes (casos típicos vs. inusuales/extremos) y optimizar para la minoría destruye la precisión de la mayoría (ej. devoluciones de minoristas vs. mayoristas).
* SI la toma de decisiones de negocio exige consistencia interna estricta en pasos secuenciales (ej. Modelo 1: predecir si es comprador comparativo $\rightarrow$ Modelo 2: calcular descuento óptimo).
* SI el *pipeline* depende de la salida de un modelo frágil pre-entrenado (como OCR, detección de objetos o embeddings generativos) cuyas predicciones deben alimentar a un modelo predictivo estructurado downstream.
* SI el problema de regresión está dominado por un valor base abrumador (ej. 99% de ceros en predicción de lluvia), ENTONCES usar cascada: Clasificador (¿llueve?) $\rightarrow$ Regresor (¿cuánto?).

### Reglas Arquitectónicas

1. **Propagación del Error (Regla de Oro):** Entrenar obligatoriamente los modelos secundarios (*downstream*) utilizando las predicciones generadas por el modelo principal (*upstream*), NUNCA sobre las particiones basadas en etiquetas reales (*ground-truth*). El modelo secundario debe aprender a lidiar con los falsos positivos/negativos del primer modelo.
2. **Orquestación Acoplada:** Diseñar la cascada dentro de un grafo acíclico dirigido (DAG) de entrenamiento formal (ej. MLflow, Kubeflow o flujos Spark estructurados), garantizando que todo el linaje se retrene en conjunto.
3. **Retrenamiento en Cascada:** SI el modelo *upstream* se actualiza, modifica o cambia de arquitectura, ENTONCES disparar el retrenamiento automático de todos los modelos *downstream*, ya que la distribución de errores de entrada habrá mutado.
4. **Fusión de Inferencias:** En tiempo de predicción (*serving*), ejecutar el modelo enrutador y utilizar su salida para condicionar el cálculo lógico del resultado final, optimizando el cómputo para no ejecutar modelos innecesarios.

### Plantilla PySpark

```python
from pyspark.sql import DataFrame
from pyspark.ml.classification import LogisticRegression, LogisticRegressionModel
from pyspark.ml.regression import LinearRegression, LinearRegressionModel
import pyspark.sql.functions as F

def train_cascade_architecture(
    df_train: DataFrame,
    routing_features_col: str,
    routing_label_col: str,
    specialist_features_col: str,
    specialist_target_col: str
) -> dict:
    """
    Entrena una arquitectura Cascade en PySpark garantizando la propagación del error.
    El regresor downstream se entrena sobre los falsos positivos/verdaderos positivos
    del clasificador upstream, emulando el entorno real de producción.
    """
    # 1. Entrenar el modelo Upstream (Enrutador / Clasificador de comportamiento inusual)
    router_lr = LogisticRegression(
        featuresCol=routing_features_col,
        labelCol=routing_label_col,
        predictionCol="router_prediction"
    )
    router_model = router_lr.fit(df_train)

    # 2. Generar predicciones sobre el dataset de entrenamiento (Propagación de Error)
    # df_with_preds contiene tanto aciertos como errores del modelo router
    df_with_preds = router_model.transform(df_train)

    # 3. Filtrar usando la PREDICCIÓN (router_prediction), NO el label real (routing_label_col)
    # Condición 1.0 = Comportamiento Extremo/Raro, Condición 0.0 = Comportamiento Típico
    df_train_extreme = df_with_preds.filter(F.col("router_prediction") == 1.0)
    df_train_typical = df_with_preds.filter(F.col("router_prediction") == 0.0)

    # 4. Entrenar modelos especialistas (Downstream) sobre sus respectivos datasets sesgados
    extreme_regressor = LinearRegression(
        featuresCol=specialist_features_col,
        labelCol=specialist_target_col,
        predictionCol="extreme_prediction"
    ).fit(df_train_extreme)

    typical_regressor = LinearRegression(
        featuresCol=specialist_features_col,
        labelCol=specialist_target_col,
        predictionCol="typical_prediction"
    ).fit(df_train_typical)

    return {
        "router_model": router_model,
        "specialist_extreme": extreme_regressor,
        "specialist_typical": typical_regressor
    }

def apply_cascade_inference(
    df_test: DataFrame,
    cascade_artifacts: dict
) -> DataFrame:
    """
    Ejecuta la inferencia distribuida. Genera predicciones de ambos especialistas
    y selecciona el resultado final condicionado por la salida del router.
    """
    # 1. Ejecutar enrutador
    df_routed = cascade_artifacts["router_model"].transform(df_test)

    # 2. Ejecutar ambos especialistas (en Spark esto es lazy computation,
    # se optimizará en el plan físico, pero asegura el esquema de columnas)
    df_extreme = cascade_artifacts["specialist_extreme"].transform(df_routed)
    df_final_preds = cascade_artifacts["specialist_typical"].transform(df_extreme)

    # 3. Consolidar salida basada en la decisión del router
    return df_final_preds.withColumn(
        "final_cascade_prediction",
        F.when(
            F.col("router_prediction") == 1.0,
            F.col("extreme_prediction")
        ).otherwise(F.col("typical_prediction"))
    )

```

### Anti-Patrón

* NO entrenar los modelos downstream fragmentando el dataset con las etiquetas reales (ground-truth). Si el enrutador upstream tiene un 80% de precisión, el especialista downstream colapsará en producción al enfrentarse al 20% de tráfico mal enrutado que jamás vio en entrenamiento.
* NO aplicar el patrón Cascade si la condición de enrutamiento es determinista o un dato estático conocido de antemano (ej. si el cliente es premium o estándar en la base de datos). En su lugar, incorporar el dato como feature categórica en un modelo único.
* NO utilizar este patrón para problemas triviales donde un solo modelo escalable con features cruzadas o embebidas (*Feature Cross*) podría mapear la complejidad; el Cascade multiplica la latencia de inferencia y la complejidad operacional.

---

## Neutral Class

### Qué Es

Técnica de reestructuración de la variable objetivo (label) que transforma una clasificación binaria en una clasificación multiclase (típicamente de tres clases) mediante la introducción explícita de una categoría "neutral" . Permite al modelo absorber la incertidumbre sistemática, el ruido de etiquetado o las discrepancias entre expertos, evitando que el algoritmo degrade su capacidad predictiva global al intentar aprender fronteras de decisión completamente arbitrarias.

### Cuándo Usarlo

* SI múltiples expertos o etiquetadores humanos discrepan en la clasificación de una observación (ej. decisiones médicas divididas o revisiones subjetivas), ENTONCES asignar ese registro a la clase neutral en lugar de forzar un voto mayoritario ruidoso.
* SI se procesan datos con puntuaciones continuas subjetivas (ej. encuestas 1-10, Apgar score) donde los extremos son evidentes pero los valores centrales son marginales, ENTONCES agrupar el segmento central en una clase neutral.
* SI se reformula un problema de regresión volátil a clasificación (ej. predecir si una acción subirá o bajará) para automatizar decisiones, ENTONCES asignar las variaciones insignificantes (ej. $\pm 1\%$) a la clase neutral para evitar operar sobre ruido de mercado.
* SI descartar las filas ambiguas o marginales causa pérdida de información crítica de co-ocurrencia necesaria para entrenar otras capas de la arquitectura (como capas de Embeddings pre-entrenadas).

### Reglas Arquitectónicas

1. **Mutación de Label (Feature Engineering):** Antes de la vectorización, mapear lógicamente la columna objetivo para separar los extremos claros (ej. clase 0 y clase 2) y agrupar el ruido o ambigüedad en el centro (clase 1).
2. **Configuración del Estimador:** El algoritmo downstream debe configurarse para soportar clasificación multinomial (no binaria). En PySpark, si se usa `LogisticRegression`, definir explícitamente `family="multinomial"`.
3. **Preservación del Contexto:** Nunca eliminar los registros ambiguos del pipeline de ingestión. Deben fluir a través del grafo de ejecución para que los metadatos y features categóricas asociadas sigan aportando frecuencias estadísticas al resto de variables.
4. **Manejo de Alternativas de Umbral (Soft Labels):** Si el problema exige mantenerse binario por restricciones de negocio, usar pesos por muestra (`weightCol`) proporcionales al nivel de acuerdo humano para penalizar menos los errores en casos ambiguos. Sin embargo, la priorización arquitectónica siempre es crear la tercera clase.

### Plantilla PySpark

```python
from pyspark.sql import DataFrame
from pyspark.ml import Pipeline, PipelineModel
from pyspark.ml.classification import LogisticRegression, RandomForestClassifier
from pyspark.ml.feature import VectorAssembler
import pyspark.sql.functions as F

def apply_neutral_class_mapping(
    df: DataFrame,
    score_col: str,
    lower_threshold: float,
    upper_threshold: float,
    output_label_col: str = "label_multiclass"
) -> DataFrame:
    """
    Transforma un score continuo/subjetivo o una variable ruidosa en una
    clasificación de 3 clases (0: Negativo, 1: Neutral, 2: Positivo) de forma distribuida.
    """
    return df.withColumn(
        output_label_col,
        F.when(F.col(score_col) >= upper_threshold, 2.0) # Extremo Claro Positivo
         .when(F.col(score_col) <= lower_threshold, 0.0) # Extremo Claro Negativo
         .otherwise(1.0) # Zona Marginal / Clase Neutral
    )

def train_multinomial_neutral_classifier(
    df_train: DataFrame,
    features_col: str,
    label_col: str
) -> PipelineModel:
    """
    Construye y entrena un pipeline de clasificación preparado para manejar
    la clase neutral, utilizando regresión logística multinomial.
    """

    # Configuración explícita para clasificación multinomial (>2 clases)
    lr_multinomial = LogisticRegression(
        featuresCol=features_col,
        labelCol=label_col,
        predictionCol="prediction",
        probabilityCol="probability",
        family="multinomial", # Obligatorio para forzar el comportamiento multiclase nativo
        maxIter=100,
        regParam=0.1
    )

    pipeline = Pipeline(stages=[lr_multinomial])
    return pipeline.fit(df_train)

# -------------------------------------------------------------------------
# Alternativa MLOps: Manejo por pesos (Sample Weights) sin clase neutral
# Útil solo cuando las capas de serving exigen una salida estrictamente binaria.
# -------------------------------------------------------------------------
def map_human_agreement_to_weights(
    df: DataFrame,
    votes_positive_col: str,
    total_votes_col: str,
    weight_col_name: str = "sample_weight"
) -> DataFrame:
    """
    Asigna un peso al registro basado en la confianza (acuerdo humano).
    Si la votación está dividida (ej. 3 vs 2), el peso disminuye,
    reduciendo la penalización al modelo si se equivoca en ese registro ruidoso.
    """
    return df.withColumn(
        weight_col_name,
        # Calculamos la proporción de votos hacia la mayoría para medir el 'acuerdo'
        F.abs((F.col(votes_positive_col) / F.col(total_votes_col)) - 0.5) * 2.0
    )

```

### Anti-Patrón

* NO forzar un punto de corte estricto (threshold) en medio de una distribución de datos subjetivos o marginales para obligar al modelo a predecir "Sí/No"; el modelo fracasará intentando aprender reglas deterministas sobre ruido puro.
* NO eliminar del dataset (Drop) las filas donde existe desacuerdo humano si el pipeline incluye extracción de *embeddings* o cruces de características de alta dimensionalidad. Borrar estas filas elimina información valiosa de co-ocurrencia para las features independientes.
* NO intentar corregir la falta de precisión global en un dataset ruidoso añadiendo capas profundas (Deep Learning) o sobre-parametrizando; esto memorizará el ruido (overfitting) en lugar de abstraer el desacuerdo en la capa de negocio.
* NO enmascarar la falta de confianza real del modelo detrás de predicciones binarias con probabilidades cercanas al 0.5; una predicción explícita de "Clase Neutral" es operativamente más accionable y segura en sistemas críticos (como medicina o finanzas).

---

## Rebalancing

### Qué Es

Patrón de diseño a nivel de datos y de modelo que proporciona estrategias de mitigación para conjuntos de datos con clases inherentemente desbalanceadas. Modifica la distribución de los datos de entrenamiento (mediante submuestreo) o la función de costo del algoritmo (mediante pesos de clase o ajuste del sesgo inicial) para evitar que el modelo asuma falsamente que predecir siempre la clase mayoritaria es la política óptima.

### Cuándo Usarlo

* SI el conjunto de datos contiene una clase minoritaria crítica que representa una fracción minúscula del total (ej. fraudes, defectos de fábrica, enfermedades raras).
* SI la recolección de nuevos datos físicos para engrosar la clase minoritaria es imposible o prohibitivamente costosa.
* SI el modelo exhibe una métrica de precisión (*Accuracy*) superior al 95%, pero la matriz de confusión revela que la precisión y exhaustividad (*Recall*) de la clase minoritaria son cercanas a cero.
* SI se aborda un problema de regresión donde el interés de negocio radica en capturar valores atípicos (outliers) extremos, ENTONCES reformular a clasificación y aplicar este patrón.

### Reglas Arquitectónicas

1. **Sustitución de Métricas:** Sustituir siempre la precisión global (*Accuracy*) por *Precision*, *Recall*, *F-measure* (F1-Score) o el área bajo la curva Precision-Recall (PR AUC) como métricas de optimización y evaluación.
2. **Preservación del Test Set:** Aplicar técnicas de rebalanceo **únicamente** sobre la partición de entrenamiento. El conjunto de prueba (Test Set) y validación deben mantener la distribución desbalanceada real del mundo real para evitar métricas operativas engañosas.
3. **Ponderación de Clases (Class Weights):** Cuando el submuestreo descarta demasiada información valiosa, calcular y asignar dinámicamente pesos matemáticos a cada clase (`weightCol`) proporcionales a la inversa de su frecuencia, forzando al optimizador a penalizar drásticamente los errores en la clase minoritaria.
4. **Calibración del Sesgo (Output Bias):** Para arquitecturas de Deep Learning, inicializar el sesgo de la última capa con `log(num_minority_examples / num_majority_examples)` en lugar de 0.
5. **Estrategia Distribuida:** En ecosistemas de Big Data, priorizar el *Downsampling* (vía `sampleBy`) sobre el *Upsampling* sintético (como SMOTE), ya que este último requiere computar distancias K-NN que destruyen el paralelismo y saturan el clúster.

### Plantilla PySpark

```python
from pyspark.sql import DataFrame
from pyspark.ml import Pipeline, PipelineModel
from pyspark.ml.classification import LogisticRegression
import pyspark.sql.functions as F

def apply_distributed_downsampling(
    df_train: DataFrame,
    label_col: str,
    majority_class_val: float,
    minority_class_val: float,
    desired_minority_fraction: float = 0.5
) -> DataFrame:
    """
    Aplica submuestreo (downsampling) distribuido sobre la clase mayoritaria
    utilizando el método nativo sampleBy para no saturar el driver de Spark.
    """
    # Contar ocurrencias exactas
    counts = df_train.groupBy(label_col).count().collect()
    count_dict = {row[label_col]: row['count'] for row in counts}

    minority_count = count_dict.get(minority_class_val, 0)
    majority_count = count_dict.get(majority_class_val, 0)

    if minority_count == 0 or majority_count == 0:
        return df_train # Falla de seguridad si no hay clases

    # Calcular la fracción necesaria de la clase mayoritaria para alcanzar el balance deseado
    # Ecuación: minority_count / (minority_count + (majority_count * fraction)) = desired_minority_fraction
    target_majority_count = minority_count * (1.0 - desired_minority_fraction) / desired_minority_fraction
    sampling_fraction = min(1.0, target_majority_count / majority_count)

    # Crear diccionario de fracciones para sampleBy
    fractions = {
        minority_class_val: 1.0, # Mantener 100% de la clase minoritaria
        majority_class_val: float(sampling_fraction)
    }

    # Aplicar muestreo distribuido sin reemplazo
    return df_train.sampleBy(label_col, fractions, seed=42)

def append_class_weights(df_train: DataFrame, label_col: str, weight_col: str = "class_weight") -> DataFrame:
    """
    Calcula dinámicamente pesos asimétricos por clase y los anexa como una nueva columna.
    El peso es inversamente proporcional a la frecuencia de la clase.
    """
    # 1. Calcular total y frecuencias por clase de forma distribuida
    total_count = df_train.count()
    class_counts = df_train.groupBy(label_col).count()

    # 2. Calcular peso: (Total / (Num_Clases * Count_Clase))
    num_classes = class_counts.count()

    df_weights = class_counts.withColumn(
        weight_col,
        F.lit(total_count) / (F.lit(num_classes) * F.col("count"))
    ).drop("count")

    # 3. Propagar la columna de peso al DataFrame original vía broadcast join
    return df_train.join(F.broadcast(df_weights), on=label_col, how="left")

def train_weighted_classifier(
    df_weighted_train: DataFrame,
    features_col: str,
    label_col: str,
    weight_col: str
) -> PipelineModel:
    """
    Instancia y entrena un clasificador binario forzándolo a utilizar
    la columna de pesos (weightCol) en su función de optimización de pérdida.
    """
    lr = LogisticRegression(
        featuresCol=features_col,
        labelCol=label_col,
        weightCol=weight_col, # Inyección crítica para el patrón Rebalancing
        predictionCol="prediction"
    )

    return Pipeline(stages=[lr]).fit(df_weighted_train)

```

### Anti-Patrón

* NO utilizar la precisión global (*Accuracy*) ni la curva *ROC AUC* para validar el modelo; se premiará al algoritmo por colapsar y predecir ciegamente la clase dominante.
* NO balancear (submuestrear o sobremuestrear) las particiones de los datos destinadas a Validación o *Testing*. Las métricas operativas deben reflejar el rendimiento frente al desbalance real del negocio.
* NO utilizar algoritmos de over-sampling sintético (como SMOTE) procesados como Python UDFs iterativos o conversiones a Pandas en entornos de Big Data; provocará bloqueos de memoria (*OOM*) y anulará la capacidad de escalado.
* NO inicializar el sesgo (*bias*) de las redes neuronales en `0` al entrenar con datasets severamente desbalanceados sin aplicar *class weights*; causará un periodo prolongado de estancamiento en el descenso del gradiente.

---

## Useful Overfitting

### Qué Es

Patrón de diseño de entrenamiento contraintuitivo que consiste en omitir deliberadamente los mecanismos de regularización (como el abandono/dropout, particiones de validación o detención temprana) para forzar al modelo a memorizar los datos de entrada . Convierte al modelo en un aproximador funcional ultrarrápido o en una tabla de búsqueda distribuida (*lookup table*). Es matemáticamente válido solo en entornos carentes de ruido estocástico o como herramienta estricta de depuración (*debugging*) arquitectónica.

### Cuándo Usarlo

* SI se está emulando un sistema físico, ecuación diferencial (PDE) o sistema dinámico determinista donde los métodos numéricos clásicos son demasiado lentos para inferencia en producción y se dispone del dominio tabulado.
* SI el cálculo de una etiqueta (Label) se basa en una función UDF (User Defined Function) extremadamente costosa en tiempo de cómputo, ENTONCES pre-calcular todas las combinaciones posibles y entrenar un modelo sobreajustado para usarlo como caché o aproximador rápido.
* SI se desarrolla un nuevo pipeline de entrenamiento complejo y se requiere verificar la integridad del código (Sanity Check); ENTONCES intentar sobreajustar un micro-lote de datos para confirmar que la arquitectura es capaz de aprender.
* SI se aplica destilación de conocimiento (*Knowledge Distillation*), ENTONCES forzar a un modelo estudiante (pequeño) a sobreajustar las distribuciones de probabilidad generadas por el modelo maestro (grande).

### Reglas Arquitectónicas

1. **Entrenamiento sin Particiones:** Si el espacio de estados está completamente tabulado, utilizar el 100% de los datos para la fase de entrenamiento (`.fit()`). No retener particiones de validación o *test*, ya que no existe el concepto de "datos no vistos".
2. **Desactivación de Estocasticidad:** En algoritmos basados en árboles (ej. Random Forest), desactivar el *bagging* (usar `subsamplingRate=1.0`), no aplicar selección aleatoria de características (`featureSubsetStrategy="all"`) y permitir una profundidad masiva para garantizar hojas puras.
3. **Depuración por Micro-Lotes (Sanity Check):** Antes de lanzar un *job* masivo en el clúster, aislar un fragmento diminuto de datos (ej. 10 filas), iterarlo y confirmar que la función de pérdida converge exactamente a cero. Si no lo hace, existe un error de código subyacente.

### Plantilla PySpark

```python
from pyspark.sql import DataFrame
from pyspark.ml import Pipeline, PipelineModel
from pyspark.ml.regression import RandomForestRegressor
import pyspark.sql.functions as F

# -------------------------------------------------------------------------
# CASO 1: Aproximador Ultrarrápido para UDFs Costosas o Sistemas Físicos
# -------------------------------------------------------------------------
def train_deterministic_approximator(
    df_full_domain: DataFrame,
    features_col: str,
    target_col: str
) -> PipelineModel:
    """
    Entrena un modelo configurado explícitamente para memorizar/sobreajustar.
    Útil cuando df_full_domain contiene un mapeo exacto (sin ruido)
    de entradas a salidas calculadas por un simulador físico o UDF lenta.
    """
    # Configuramos Random Forest para anular la aleatoriedad y generalización,
    # convirtiéndolo en un gran árbol de búsqueda determinista.
    memorizer_rf = RandomForestRegressor(
        featuresCol=features_col,
        labelCol=target_col,
        numTrees=5,               # Pocos árboles, no buscamos consenso sino memorización
        maxDepth=30,              # Profundidad extrema para forzar el sobreajuste
        subsamplingRate=1.0,      # Usar el 100% de los datos en cada árbol (sin bagging)
        featureSubsetStrategy="all", # Usar todas las features en cada split
        minInstancesPerNode=1     # Permitir que las hojas contengan 1 solo ejemplo (memorización pura)
    )

    pipeline = Pipeline(stages=[memorizer_rf])

    # Se entrena sobre todo el dominio, sin validación cruzada ni particiones
    return pipeline.fit(df_full_domain)

# -------------------------------------------------------------------------
# CASO 2: Depuración de Código mediante Overfitting (Sanity Check MLOps)
# -------------------------------------------------------------------------
def sanity_check_pipeline_overfit(df_train: DataFrame, untrained_pipeline: Pipeline) -> PipelineModel:
    """
    Técnica de depuración de MLOps: toma un micro-lote de datos y fuerza
    el sobreajuste. Si el modelo resultante no puede predecir perfectamente
    este lote, la arquitectura o la función de pérdida tienen un defecto lógico.
    """
    # 1. Aislar un micro-lote determinista y forzar su retención en memoria
    df_micro_batch = df_train.limit(10).cache()

    # Materializar el caché
    df_micro_batch.count()

    # 2. Entrenar el pipeline completo solo sobre estos 10 registros
    # Se espera que el modelo alcance un error ~0
    fitted_sanity_model = untrained_pipeline.fit(df_micro_batch)

    # 3. (Uso interno): Evaluar predicciones vs labels en df_micro_batch
    # para confirmar que RMSE == 0.0 antes de pasar a producción.

    return fitted_sanity_model

```

### Anti-Patrón

* NO aplicar esta técnica en dominios ilimitados o sobre datasets del mundo real que contengan ruido de medición, errores humanos de etiquetado o variables no observadas (causará fallos catastróficos en producción).
* NO intentar interpolar o aproximar datos provenientes de sistemas físicos caóticos donde pequeñas variaciones numéricas en los *features* generan comportamientos completamente divergentes.
* NO omitir la prueba de depuración (*Sanity Check*); si una red neuronal profunda o un *Pipeline* de características no es capaz de memorizar y sobreajustar un micro-lote de 10 ejemplos, está estrictamente prohibido entrenarlo a escala en el clúster porque su diseño es defectuoso.

---

Entendido. Procedo a generar la Fase 2 con el corpus definitivo para el patrón **Checkpoints**, aplicando las reglas de arquitectura orientadas a PySpark y entornos de Big Data.

---

## Checkpoints

### Qué Es

Almacenamiento periódico del estado completo del modelo (pesos, estado del optimizador, época actual, historial de aprendizaje) durante su entrenamiento distribuido. A diferencia de un modelo exportado diseñado exclusivamente para inferencia , un checkpoint permite reanudar el entrenamiento desde un punto intermedio exacto. Actúa como mecanismo de tolerancia a fallos en procesos de larga duración y habilita estrategias de MLOps como *early stopping* , *checkpoint selection* y *fine-tuning*.

### Cuándo Usarlo

* SI el entrenamiento distribuido procesa datasets masivos y el tiempo de ejecución eleva la probabilidad de fallos en los nodos trabajadores (workers).

* SI el error de validación en el conjunto de evaluación comienza a aumentar mientras el error de entrenamiento disminuye (fase de sobreajuste), ENTONCES aplicar el patrón para detener la ejecución tempranamente (*early stopping*).

* SI los datos de entrenamiento crecen continuamente en el tiempo , ENTONCES utilizar "épocas virtuales" (virtual epochs) basadas en un número fijo de pasos (steps) para mantener la consistencia entre reentrenamientos.

* SI se requiere realizar *fine-tuning* con datos recientes , ENTONCES cargar un checkpoint de una etapa intermedia donde el modelo aprendió la organización de alto nivel sin sobreajustarse a los detalles.

### Reglas Arquitectónicas

1. Configurar un directorio de checkpoints en un sistema de archivos distribuido (ej. HDFS, S3, GCS) accesible por todos los nodos del clúster.

2. Persistir el estado completo del optimizador y comportamientos estocásticos, no solo los pesos estáticos.

3. Intercalar los checkpoints al final de cada "época virtual", evitando el guardado por mini-batch para no generar cuellos de botella severos por I/O.

4. Configurar el tamaño de la época virtual manteniendo constante el número total de ejemplos procesados, para que las variaciones en el tamaño del batch durante el *hyperparameter tuning* no alteren el tiempo total de entrenamiento.

5. En algoritmos iterativos nativos de PySpark MLlib (como ALS o Gradient Boosted Trees), habilitar explícitamente `sparkContext.setCheckpointDir` y configurar el parámetro `checkpointInterval` para truncar el linaje lógico (lineage) y evitar errores de memoria (StackOverflowError).

### Plantilla PySpark

```python
import os
from pyspark.sql import SparkSession, DataFrame
from pyspark.ml import Pipeline, Estimator, Model
from pyspark.ml.tuning import TrainValidationSplit, ParamGridBuilder
from pyspark.ml.evaluation import Evaluator

class DistributedCheckpointOrchestrator:
    """
    Orquestador para entrenamiento iterativo/distribuido en PySpark implementando
    Checkpoints y Virtual Epochs. Diseñado para integración con pipelines de MLOps.
    """

    def __init__(self, spark: SparkSession, base_checkpoint_dir: str):
        self.spark = spark
        self.base_checkpoint_dir = base_checkpoint_dir
        # Configurar el checkpoint dir nativo de Spark para truncar linaje en RDDs/DataFrames
        self.spark.sparkContext.setCheckpointDir(self.base_checkpoint_dir)

    def configure_mllib_checkpointing(self, estimator: Estimator, interval: int = 10) -> Estimator:
        """
        Inyecta reglas de checkpointing en algoritmos iterativos nativos de Spark MLlib.
        Útil para algoritmos como GBTClassifier, RandomForest o ALS.
        """
        if estimator.hasParam("checkpointInterval"):
            estimator.set(estimator.checkpointInterval, interval)
        return estimator

    def train_with_virtual_epochs(
        self,
        model_name: str,
        estimator: Estimator,
        train_df: DataFrame,
        eval_df: DataFrame,
        evaluator: Evaluator,
        total_training_examples: int,
        batch_size: int = 100,
        num_checkpoints: int = 15,
        early_stopping_patience: int = 3
    ) -> Model:
        """
        Simulación de orquestación de épocas virtuales para control MLOps avanzado.
        (Nota: En implementaciones puras de Deep Learning sobre Spark como Horovod,
        esto interactúa con los callbacks del framework subyacente).
        """
        # Regla: Aislar épocas virtuales del tamaño del batch para consistencia
        steps_per_epoch = total_training_examples // (batch_size * num_checkpoints)

        best_model = None
        best_metric = float("inf")
        patience_counter = 0

        for epoch in range(1, num_checkpoints + 1):
            print(f"Ejecutando Virtual Epoch {epoch}/{num_checkpoints} - Steps: {steps_per_epoch}")

            # En un entorno real DL-on-Spark, aquí se invoca la ejecución distribuida del epoch
            # Para MLlib, delegamos el particionado y usamos el pipeline estándar:
            model = estimator.fit(train_df)

            # Guardar el checkpoint (estado intermedio) en almacenamiento distribuido
            checkpoint_path = os.path.join(self.base_checkpoint_dir, model_name, f"checkpoint_epoch_{epoch}")
            model.write().overwrite().save(checkpoint_path)

            # Evaluar para Early Stopping / Checkpoint Selection
            predictions = model.transform(eval_df)
            current_metric = evaluator.evaluate(predictions)

            if current_metric < best_metric:
                best_metric = current_metric
                best_model = model
                patience_counter = 0
            else:
                patience_counter += 1

            if patience_counter >= early_stopping_patience:
                print(f"Early stopping triggereado en epoch {epoch}")
                break

        return best_model

# Ejemplo de uso en Pipeline
# spark = SparkSession.builder.appName("CheckpointPattern").getOrCreate()
# orchestrator = DistributedCheckpointOrchestrator(spark, "hdfs://cluster/ml/checkpoints/")
# rf_estimator = RandomForestClassifier(numTrees=100)
# rf_estimator = orchestrator.configure_mllib_checkpointing(rf_estimator, interval=5)

```

### Anti-Patrón

* NO exportar únicamente el artefacto final de inferencia (ej. ONNX, PMML o Spark `PipelineModel` estático sin hiperparámetros de entrenamiento) y llamarlo "checkpoint", ya que se pierde el estado del optimizador requerido para reanudar operaciones.

* NO ejecutar checkpoints al nivel de mini-batch en clusters distribuidos, ya que la saturación de I/O en red hacia HDFS/S3 paralizará el entrenamiento.

* NO utilizar ciclos de iteración definidos rígidamente por un conteo estático de `epochs` si el volumen de datos ingestados varía constantemente; esto contamina la reproducibilidad y el diagnóstico de divergencias.

* NO recuperar el último checkpoint (fase de sobreajuste) para hacer *fine-tuning* con datos frescos; esto forzará al modelo a desaprender configuraciones de casos atípicos en lugar de consolidar patrones generales.

---

## Transfer Learning

### Qué Es

Patrón arquitectónico que reutiliza capas de un modelo previamente entrenado en un gran volumen de datos (dominio origen), congelando sus pesos e incorporándolas como un extractor estático de características (bottleneck) para resolver una tarea predictiva similar sobre un dataset más pequeño (dominio destino). Evita el entrenamiento computacionalmente costoso de representaciones semánticas profundas desde cero.

### Cuándo Usarlo

* SI el dataset objetivo contiene datos no estructurados (imágenes, texto) y su tamaño es insuficiente para entrenar un modelo profundo desde cero.

* SI existe un modelo preentrenado en la misma modalidad de datos (ej. fotografías) y para una tarea predictiva análoga (ej. clasificación).

* SI se requiere implementar paridad train/serve en un entorno distribuido minimizando la latencia de inferencia sobre características complejas.

### Reglas Arquitectónicas

1. Seleccionar la capa *bottleneck* del modelo preentrenado (típicamente la última capa de baja dimensionalidad previa al aplanamiento).

2. Eliminar la capa de salida original del modelo base configurando `include_top=False`.

3. Congelar los pesos de las capas base (`trainable=False`) para garantizar que funcionen exclusivamente como extractor de características determinista.

4. En ecosistemas PySpark, aislar la inferencia del modelo preentrenado distribuyéndola en los executors mediante iteradores vectorizados (`pandas_udf` tipo `Iterator[Series] -> Iterator[Series]`) para maximizar el throughput.
5. Encadenar la salida vectorial (embeddings) generada por el extractor hacia un estimador distribuido nativo de PySpark (ej. `LogisticRegression` o `RandomForestClassifier`) para aprender la capa de clasificación final sobre el nuevo dominio.

### Plantilla PySpark

```python
import pandas as pd
import numpy as np
from typing import Iterator
from pyspark.sql import DataFrame
from pyspark.sql.functions import pandas_udf, col
from pyspark.sql.types import ArrayType, FloatType
from pyspark.ml.classification import LogisticRegression
from pyspark.ml.feature import StandardScaler
from pyspark.ml.functions import array_to_vector
from pyspark.ml import Pipeline

# 1. Definir el extractor de características distribuido (Bottleneck Layer)
# Se utiliza un iterador para cargar el modelo preentrenado una sola vez por lote/partición
@pandas_udf(ArrayType(FloatType()))
def extract_features_udf(image_series_iter: Iterator[pd.Series]) -> Iterator[pd.Series]:
    """
    Carga un modelo preentrenado (ej. VGG19/MobileNet) sin el top layer y congela sus pesos.
    Procesa lotes de imágenes distribuidos en los workers de Spark.
    """
    import tensorflow as tf

    # Carga diferida en el worker para evitar problemas de serialización en el driver
    # Se configura include_top=False y trainable=False para aplicar Transfer Learning puro
    base_model = tf.keras.applications.MobileNetV2(
        include_top=False,
        weights='imagenet',
        pooling='avg' # Actúa como GlobalAveragePooling (Bottleneck)
    )
    base_model.trainable = False

    for image_series in image_series_iter:
        # Preprocesamiento vectorizado asumido (ej. decodificación y normalización de tensores)
        # image_series contiene arrays numpy con shape (batch, H, W, C)
        images_batch = np.stack(image_series.values)
        processed_images = tf.keras.applications.mobilenet_v2.preprocess_input(images_batch)

        # Extracción de características (Inferencia estática)
        features = base_model.predict(processed_images, batch_size=32)

        # Retornar iterador de arrays (embeddings)
        yield pd.Series(list(features))

class DistributedTransferLearningPipeline:
    """
    Orquestador para Transfer Learning en PySpark.
    Combina extracción profunda en workers + clasificación nativa distribuida.
    """
    def __init__(self, label_col: str = "label", features_col: str = "image_data"):
        self.label_col = label_col
        self.features_col = features_col

    def build_and_train(self, df_train: DataFrame) -> Pipeline:
        # Paso 1: Ejecutar feature extraction distribuida
        df_extracted = df_train.withColumn(
            "bottleneck_features",
            extract_features_udf(col(self.features_col))
        )

        # Paso 2: Convertir ArrayType a VectorUDT para compatibilidad con pyspark.ml
        df_vectorized = df_extracted.withColumn(
            "ml_features",
            array_to_vector(col("bottleneck_features"))
        )

        # Paso 3: Definir top layers nativos de Spark
        scaler = StandardScaler(
            inputCol="ml_features",
            outputCol="scaled_features",
            withMean=True,
            withStd=True
        )

        classifier = LogisticRegression(
            featuresCol="scaled_features",
            labelCol=self.label_col,
            maxIter=100,
            regParam=0.1
        )

        # Encadenar y entrenar (entrena SOLO el scaler y logistic regression)
        pipeline = Pipeline(stages=[scaler, classifier])
        model = pipeline.fit(df_vectorized)

        return model

# Ejemplo de uso:
# tl_pipeline = DistributedTransferLearningPipeline()
# trained_model = tl_pipeline.build_and_train(raw_image_dataframe)

```

### Anti-Patrón

* NO aplicar Transfer Learning estándar sobre datos tabulares asumiendo las mismas heurísticas que en visión o NLP; los metadatos tabulares requieren arquitecturas específicas (ej. TabNet) debido a la extrema variabilidad de dominios.

* NO recolectar (`collect()`) imágenes o texto masivo al driver para procesar el modelo preentrenado localmente de forma secuencial.
* NO hacer fine-tuning (descongelar pesos base) si el dataset objetivo es sumamente pequeño (`trainable=True`); esto provocará un sobreajuste masivo al destruir las generalizaciones aprendidas previamente.

* NO usar standard `udf` de Python para inferencia profunda; destruiría el rendimiento. Usar siempre `pandas_udf` iterativos (`Iterator[pd.Series] -> Iterator[pd.Series]`) para amortizar el costo de carga del modelo base en memoria.
* NO usar Transfer Learning como extractor de características (feature extraction) si la tarea de predicción y los datos son idénticos a los del modelo preentrenado original; en ese caso se trata simplemente de inferencia directa o carga de modelo, no de Transfer Learning.

---

## Distribution Strategy

### Qué Es

Estrategia arquitectónica que distribuye la carga computacional del bucle de entrenamiento a través de múltiples nodos o trabajadores. Resuelve los cuellos de botella de tiempo y memoria en modelos a gran escala dividiendo el procesamiento mediante dos paradigmas principales: paralelismo de datos (Data Parallelism, divisiones del dataset) y paralelismo de modelo (Model Parallelism, divisiones de la topología del modelo). Permite reducir drásticamente los tiempos de convergencia utilizando aceleración por hardware y topologías de red optimizadas.

### Cuándo Usarlo

* SI el tiempo de entrenamiento en un solo dispositivo es prohibitivo para la experimentación iterativa y el modelo opera sobre un volumen masivo de datos, ENTONCES aplicar este patrón.

* SI la cantidad de computación por peso es alta (ej. redes convolucionales), ENTONCES priorizar el paralelismo de datos.

* SI la red neuronal es tan grande que no cabe en la memoria de un solo dispositivo o la computación por neurona es muy alta (ej. capas densas masivas), ENTONCES usar paralelismo de modelo.

* SI el clúster posee aceleradores rápidos (GPUs/TPUs) con conexiones de red de alta velocidad en el mismo host o pod, ENTONCES implementar entrenamiento síncrono (*All-Reduce*).

* SI el clúster contiene múltiples nodos de baja potencia, redes inestables o workers propensos a fallos, ENTONCES implementar entrenamiento asíncrono (*Parameter Server*).

### Reglas Arquitectónicas

1. Aislar las cargas de entrada/salida (I/O): usar técnicas de *prefetching* para solapar el preprocesamiento en CPU con la ejecución del modelo en GPU/TPU, evitando que el acelerador quede inactivo (*idle*) esperando datos.

2. En estrategias de paralelismo de datos síncrono, incrementar el tamaño del mini-batch al máximo permitido por la memoria para reducir la sobrecarga de comunicación entre nodos.

3. Al incrementar significativamente el tamaño del batch, escalar linealmente la tasa de aprendizaje (*learning rate*) o aplicar optimizadores adaptativos de gran escala (ej. LAMB) para prevenir el aumento del error de validación.

4. En ecosistemas PySpark, delegar el entrenamiento distribuido tradicional (ej. árboles, regresiones) a los algoritmos nativos de `pyspark.ml` ajustando las particiones del DataFrame al número de cores disponibles.
5. Para integración de Deep Learning distribuido sobre Spark, utilizar orquestadores nativos (como `TorchDistributor` de PySpark) para encapsular la lógica de una sola máquina y propagarla al clúster usando *All-Reduce* basado en MPI/NCCL.

### Plantilla PySpark

```python
import os
from pyspark.sql import SparkSession, DataFrame
import pyspark.sql.functions as F
# Requiere PySpark >= 3.4 para soporte nativo de TorchDistributor
from pyspark.ml.torch.distributor import TorchDistributor

class PySparkDistributionStrategy:
    """
    Orquestador PySpark-first para paralelismo de datos en modelos Deep Learning masivos.
    Mapea la estrategia DistributionStrategy (All-Reduce / Data Parallelism) al clúster Spark.
    """

    def __init__(self, spark: SparkSession, num_workers: int, use_gpu: bool = True):
        self.spark = spark
        self.num_workers = num_workers
        self.use_gpu = use_gpu

    def optimize_io_pipeline(self, df: DataFrame, batch_size: int) -> DataFrame:
        """
        Regla Arquitectónica 1: Optimizar pipeline I/O.
        Asegura un particionado uniforme basado en el número de workers para evitar
        stragglers (nodos lentos) durante la sincronización All-Reduce.
        """
        # Calcular particiones óptimas minimizando el shuffle skew
        optimal_partitions = self.num_workers * 4
        return df.repartition(optimal_partitions).cache() # Pre-fetch implícito en Spark cache

    @staticmethod
    def _train_pytorch_logic(learning_rate: float, batch_size: int, epochs: int):
        """
        Función encapsulada que se ejecutará en cada Worker.
        Contiene la lógica DataParallel / DistributedDataParallel.
        """
        import torch
        import torch.distributed as dist
        from torch.nn.parallel import DistributedDataParallel as DDP

        # Inicialización de la estrategia síncrona (All-Reduce vía NCCL o Gloo)
        dist.init_process_group(backend="nccl" if torch.cuda.is_available() else "gloo")
        local_rank = int(os.environ.get("LOCAL_RANK", 0))

        # Regla Arquitectónica 3: Ajuste de learning rate respecto al batch distribuido global
        global_batch_size = batch_size * dist.get_world_size()
        adjusted_lr = learning_rate * (global_batch_size / 256.0) # Heurística lineal

        # Aquí iría la inicialización del modelo (obviada por brevedad)
        # model = MyDeepLearningModel().to(local_rank)
        # ddp_model = DDP(model, device_ids=[local_rank])

        # Lógica de bucle de entrenamiento ...

        dist.destroy_process_group()
        return "Model trained successfully via PySpark TorchDistributor"

    def run_synchronous_data_parallelism(
        self,
        learning_rate: float = 0.001,
        batch_size: int = 64,
        epochs: int = 10
    ):
        """
        Ejecuta la función de entrenamiento Deep Learning en todo el clúster Spark
        usando TorchDistributor (PySpark native wrapper for DistributedDataParallel).
        """
        distributor = TorchDistributor(
            num_processes=self.num_workers,
            local_mode=False, # False = Distribuido a través de múltiples nodos Spark
            use_gpu=self.use_gpu
        )

        print(f"Lanzando All-Reduce en {self.num_workers} workers PySpark...")
        result = distributor.run(
            self._train_pytorch_logic,
            learning_rate,
            batch_size,
            epochs
        )
        return result

# Ejemplo de orquestación (Asume clúster pre-configurado)
# spark = SparkSession.builder.appName("DistributionPattern").getOrCreate()
# orchestrator = PySparkDistributionStrategy(spark, num_workers=8, use_gpu=True)
# prepared_df = orchestrator.optimize_io_pipeline(raw_df, batch_size=64)
# orchestrator.run_synchronous_data_parallelism()

```

### Anti-Patrón

* NO utilizar estrategias de entrenamiento síncrono (*MirroredStrategy* / *All-Reduce*) si el clúster contiene máquinas heterogéneas o es altamente inestable; el entrenamiento se detendrá esperando al trabajador más lento.

* NO aumentar drásticamente el tamaño del *mini-batch* sin escalar al mismo tiempo la tasa de aprendizaje, ya que esta desincronización degradará la convergencia y aumentará el error en el dataset de validación.

* NO ejecutar el bucle de entrenamiento acoplado sincrónicamente a la lectura de datos (*I/O*); la falta de un pipeline de *prefetching* causará inanición de datos en la GPU/TPU, desperdiciando ciclos de cómputo.

* NO recolectar los tensores/datos masivos de deep learning de vuelta al driver (usando un `.collect()` masivo o un `.toPandas()`) para orquestar el entrenamiento; esto causa saturación de memoria (OOM) e invalida completamente los beneficios de la estrategia distribuida.

---

## Hyperparameter Tuning

### Qué Es

Patrón arquitectónico que envuelve el proceso de entrenamiento de un modelo de machine learning dentro de un bucle de optimización externo. Su objetivo es buscar y encontrar la combinación óptima de hiperparámetros (variables de arquitectura y entrenamiento que no se aprenden directamente de los datos) evaluando sistemáticamente diferentes configuraciones para maximizar o minimizar una métrica específica. Reemplaza las pruebas manuales ineficientes por estrategias estructuradas o basadas en algoritmos (Grid Search, Random Search, Optimización Bayesiana).

### Cuándo Usarlo

* SI el pipeline de modelado incluye algoritmos con parámetros de arquitectura (ej. máxima profundidad en árboles) o de entrenamiento (ej. número de estimadores) que deben fijarse externamente.

* SI el enfoque manual de prueba y error consume demasiados recursos de computación y tiempo de infraestructura sin garantizar el hallazgo de la combinación óptima.

* SI el espacio de búsqueda es lo suficientemente grande como para requerir iteración programática, pero requiere control para evitar una explosión combinatoria inasumible en tiempo.

* SI se necesita aislar la métrica de optimización (ej. Accuracy, MAE) de la función de pérdida matemática interna (ej. entropía cruzada) para alinear el modelo con los objetivos de negocio.

### Reglas Arquitectónicas

1. **Definición de Cuadrícula de Parámetros**: Declarar explícitamente el espacio de búsqueda utilizando herramientas nativas (ej. `ParamGridBuilder` en PySpark) asignando conjuntos discretos de valores probables.

2. **Aislamiento de Métricas**: La métrica de evaluación del proceso de *tuning* debe calcularse obligatoriamente sobre un conjunto de validación o test, y nunca sobre el conjunto de entrenamiento, para asegurar generalización.

3. **Selección de Estrategia Evolutiva vs Fuerza Bruta**: Para espacios de búsqueda masivos o modelos cuyo coste de entrenamiento es crítico, escalar desde un *Grid Search* estándar hacia arquitecturas basadas en Optimización Bayesiana (funciones subrogadas) mediante orquestadores avanzados para reducir el número total de *trials*.

4. **Paralelismo Distribuido**: En PySpark, configurar activamente el grado de paralelismo en el módulo de *tuning* (ej. `CrossValidator(parallelism=N)`) para evaluar de forma concurrente múltiples *trials* en los *workers* del clúster.

### Plantilla PySpark

```python
from pyspark.ml import Pipeline
from pyspark.ml.regression import RandomForestRegressor
from pyspark.ml.evaluation import RegressionEvaluator
from pyspark.ml.tuning import CrossValidator, ParamGridBuilder
from pyspark.sql import DataFrame

class DistributedHyperparameterTuner:
    """
    Implementa el patrón Hyperparameter Tuning distribuido nativamente en PySpark.
    Utiliza CrossValidator para iteración sistemática con protección contra sobreajuste
    y evalúa los hiperparámetros de forma paralela en el clúster.
    """
    def __init__(self, label_col: str = "label", features_col: str = "features", parallelism_level: int = 4):
        self.label_col = label_col
        self.features_col = features_col
        self.parallelism_level = parallelism_level

    def tune_and_train(self, df_train: DataFrame) -> Pipeline:
        # 1. Definir el Estimator base (Modelo objetivo a optimizar)
        rf = RandomForestRegressor(
            labelCol=self.label_col,
            featuresCol=self.features_col
        )

        # 2. Construir el espacio de búsqueda (Grid)
        # Restricción: Mantener el grid acotado para evitar explosión combinatoria.
        param_grid = (ParamGridBuilder()
            .addGrid(rf.maxDepth, [5, 10, 20])
            .addGrid(rf.numTrees, [50, 100])
            .build())

        # 3. Definir el Evaluador
        # La métrica elegida orienta la búsqueda del óptimo.
        evaluator = RegressionEvaluator(
            labelCol=self.label_col,
            predictionCol="prediction",
            metricName="rmse"
        )

        # 4. Configurar el bucle de optimización externo
        # parallelism > 1 es imperativo en big data para enviar trials simultáneos a los workers.
        cv = CrossValidator(
            estimator=rf,
            estimatorParamMaps=param_grid,
            evaluator=evaluator,
            numFolds=3,
            parallelism=self.parallelism_level,
            seed=42
        )

        # 5. Modularidad MLOps: Envolver en un Pipeline (facilita serialización futura)
        pipeline = Pipeline(stages=[cv])

        # 6. Ejecutar optimización y reentrenar modelo final con mejores parámetros
        optimal_model = pipeline.fit(df_train)

        return optimal_model

# Ejemplo de uso:
# tuner = DistributedHyperparameterTuner(label_col="target", parallelism_level=8)
# best_pipeline_model = tuner.tune_and_train(training_dataframe)

```

### Anti-Patrón

* NO utilizar aproximaciones manuales de "prueba y error" cambiando valores a discreción, ya que consume recursos masivos sin garantía de convergencia hacia la configuración óptima.

* NO incluir un exceso de hiperparámetros ni resoluciones extremas dentro de un algoritmo `GridSearch`, para evitar bloqueos del sistema o clúster causados por una explosión combinatoria exponencial.

* NO calcular la métrica de optimización (`metricName`, `scoring`) observando el conjunto de entrenamiento principal del modelo.

* NO dejar el parámetro `parallelism` de PySpark en su valor por defecto `1` cuando se dispone de un clúster masivo, ya que subutiliza la capacidad distribuida forzando una ejecución puramente secuencial de la evaluación del *grid*.

---
