# Evaluación y Monitoreo

Patrones para medir valor real, monitorear degradación, explicar decisiones y evaluar equidad del sistema.

## Contenido

- Continued Model Evaluation
- Heuristic Benchmark
- Explainable Predictions
- Fairness Lens

---

## Continued Model Evaluation

### Qué Es

Patrón arquitectónico de MLOps que monitorea continuamente el rendimiento predictivo de un modelo en producción comparando las predicciones generadas con las etiquetas reales (*ground truth*) una vez que estas están disponibles. Su objetivo es cuantificar la degradación del modelo causada por *concept drift* o *data drift* y proveer un mecanismo basado en umbrales para desencadenar automáticamente el reentrenamiento.

### Cuándo Usarlo

* SI las relaciones subyacentes entre las variables de entrada y la variable objetivo pueden cambiar con el tiempo (*concept drift*), como en detección de fraude o ciberseguridad.

* SI existe el riesgo de que cambie la distribución de las características o el esquema de los datos de entrada en producción (*data drift*).

* SI las etiquetas reales (*ground truth*) no se conocen en el momento de la inferencia, sino tras un ciclo temporal (ej. cierre de mes, fin de suscripción), requiriendo evaluación asíncrona.

### Reglas Arquitectónicas

1. **Muestreo en Inferencia**: Configurar el sistema de *serving* para guardar solo una muestra porcentual de las solicitudes y predicciones (incluyendo `model_version`, `timestamp` y `raw_prediction`) para evitar latencia innecesaria en el endpoint.

2. **Cruce Asíncrono (Join)**: Implementar un proceso por lotes (batch) que una la tabla de logs de inferencias con la tabla de *ground truth* utilizando un identificador único cuando las etiquetas reales estén disponibles.

3. **Métricas Consistentes**: Evaluar el rendimiento del modelo en producción utilizando exactamente las mismas métricas que se emplearon durante la fase de desarrollo y validación.

4. **Alerta y Reentrenamiento Automatizado**: Definir umbrales de rendimiento (absolutos o tasas de cambio). SI el rendimiento cae por debajo del umbral, disparar un evento (ej. vía Cloud Functions o Airflow) que invoque el pipeline de reentrenamiento.

5. **Aislamiento Contrafactual**: SI la predicción del modelo genera una intervención en el negocio que altera la etiqueta real (ej. ofrecer descuentos para evitar fuga), se debe aislar esa métrica para no invalidar el *ground truth*.

### Plantilla PySpark

```python
from pyspark.sql import DataFrame
from pyspark.sql.functions import col, window
from pyspark.ml.evaluation import MulticlassClassificationEvaluator

class DistributedContinuedEvaluation:
    """
    Orquesta la evaluación continua de modelos en PySpark cruzando predicciones
    históricas con etiquetas de ground truth asíncronas para disparar reentrenamientos.
    """
    def __init__(self, metric_name: str = "f1", threshold: float = 0.85):
        self.metric_name = metric_name
        self.threshold = threshold
        self.evaluator = MulticlassClassificationEvaluator(
            predictionCol="prediction",
            labelCol="ground_truth_label",
            metricName=self.metric_name
        )

    def evaluate_and_alert(self, df_predictions: DataFrame, df_ground_truth: DataFrame) -> dict:
        """
        Realiza el cruce entre inferencias y ground truth, calcula métricas por versión
        y determina si se requiere reentrenamiento.
        """
        # 1. Cruce asíncrono usando request_id
        # Se asume que df_predictions tiene: request_id, model_version, prediction, timestamp
        # Se asume que df_ground_truth tiene: request_id, ground_truth_label
        df_eval = df_predictions.join(
            df_ground_truth,
            on="request_id",
            how="inner"
        )

        # 2. Particionar métricas por versión del modelo para permitir A/B testing
        # En producción real, se filtra por la ventana temporal deseada (ej. última semana)
        versions = (
            row["model_version"]
            for row in df_eval.select("model_version").distinct().toLocalIterator()
        )

        evaluation_results = {}
        trigger_retraining = False

        for version in versions:
            df_version = df_eval.filter(col("model_version") == version)

            # 3. Calcular la métrica
            metric_value = self.evaluator.evaluate(df_version)
            evaluation_results[version] = metric_value

            # 4. Lógica de umbral para alertar
            if metric_value < self.threshold:
                trigger_retraining = True
                self._trigger_retraining_pipeline(version, metric_value)

        return {
            "metrics": evaluation_results,
            "retraining_triggered": trigger_retraining
        }

    def _trigger_retraining_pipeline(self, model_version: str, current_metric: float):
        """
        Invoca un orquestador externo (ej. webhook de Airflow, Pub/Sub, Lambda).
        """
        # [ROUTER_LOGIC] Implementar llamada a API del pipeline de MLOps
        print(f"ALERT: Modelo {model_version} cayó a {current_metric}. Disparando reentrenamiento...")
        pass

# Ejemplo de uso:
# evaluator_job = DistributedContinuedEvaluation(metric_name="accuracy", threshold=0.90)
# status = evaluator_job.evaluate_and_alert(predictions_stream_df, ground_truth_batch_df)

```

### Anti-Patrón

* NO registrar el 100% de las solicitudes y predicciones en sistemas de alta concurrencia; esto saturará el I/O y aumentará la latencia del endpoint de inferencia.

* NO calcular métricas de evaluación sobre datos donde el sistema intervino para cambiar el resultado (razonamiento contrafactual), ya que la etiqueta real deja de ser representativa del estado natural.

* NO configurar umbrales de reentrenamiento indiscriminadamente altos (ej. reentrenar ante una mínima caída), lo que provocará sobrecostes masivos de infraestructura por ejecuciones innecesarias de pipelines.

* NO sobrescribir métricas históricas sin versionado; siempre se debe guardar la métrica asociada explícitamente a un `model_version` y un `timestamp` para habilitar rollback y A/B testing estructurado.

---

## Heuristic Benchmark

### Qué Es

Patrón de evaluación que consiste en comparar el rendimiento de un modelo de Machine Learning contra una regla heurística simple, intuitiva y fácil de entender por el negocio. Su función es establecer una línea base de valor que determine si la complejidad técnica del modelo justifica su despliegue frente a una lógica elemental (ej. predecir siempre el promedio o el último valor conocido).

### Cuándo Usarlo

* **SI** las métricas técnicas (AUC, Log-Loss, RMSE) no proporcionan la intuición necesaria para que los tomadores de decisiones aprueben el paso a producción.

* **SI** se necesita validar rápidamente si el modelo de ML ha capturado patrones estadísticos reales o si una regla de negocio estática podría obtener resultados similares con menor costo operativo.

* **SI** se está en la etapa inicial de un proyecto y se requiere un "punto de partida" para resumir el rendimiento del modelo a nivel global.

### Reglas Arquitectónicas

1. **Selección de Heurística Relevante**: Elegir una métrica que represente la "mejor estimación" actual del negocio (ej. mediana para regresión, moda para clasificación, o *last-known-value* para series temporales).

2. **Paridad de Datos**: Evaluar tanto el modelo como la heurística utilizando exactamente el mismo conjunto de datos de prueba/evaluación.

3. **Cálculo de Mejora Relativa**: Expresar el éxito del modelo como el "delta" o porcentaje de mejora sobre la heurística, facilitando la comunicación del ROI técnico.

4. **Integración en Evaluación Continua**: Automatizar el cálculo de la heurística en el pipeline de validación para detectar si el modelo degrada su rendimiento hasta ser inferior a la lógica simple.

### Plantilla PySpark

```python
from pyspark.sql import SparkSession, DataFrame
import pyspark.sql.functions as F
from pyspark.ml.evaluation import RegressionEvaluator, MulticlassClassificationEvaluator

class HeuristicBenchmarkEvaluator:
    """
    Orquestador para comparar modelos de ML contra benchmarks heurísticos
    en entornos distribuidos de PySpark.
    """
    def __init__(self, spark: SparkSession):
        self.spark = spark

    def evaluate_regression_baseline(self, df: DataFrame, label_col: str, prediction_col: str):
        """
        Regla Arquitectónica 1: Calcula el benchmark basado en la media (heurística simple).
        """
        # Calcular la media global de la etiqueta en el set de evaluación
        avg_value = df.select(F.avg(label_col)).collect()[0][0]

        # Crear columna de predicción heurística
        benchmark_df = df.withColumn("heuristic_pred", F.lit(avg_value))

        # Comparar RMSE del modelo vs Heurística (Regla 2)
        evaluator_model = RegressionEvaluator(labelCol=label_col, predictionCol=prediction_col, metricName="rmse")
        evaluator_heuristic = RegressionEvaluator(labelCol=label_col, predictionCol="heuristic_pred", metricName="rmse")

        model_rmse = evaluator_model.evaluate(df)
        heuristic_rmse = evaluator_heuristic.evaluate(benchmark_df)

        # Regla Arquitectónica 3: Mejora relativa
        improvement = ((heuristic_rmse - model_rmse) / heuristic_rmse) * 100

        return {
            "model_rmse": model_rmse,
            "heuristic_rmse": heuristic_rmse,
            "improvement_pct": improvement
        }

# Ejemplo de uso:
# eval_results = HeuristicBenchmarkEvaluator(spark).evaluate_regression_baseline(test_df, "fare_amount", "prediction")
# print(f"El modelo es un {eval_results['improvement_pct']:.2f}% mejor que predecir el promedio.")

```

### Anti-Patrón

* **NO** presentar la precisión del modelo de forma aislada sin un benchmark; un modelo con 90% de precisión es inútil si la heurística de "clase mayoritaria" ofrece un 92%.

* **NO** utilizar datos de entrenamiento para calcular el rendimiento de la heurística; debe seguir estrictamente la partición de evaluación.

---

## Explainable Predictions

### Qué Es

El patrón **Explainable Predictions** aumenta la confianza del usuario en los sistemas de ML al proporcionar una comprensión de cómo y por qué los modelos realizan predicciones específicas. Se centra en la **atribución de características** (feature attribution), que asigna valores numéricos a cada característica indicando su contribución al resultado final en relación con un valor de referencia o baseline. Es crítico para modelos complejos de "caja negra", como las redes neuronales profundas, donde la interpretación directa de los pesos no es posible.

### Cuándo Usarlo

* **SI** las métricas estándar (accuracy, precision, recall) no proporcionan suficiente información sobre el proceso de decisión del modelo para ser aceptado en producción.

* **SI** los usuarios finales o expertos de dominio (ej. médicos o analistas financieros) dudan en aceptar resultados sin entender los factores influyentes.

* **SI** el modelo debe cumplir con estándares regulatorios y de cumplimiento que exigen auditoría y transparencia.

* **SI** es necesario diagnosticar errores del modelo, como el aprendizaje basado en artefactos del dataset (ej. notas en imágenes médicas) en lugar de patrones reales.

* **SI** los científicos de datos necesitan identificar qué características son realmente necesarias para optimizar el rendimiento del sistema.

### Reglas Arquitectónicas

1. **Establecer un Baseline:** Todas las atribuciones deben ser relativas a una predicción de referencia predefinida. En datos tabulares, se suele usar la mediana de cada característica como entrada para el baseline.

2. **Selección del Método:** * Usar **Sampled Shapley (SHAP)** para modelos tabulares o de texto, basándose en la contribución marginal de cada característica.

* Usar **Integrated Gradients (IG)** para modelos diferenciables (imágenes/texto), calculando derivadas desde el baseline hasta la entrada específica.

3. **Escalabilidad Global:** Para análisis globales, promediar las atribuciones de nivel de instancia calculadas sobre un dataset de prueba representativo.

4. **Validación de Aditividad:** Los valores de atribución deben sumar aproximadamente la diferencia entre la predicción actual y el valor del baseline.

5. **Configuración de Metadatos:** Al desplegar en MLOps, externalizar la configuración de explicaciones (método, baseline, firmas) en archivos como `explanation_metadata.json` para desacoplar el servicio de explicación de la lógica del modelo.

### Plantilla PySpark

```python
from typing import Iterator

import pandas as pd
import shap
import pyspark.sql.functions as F
from pyspark.sql import DataFrame, SparkSession
from pyspark.sql.types import ArrayType, FloatType, LongType, StructField, StructType

# Escalamiento distribuido de SHAP (Explainable Predictions) sobre Big Data
# usando Pandas UDF para paralelizar el cómputo en el clúster.

def distributed_explainability(spark: SparkSession, model_path: str, data_df: DataFrame, feature_cols: list):
    """
    Orquestador para generar explicaciones SHAP distribuidas en un clúster Spark.
    """
    scored_input = data_df.withColumn("__row_id", F.monotonically_increasing_id())

    result_schema = StructType([
        StructField("__row_id", LongType(), False),
        StructField("feature_attributions", ArrayType(FloatType()), False),
    ])

    def explain_partition(iterator: Iterator[pd.DataFrame]) -> Iterator[pd.DataFrame]:
        # Regla Arquitectónica 2: Usar SHAP para datos tabulares
        import tensorflow as tf

        # Cargar una sola vez por partición Arrow, no por fila
        model = tf.keras.models.load_model(model_path)

        for pdf_batch in iterator:
            feature_pdf = pdf_batch[feature_cols]

            # Regla Arquitectónica 1: Definir referencia base (ej. hasta 100 muestras)
            # En producción, esto se recupera de una tabla de features de referencia.
            background = feature_pdf.iloc[: max(1, min(100, len(feature_pdf)))]
            explainer = shap.DeepExplainer(model, background.to_numpy())

            shap_values = explainer.shap_values(feature_pdf.to_numpy())
            shap_matrix = shap_values[0] if isinstance(shap_values, list) else shap_values

            yield pd.DataFrame({
                "__row_id": pdf_batch["__row_id"],
                "feature_attributions": [list(map(float, row)) for row in shap_matrix],
            })

    shap_df = scored_input.select("__row_id", *feature_cols).mapInPandas(
        explain_partition,
        schema=result_schema,
    )

    return scored_input.join(shap_df, on="__row_id", how="left").drop("__row_id")

def compute_global_explanations(explained_df: DataFrame):
    """
    Regla Arquitectónica 3: Analizar comportamiento global mediante agregación.
    """
    # Explotar el array y promediar las magnitudes absolutas
    return explained_df.select(F.explode("feature_attributions").alias("attr")) \
                       .select(F.abs("attr").alias("abs_attr")) \
                       .agg(F.avg("abs_attr"))

```

### Anti-Patrón

* **NO** interpretar la magnitud de los coeficientes en modelos lineales simples como importancia absoluta sin normalizar las unidades de las características (ej. comparar cilindros con libras de peso).

* **NO** omitir la validación de que las atribuciones sumen la diferencia respecto al baseline; una discrepancia alta indica un método de explicación inadecuado o pasos de integración insuficientes.

* **NO** desplegar explicaciones basadas en baselines no informativos (como una imagen negra) si estos no representan un escenario alternativo real para el problema de negocio.

* **NO** presentar explicaciones como causales definitivas del entorno real; solo representan la relación aprendida entre el dataset de entrenamiento y la arquitectura específica del modelo.

* **NO** descuidar la selección de datos: las explicaciones de un modelo entrenado con datos sesgados o desbalanceados solo reflejarán y confirmarán esos mismos sesgos.

---

## Fairness Lens

### Qué Es

Patrón de auditoría y diseño que aplica técnicas de pre-procesamiento y post-procesamiento para garantizar que las predicciones sean equitativas entre diferentes grupos de usuarios. Su objetivo es identificar, cuantificar y mitigar sesgos problemáticos derivados de datos humanos que puedan causar discriminación o resultados injustos en poblaciones específicas.

### Cuándo Usarlo

* **SI** el modelo se entrena con datasets creados por humanos, los cuales inherentemente contienen sesgos que pueden amplificarse en las predicciones.

* **SI** el modelo afecta directamente a personas (ej. aprobación de créditos, diagnósticos médicos, procesos de contratación) y puede generar efectos adversos desproporcionados.

* **SI** existe la posibilidad de que variables no protegidas actúen como *proxies* de variables sensibles (ej. código postal como proxy de etnia).

### Reglas Arquitectónicas

1. **Identificación de Sesgo en Datos**: Evaluar el desbalance y la distribución de etiquetas en variables sensibles antes del entrenamiento para corregirlos preventivamente.

2. **Evaluación Segmentada (Slicing)**: Nunca observar solo la métrica global; desglosar el rendimiento (ej. tasa de falsos positivos) por sub-grupos demográficos para detectar disparidades.

3. **Auditoría de Ciclo Completo**: Considerar el sesgo en todas las etapas, desde la recolección inicial hasta el monitoreo en producción, no solo como un paso final de validación.

4. **Uso de Métricas de Equidad**: Implementar cálculos de paridad demográfica o igualdad de oportunidades como KPIs de salud del modelo.

### Plantilla PySpark

```python
from pyspark.sql import SparkSession, DataFrame
import pyspark.sql.functions as F

class FairnessAuditor:
    """
    Herramienta de auditoría de equidad para evaluar modelos de ML
    sobre grandes volúmenes de datos usando PySpark.
    """
    def __init__(self, spark: SparkSession):
        self.spark = spark

    def audit_disparate_impact(self, df: DataFrame, sensitive_col: str,
                               label_col: str, prediction_col: str):
        """
        Regla Arquitectónica 2: Evaluación segmentada por grupos sensibles.
        Calcula métricas de error desglosadas (Slicing).
        """
        # Calcular métricas por grupo (Regla 4)
        fairness_metrics = df.groupBy(sensitive_col).agg(
            F.count("*").alias("total_count"),
            F.sum(F.when((F.col(label_col) == 1) & (F.col(prediction_col) == 1), 1).otherwise(0)).alias("TP"),
            F.sum(F.when((F.col(label_col) == 1) & (F.col(prediction_col) == 0), 1).otherwise(0)).alias("FN"),
            F.sum(F.when((F.col(label_col) == 0) & (F.col(prediction_col) == 1), 1).otherwise(0)).alias("FP")
        ).withColumn("Recall_TPR", F.col("TP") / (F.col("TP") + F.col("FN"))) \
         .withColumn("FPR", F.col("FP") / (F.col("FP") + (F.col("total_count") - F.col("TP") - F.col("FN"))))

        return fairness_metrics

# Ejemplo de uso:
# auditor = FairnessAuditor(spark)
# metrics = auditor.audit_disparate_impact(test_df, "gender", "approved", "prediction")
# metrics.show() # Permite comparar si el FPR es significativamente mayor para un grupo.

```

### Anti-Patrón

* **NO** asumir que un modelo es justo solo porque se eliminaron las variables protegidas (ej. género, raza); el sesgo suele persistir a través de correlaciones en otras características.

* **NO** optimizar únicamente la precisión global si esto resulta en un error masivo concentrado en un grupo minoritario.

* **NO** ignorar el sesgo histórico presente en las etiquetas (*ground truth*); si los datos históricos son sesgados, el modelo simplemente aprenderá a automatizar ese sesgo.

---
