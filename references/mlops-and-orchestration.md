# MLOps y Orquestación

Patrones para pipelines de trabajo, trazabilidad, versionado y automatización operativa del ciclo de vida de ML.

## Contenido

- Workflow Pipeline
- Model Versioning
- Fully Automated MLOps Orchestration

---

## Workflow Pipeline

### Qué Es

Patrón arquitectónico de MLOps que organiza el ciclo de vida de un modelo de Machine Learning como una serie de pasos modulares, contenedorizados y orquestados. Cada etapa (ingesta, validación, transformación, entrenamiento y evaluación) funciona como un componente desacoplado dentro de un Grafo Dirigido Acíclico (DAG), lo que permite la reproducibilidad total, el aislamiento de dependencias y el escalado independiente de los recursos de cómputo.

### Cuándo Usarlo

* **SI** el proceso de ML es complejo y requiere consistencia absoluta entre la experimentación y el despliegue en producción.

* **SI** se necesita automatizar el reentrenamiento del modelo mediante disparadores (*triggers*) basados en tiempo o eventos de datos.

* **SI** diferentes etapas del pipeline requieren distintos entornos de ejecución o recursos (ej. preprocesamiento en CPU masiva y entrenamiento en GPU).

* **SI** se requiere un linaje de datos claro y auditoría de cada artefacto generado en el proceso.

### Reglas Arquitectónicas

1. **Modularidad y Desacoplamiento**: Diseñar cada paso del pipeline como una unidad independiente con entradas y salidas claramente definidas para facilitar la reutilización y el testeo.

2. **Contenedorización**: Cada componente debe ejecutarse dentro de un contenedor inmutable (ej. Docker) para garantizar que las dependencias de software sean idénticas en cualquier entorno.

3. **Gestión de Metadatos**: Registrar obligatoriamente todos los parámetros, métricas y artefactos (modelos, datasets transformados) en un almacén de metadatos (ej. MLflow, TFX Metadata) para asegurar la trazabilidad.

4. **Orquestación Basada en DAG**: Utilizar un motor de orquestación (ej. Airflow, Kubeflow Pipelines, Google Cloud Pipeline Components) para gestionar las dependencias lógicas y los reintentos automáticos.

5. **Validación Continua**: Incluir pasos de validación de datos (antes del entrenamiento) y validación de modelo (antes del despliegue) para detener el pipeline si la calidad no cumple con los umbrales predefinidos.

### Plantilla PySpark

```python
from pyspark.ml import Pipeline, PipelineModel
from pyspark.sql import DataFrame
import mlflow
import mlflow.spark

class WorkflowStep:
    """Clase base para componentes modulares del pipeline."""
    def execute(self, df: DataFrame, params: dict):
        raise NotImplementedError

class DataValidationStep(WorkflowStep):
    def execute(self, df: DataFrame, params: dict):
        # Lógica de validación (ej. checking nulls, schema)
        print("Validando datos...")
        return df

class TrainingStep(WorkflowStep):
    def execute(self, df: DataFrame, params: dict):
        from pyspark.ml.classification import LogisticRegression
        lr = LogisticRegression(maxIter=params['max_iter'], regParam=params['reg_param'])
        model = lr.fit(df)
        return model

class MLWorkflowOrchestrator:
    """
    Orquestador modular para el patrón Workflow Pipeline.
    Encapsula la lógica de Spark dentro de un flujo de MLOps rastreable.
    """
    def __init__(self, experiment_name: str):
        self.experiment_name = experiment_name
        mlflow.set_experiment(self.experiment_name)

    def run_pipeline(self, raw_df: DataFrame, config: dict):
        with mlflow.start_run():
            # Registro de parámetros del pipeline
            mlflow.log_params(config)

            # 1. Paso de Validación
            validator = DataValidationStep()
            validated_df = validator.execute(raw_df, config)

            # 2. Paso de Entrenamiento (Spark ML)
            trainer = TrainingStep()
            model = trainer.execute(validated_df, config)

            # 3. Persistencia de Artefactos (Model Registry / Metadata Store)
            # Esto implementa la regla de 'Persistencia de Metadatos'
            mlflow.spark.log_model(model, "model")

            # Registro de métricas finales
            summary = model.summary
            mlflow.log_metric("accuracy", summary.accuracy)

            return model

# Ejemplo de uso:
# config = {"max_iter": 10, "reg_param": 0.01}
# orchestrator = MLWorkflowOrchestrator("Bicycle_Duration_Prediction")
# trained_pipeline = orchestrator.run_pipeline(spark_df, config)

```

### Anti-Patrón

* **NO** crear scripts monolíticos ("mega-notebooks") que realicen todo el proceso desde la ingesta hasta el despliegue en un solo bloque de código.

* **NO** utilizar rutas de archivos locales o configuraciones *hardcoded* que impidan la portabilidad del pipeline entre diferentes clústers o entornos.

* **NO** omitir la fase de validación de datos previa al entrenamiento; un pipeline automatizado sin validación puede propagar errores de *data drift* silenciosamente.

* **NO** depender de la instalación manual de librerías en los nodos del clúster; usar siempre contenedores o archivos de dependencias versionados (ej. `conda.yaml`, `requirements.txt`).

---

## Model Versioning

### Qué Es

Patrón arquitectónico que gestiona la evolución de modelos mediante el despliegue de múltiples iteraciones activas simultáneamente como microservicios o entradas en un registro de modelos. Garantiza la compatibilidad hacia atrás y permite a los consumidores seleccionar versiones específicas o transicionar gradualmente a nuevas lógicas de predicción sin interrupciones.

### Cuándo Usarlo

* **SI** se requiere actualizar un modelo debido a degradación por *data drift* o cambios en el entorno sin romper aplicaciones existentes que dependen de firmas de salida específicas.

* **SI** se implementan cambios significativos en la arquitectura (ej. cambiar de XGBoost a redes neuronales) que podrían variar la precisión en subsegmentos de datos (ej. datos históricos vs. recientes).

* **SI** se requiere realizar experimentación controlada como pruebas A/B o despliegues canarios en entornos de producción.

* **SI** el formato de la respuesta debe evolucionar (ej. añadir explicabilidad) pero se debe mantener soporte para clientes antiguos.

### Reglas Arquitectónicas

1. **Despliegue como Microservicio**: Cada versión debe exponerse a través de un endpoint único o una entrada versionada en un registro de modelos (*Model Registry*) para desacoplar el frontend del ciclo de vida del modelo.

2. **Gestión de Versión por Defecto**: Definir una versión predeterminada para atender peticiones genéricas mientras se permite el acceso explícito a versiones específicas.

3. **Inmutabilidad**: Una versión desplegada no debe modificarse; cualquier reentrenamiento o ajuste genera una nueva versión para permitir auditoría y trazabilidad.

4. **Enrutamiento Inteligente**: Utilizar gateways o controladores de tráfico para dirigir porcentajes de carga de trabajo a diferentes versiones basándose en ID de usuario o metadatos de la solicitud.

5. **Criterio de Recurso Nuevo**: Crear un nuevo recurso de modelo (no solo una versión) únicamente si la tarea de predicción o el tipo de salida cambian radicalmente (ej. de clasificación a regresión).

### Plantilla PySpark

```python
import mlflow
from mlflow.tracking import MlflowClient
from pyspark.ml import PipelineModel
from pyspark.sql import DataFrame
import pyspark.sql.functions as F
from pyspark.sql.functions import col, lit

class MultiVersionInferenceOrchestrator:
    """
    Gestiona la inferencia distribuida utilizando múltiples versiones de modelos
    registrados en MLflow (Model Registry). Implementa A/B testing a escala.
    """
    def __init__(self, model_name: str):
        self.model_name = model_name
        self.client = MlflowClient()

    def get_version_uri(self, version: str) -> str:
        """Retorna el URI de una versión específica del registro."""
        return f"models:/{self.model_name}/{version}"

    def batch_inference_ab_test(self, df_input: DataFrame,
                                 version_a: str = "1",
                                 version_b: str = "2",
                                 split_col: str = "user_id") -> DataFrame:
        """
        Aplica dos versiones de modelo diferentes a particiones de datos distribuidas
        basándose en un hash de la columna de división (A/B testing distribuido).
        """
        # 1. Cargar modelos desde el registro central
        model_a = mlflow.spark.load_model(self.get_version_uri(version_a))
        model_b = mlflow.spark.load_model(self.get_version_uri(version_b))

        # 2. Lógica de enrutamiento determinista para el split
        # Usamos `xxhash64` + `pmod` para asegurar un split estable y portable
        df_with_split = df_input.withColumn(
            "is_version_b",
            F.pmod(
                F.xxhash64(F.coalesce(col(split_col).cast("string"), F.lit("__NULL__"))),
                F.lit(2)
            ) == 0
        )

        # 3. Aplicar inferencia por segmentos
        df_segment_a = df_with_split.filter(~col("is_version_b"))
        df_segment_b = df_with_split.filter(col("is_version_b"))

        preds_a = model_a.transform(df_segment_a).withColumn("served_version", lit(version_a))
        preds_b = model_b.transform(df_segment_b).withColumn("served_version", lit(version_b))

        # 4. Consolidar resultados preservando trazabilidad de la versión
        return preds_a.unionByName(preds_b)

    def promote_to_production(self, version: str):
        """Asigna el alias 'Production' a una versión específica."""
        self.client.transition_model_version_stage(
            name=self.model_name,
            version=version,
            stage="Production",
            archive_existing_versions=True
        )

# Ejemplo de uso:
# orchestrator = MultiVersionInferenceOrchestrator("flight_delay_model")
# final_preds_df = orchestrator.batch_inference_ab_test(raw_data_df, version_a="1", version_b="2")

```

### Anti-Patrón

* **NO** actualizar archivos de modelo en caliente (*hot-swap*) sobre la misma ruta de almacenamiento sin cambiar el identificador de versión; esto invalida la reproducibilidad y el linaje.

* **NO** omitir el registro de metadatos de entrenamiento (ej. fechas de datos) en el nombre o etiquetas de la versión, dificultando la detección de obsolescencia.

* **NO** forzar la migración de clientes externos si el formato de salida ha cambiado; mantener versiones antiguas hasta agotar el ciclo de vida de deprecación.

* **NO** usar firmas múltiples dentro del mismo artefacto de modelo si las arquitecturas subyacentes son distintas, ya que impide la gestión granular de recursos y el monitoreo independiente.

---

## Fully Automated MLOps Orchestration

### Qué Es

Es el marco de orquestación final que integra CI/CD con tuberías de datos y modelos para soportar el ciclo de vida completo de la IA. Sustituye los experimentos manuales por un sistema de producción donde el re-entrenamiento, la validación y el despliegue son activados de forma determinista por eventos (triggers) o degradación detectada por monitoreo.

### Cuándo Usarlo

* **SI** se requiere escalar la gestión de múltiples modelos en producción sin intervención manual constante.

* **SI** el modelo debe ser re-entrenado frecuentemente debido a cambios en los datos de entrada (*Data Drift*) detectados en el monitoreo.

* **SI** se necesita garantizar que los componentes del pipeline sean probados y empaquetados de forma reproducible antes del despliegue (*CI: Build, Test & Package*).

### Reglas Arquitectónicas

1. **Flujo de 6 Etapas Obligatorio:** La tubería debe seguir esta secuencia: 1. Extracción de datos, 2. Validación, 3. Preparación, 4. Entrenamiento, 5. Evaluación y 6. Validación de Modelo.

2. **Centralización de Artefactos:** Es mandatorio el uso de un **Feature Store** para el análisis, un **Model Registry** para versiones entrenadas y un **ML Metadata Store** para trazabilidad.

3. **Validación de Despliegue:** Ningún modelo debe pasar a **CD: Model Serving** sin superar primero una validación automatizada contra un *Heuristic Benchmark*.

4. **Retroalimentación (Trigger):** Los resultados del monitoreo de rendimiento deben actuar como el disparador para reiniciar el ciclo de análisis y re-entrenamiento.

### Plantilla de Orquestación PySpark

```python
from pyspark.sql import SparkSession, DataFrame
import pyspark.sql.functions as F
from typing import Dict, Any

class MLOpsMasterOrchestrator:
    """
    Orquestador Maestro para Pipelines de Big Data ML.
    Implementa el flujo de 6 etapas definido en el patrón MLOps.
    """
    def __init__(self, spark_session: SparkSession, feature_store_path: str):
        self.spark = spark_session
        self.fs_path = feature_store_path
        self.metadata_store = {} # Marcador temporal para ML Metadata Store

    def step_1_data_extraction(self, query: str) -> DataFrame:
        # REGLA: Extracción desde origen masivo (ej. BigQuery/S3)
        return self.spark.read.format("parquet").load(query)

    def step_2_data_validation(self, df: DataFrame) -> bool:
        # REGLA: Validar esquemas y drift inicial
        # Implementa lógica de validación automática
        return df.count() > 0

    def step_3_data_preparation(self, df: DataFrame) -> DataFrame:
        # REGLA: Uso de Feature Store centralizado
        return df.withColumn("prepared_at", F.current_timestamp())

    def step_4_model_training(self, train_df: DataFrame) -> Any:
        # REGLA: Entrenamiento distribuido (Distributed Training)
        pass

    def step_5_model_evaluation(self, model: Any, eval_df: DataFrame) -> float:
        # REGLA: Evaluación contra Heuristic Benchmark
        return 0.95 # Accuracy dummy

    def step_6_model_validation(self, performance: float, threshold: float) -> bool:
        # REGLA: Puerta de enlace para CD: Model Serving
        return performance >= threshold

    def run_automated_pipeline(self, config: Dict[str, Any]):
        raw_df = self.step_1_data_extraction(config['source'])
        if self.step_2_data_validation(raw_df):
            prep_df = self.step_3_data_preparation(raw_df)
            model = self.step_4_model_training(prep_df)
            perf = self.step_5_model_evaluation(model, prep_df)

            if self.step_6_model_validation(perf, config['threshold']):
                # REGLA: Registro en Model Registry
                print("Model Validated. Pushing to Registry.")
                return "SUCCESS"
        return "FAILED"

```

### Anti-Patrón

* **NO** desacoplar el monitoreo del pipeline de entrenamiento; el monitoreo sin capacidad de disparo automático es un silo de datos inútil.

* **NO** realizar despliegues continuos (*CD*) sin una etapa previa de validación de modelo automática (Step 6) basada en rendimiento real vs. benchmark.

* **NO** ignorar el almacenamiento de metadatos en cada ejecución; la pérdida de linaje impide la auditoría regulatoria.

---
