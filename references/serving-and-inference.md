# Serving e Inferencia

Patrones para serving online y batch, reconciliación de predicciones y manejo de inferencia sobre ventanas temporales.

## Contenido

- Stateless Serving Function
- Batch Serving
- Keyed Predictions
- Two-Phase Predictions
- Windowed Inference

---

## Stateless Serving Function

### Qué Es

Despliegue de un modelo de machine learning como una función matemática inmutable y sin estado, encapsulada dentro de un endpoint REST o microservicio. Desacopla la inferencia síncrona de los sistemas pesados de entrenamiento (ej. clústeres Big Data), permitiendo auto-escalado horizontal masivo para manejar miles o millones de peticiones por segundo con muy baja latencia.

### Cuándo Usarlo

* SI se requiere que el modelo responda a peticiones síncronas individuales con latencias de milisegundos.

* SI el modelo fue entrenado en un entorno distribuido (ej. Spark, BigQuery) que genera latencias altas (1-2 segundos) al intentar procesar una sola fila.

* SI múltiples aplicaciones cliente escritas en distintos lenguajes (Java, Go, Node.js, aplicaciones móviles) necesitan invocar el modelo a través de interfaces estándar (REST/JSON).

* SI la salida matemática cruda del modelo (ej. *logits*) no es útil para los clientes y requiere transformaciones (ej. probabilidades *Sigmoid*).

### Reglas Arquitectónicas

1. **Exportación Matemática Pura:** Exportar exclusivamente el grafo de cálculo "forward" y los pesos estáticos del modelo, descartando variables de estado del entrenamiento como optimizadores, época actual o historial.

2. **Desacoplamiento del Motor Big Data:** Nunca utilizar el motor distribuido nativo (PySpark JVM / BigQuery) para resolver inferencias online de una sola petición; exportar a formatos diseñados para inferencia sin estado (ej. SavedModel, ONNX, MLeap).

3. **Firmas de Servicio Customizadas (Custom Signatures):** Incorporar las operaciones de preprocesamiento y postprocesamiento (ej. conversión a probabilidades) dentro del artefacto exportado para simplificar la lógica de los clientes.

4. **Múltiples Endpoints en un Artefacto:** Proveer múltiples firmas (*serving signatures*) dentro del mismo modelo exportado si diferentes clientes requieren niveles distintos de cómputo (ej. un endpoint para salida cruda y otro para procesamiento costoso).

5. **Soporte para Micro-Batching:** Diseñar la API REST para aceptar arreglos de instancias en formato JSON (`{"instances": [...]}`), permitiendo al cliente optimizar el *throughput* agrupando múltiples predicciones en una sola llamada de red.

### Plantilla PySpark

```python
import os
from pyspark.sql import SparkSession
from pyspark.ml import Pipeline
from pyspark.ml.feature import VectorAssembler, StandardScaler
from pyspark.ml.classification import LogisticRegression
# Nota MLOps: Para servir modelos PySpark en APIs REST Stateless de microsegundos,
# se requiere exportar el PipelineModel fuera de la JVM de Spark.
# MLeap o ONNX son los estándares de la industria para esta arquitectura.
import mleap.pyspark
from mleap.pyspark.spark_support import SimpleSparkSerializer

class StatelessServingExporter:
    """
    Orquestador para entrenar en PySpark distribuido y exportar el modelo
    como un artefacto sin estado (Stateless) para servir en contenedores REST.
    """
    def __init__(self, spark: SparkSession):
        self.spark = spark

    def build_and_train_pipeline(self, train_df) -> Pipeline:
        """
        Regla Arquitectónica 3: El pipeline debe contener todo el pre-procesamiento
        para que la función sin estado consuma datos crudos del cliente.
        """
        assembler = VectorAssembler(
            inputCols=["feature1", "feature2", "feature3"],
            outputCol="raw_features"
        )
        scaler = StandardScaler(
            inputCol="raw_features",
            outputCol="features",
            withStd=True,
            withMean=True
        )
        lr = LogisticRegression(featuresCol="features", labelCol="label")

        pipeline = Pipeline(stages=[assembler, scaler, lr])
        return pipeline.fit(train_df)

    def export_for_stateless_serving(self, fitted_pipeline, sample_df, export_path: str):
        """
        Regla Arquitectónica 1 & 2: Exporta el grafo matemático sin estado.
        Serializa el PipelineModel a formato MLeap (Bundle), eliminando la
        necesidad de un SparkContext en producción.
        """
        # Se requiere un DataFrame de muestra para inferir el esquema de entrada
        transformed_df = fitted_pipeline.transform(sample_df)

        # Serializar a formato agnóstico sin estado
        print(f"Exportando modelo sin estado a: {export_path}")
        fitted_pipeline.serializeToBundle(f"jar:file:{export_path}", transformed_df)
        return export_path

# Ejemplo de uso:
# spark = SparkSession.builder.appName("StatelessPattern").getOrCreate()
# exporter = StatelessServingExporter(spark)
# fitted_model = exporter.build_and_train_pipeline(train_data)
# exporter.export_for_stateless_serving(fitted_model, test_data.limit(1), "/tmp/model.zip")
#
# Postproceso: El archivo /tmp/model.zip se despliega en un contenedor MLeap Spring Boot
# u ONNX Runtime detrás de un endpoint REST autoscalable, totalmente independiente de Spark.

```

### Anti-Patrón

* NO inicializar objetos pesados (como `SparkContext`, `SparkSession` o el clúster de BigQuery) dentro del *handler* HTTP de un microservicio REST; la sobrecarga destruirá el rendimiento y la escalabilidad de la API.

* NO exportar variables del estado del entrenamiento (optimizadores, contadores globales) al entorno de producción, ya que aumentan el tamaño del modelo en memoria y son inútiles para inferencia.

* NO delegar cálculos comunes, pero acoplados al modelo (como calcular el *Sigmoid* sobre los *logits* para obtener la probabilidad), al cliente que invoca la API. Si el framework lo permite, inclúyelos en la firma de exportación.

* NO construir arquitecturas con estado (*Stateful*) en el servidor de predicción para mantener el historial conversacional del usuario; esto imposibilita compartir los workers entre clientes y rompe el balanceo de carga.

---

## Batch Serving

### Qué Es

Patrón de arquitectura que utiliza infraestructura de procesamiento de datos distribuido para ejecutar inferencia de Machine Learning sobre un gran volumen de instancias de forma asíncrona. Este enfoque trata la predicción como un problema "vergonzosamente paralelo", dividiendo los datos masivos en fragmentos procesados simultáneamente por múltiples *workers*. Su objetivo es maximizar el *throughput* (rendimiento general) por encima de la latencia individual.

### Cuándo Usarlo

* SI se requiere generar predicciones para millones de instancias de forma periódica, diferida o programada (ej. creación de playlists diarios, reportes de inventario).

* SI el procesamiento de las predicciones no es sensible a la latencia en tiempo real y el costo operativo de mantener un microservicio *online* para este volumen es ineficiente.

* SI es necesario precomputar resultados complejos (ej. matrices masivas de recomendación de todos los usuarios contra todo el catálogo) para guardarlos en una base de datos de lectura rápida y servirlos posteriormente con latencia mínima.

* SI la entrada del modelo requiere un cálculo de estado previo (ej. mantener promedios sobre ventanas de tiempo o contadores históricos) que es gestionado por un framework distribuido.

### Reglas Arquitectónicas

1. **Inferencia vectorizada y distribuida:** Utilizar *frameworks* de procesamiento como Apache Spark para dividir el *dataset* de entrada en particiones lógicas distribuidas entre múltiples nodos.

2. **Carga única de modelo por *Worker*:** Si se utilizan modelos externos (TensorFlow, PyTorch, Scikit-Learn), no instanciar el modelo por cada fila. El modelo debe cargarse una sola vez por tarea/partición utilizando constructos optimizados (ej. `pandas_udf` con iteradores en PySpark).
3. **Persistencia de Serving:** Guardar los resultados generados en un repositorio optimizado para operaciones de lectura de baja latencia (Data Warehouse, RDBMS o NoSQL como Cloud Spanner/Datastore) si serán consultados por clientes finales.

4. **Integración Lambda:** Orquestar este patrón en conjunto con *Stateless Serving* si se necesita una Arquitectura Lambda, equilibrando inferencia histórica masiva (*batch*) con actualizaciones en tiempo real (*online*).

### Plantilla PySpark

```python
import pyspark.sql.functions as F
from pyspark.sql.types import FloatType, StructType
from pyspark.sql import DataFrame, SparkSession
from typing import Iterator
import pandas as pd

def apply_batch_serving(
    spark: SparkSession,
    input_df: DataFrame,
    model_uri: str,
    features_col: str,
    output_table_path: str
) -> DataFrame:
    """
    Ejecuta inferencia distribuida en batch utilizando un modelo ML externo.
    Implementa un iterador de pandas_udf para maximizar el rendimiento y evitar OOM.
    """

    # REGLA: Usar broadcast para distribuir la ruta o configuración del modelo
    # a todos los workers sin saturar el driver.
    broadcast_model_uri = spark.sparkContext.broadcast(model_uri)

    # REGLA: Utilizar Iterator de Series/DataFrames para instanciar el modelo
    # estrictamente UNA VEZ por cada batch de partición, garantizando escalabilidad.
    @F.pandas_udf(FloatType())
    def distributed_inference_udf(iterator: Iterator[pd.Series]) -> Iterator[pd.Series]:
        # 1. Carga diferida del modelo en el worker (ej. MLflow, TensorFlow, Sklearn)
        import mlflow.pyfunc
        model = mlflow.pyfunc.load_model(broadcast_model_uri.value)

        # 2. Procesamiento vectorizado de los datos
        for features_batch in iterator:
            # Reestructurar input si es necesario y aplicar predicción masiva
            pdf_features = pd.DataFrame(features_batch.tolist())
            predictions = model.predict(pdf_features)
            yield pd.Series(predictions)

    # 3. Aplicar el patrón arquitectónico sobre el DataFrame distribuido
    scored_df = input_df.withColumn(
        "prediction_score",
        distributed_inference_udf(F.col(features_col))
    )

    # 4. Almacenar el pre-cálculo para consumo asíncrono o serving de baja latencia
    scored_df.write \
        .format("parquet") \
        .mode("overwrite") \
        .save(output_table_path)

    return scored_df

# Variante nativa de MLlib (PipelineModel)
def apply_mllib_batch_serving(model_path: str, input_df: DataFrame) -> DataFrame:
    """ Plantilla estandarizada si el modelo es nativo de pyspark.ml """
    from pyspark.ml import PipelineModel

    loaded_model = PipelineModel.load(model_path)
    return loaded_model.transform(input_df)

```

### Anti-Patrón

* NO invocar un *endpoint* REST síncrono diseñado para *Stateless Serving* directamente desde las particiones de Spark (ej. peticiones HTTP por cada fila); esto provocará ataques DDoS internos, saturación de red y fallos de *timeout*.

* NO recolectar todos los datos al *driver* mediante `.collect()` o `.toPandas()` para ejecutar la predicción localmente en un solo nodo; esto rompe el paradigma distribuido y causará *Out Of Memory* (OOM).
* NO inicializar ni descargar los artefactos del modelo dentro de un bucle fila a fila o en un UDF estándar de Python; destruye el rendimiento y penaliza severamente el I/O.
* NO aplicar este patrón si las predicciones deben inferirse de variables de contexto inmediatas que condicionan una transacción activa del cliente (ej. validación transaccional de fraude en el momento).

---

## Keyed Predictions

### Qué Es

Patrón de arquitectura que consiste en exigir que el cliente o el sistema de ingesta suministre un identificador único (clave o *key*) por cada registro que entra al sistema de inferencia. El servicio predictivo aísla esta clave del cómputo matemático, realiza la inferencia sobre las *features*, y devuelve una estructura donde la predicción está unida indisolublemente a la clave original. Esto permite reconciliar asíncronamente las salidas con las entradas sin depender de un procesamiento secuencial o del orden de los datos.

### Cuándo Usarlo

* SI se realiza inferencia asíncrona o distribuida (Batch Serving) donde el framework subyacente (ej. Spark) o el acelerador de hardware (ej. GPU batching) no garantiza mantener el orden de entrada.
* SI las peticiones provienen de múltiples clientes concurrentes y se aplican técnicas de *micro-batching* para optimizar el *throughput*, necesitando una clave para enrutar la respuesta correcta a cada cliente.
* SI el *pipeline* de MLOps requiere realizar Evaluación Continua (*Continuous Evaluation*) segmentada por variables de negocio, demografía o equidad (*Fairness*) que el modelo no utiliza como *features*. En este caso, los metadatos se codifican dentro de la clave.

### Reglas Arquitectónicas

1. **Aislamiento de features:** La clave debe ser extraída y aislada lógicamente del tensor o vector de características ANTES de pasarlo a la función de inferencia (`model.predict()`).
2. **Generación delegada (Client-Side):** La clave debe ser generada por el sistema que origina la petición (cliente, dispositivo *edge* o proceso de ingesta), NUNCA por el *worker* de inferencia.
3. **Firmas de servicio explícitas (Pass-through):** Al exportar modelos no nativos (ej. TensorFlow SavedModel), se debe reescribir la *serving signature* para que acepte el tensor de la clave y lo devuelva directamente en el diccionario de salida.
4. **Preservación estructural en PySpark:** En entornos de Big Data, garantizar que el motor mantenga la relación fila a fila nativa; si se emplean integraciones complejas (ej. invocaciones a APIs externas desde Spark o inferencias con estructuras complejas), empaquetar el ID y las variables predictivas en un `StructType` para evitar pérdida de trazabilidad en caso de particiones asimétricas.

### Plantilla PySpark

```python
import pyspark.sql.functions as F
from pyspark.sql.types import StructType, StructField, StringType, FloatType
from pyspark.sql import DataFrame
import pandas as pd
from typing import Iterator

def apply_keyed_predictions(
    df: DataFrame,
    key_col: str,
    feature_cols: list,
    model_uri: str
) -> DataFrame:
    """
    Aplica el patrón Keyed Predictions en PySpark.
    Empaqueta el ID y las features para garantizar el pass-through exacto
    de la clave en operaciones distribuidas que podrían reordenar datos
    (ej. llamadas asíncronas externas o UDFs complejos).
    """

    # 1. Definir el esquema de salida que obliga a retornar la clave original
    output_schema = StructType([
        StructField(key_col, StringType(), True),
        StructField("prediction", FloatType(), True)
    ])

    broadcast_model_uri = df.sparkSession.sparkContext.broadcast(model_uri)

    # 2. `mapInPandas` permite procesar lotes completos y preservar columnas
    # sin recurrir a un scalar pandas_udf con `StructType`, que no encaja bien
    # con este patrón de entrada/salida.
    def keyed_inference_map(iterator: Iterator[pd.DataFrame]) -> Iterator[pd.DataFrame]:
        # Carga diferida del modelo en el worker
        import mlflow.pyfunc
        model = mlflow.pyfunc.load_model(broadcast_model_uri.value)

        for pdf_batch in iterator:
            # REGLA 1: Aislar las features de la clave
            keys = pdf_batch[key_col].reset_index(drop=True)
            features = pdf_batch[feature_cols]

            # Inferencia estrictamente sobre las features
            predictions = model.predict(features)

            # REGLA 3: Propagación transparente de clave (reconstruir el dataframe de salida con la clave)
            yield pd.DataFrame({
                key_col: keys,
                "prediction": predictions
            })

    # 3. Seleccionar únicamente la clave y las features requeridas y aplicar
    # inferencia por lotes de partición.
    return df.select(key_col, *feature_cols).mapInPandas(
        keyed_inference_map,
        schema=output_schema,
    )

# ==============================================================================
# Variante para exportación de modelo externo (ej. TensorFlow con pass-through)
# (Demostración de cómo se prepara el artefacto para ser cargado por PySpark)
# ==============================================================================
def export_keyed_tf_model(keras_model, export_path: str):
    import tensorflow as tf

    @tf.function(input_signature=[{
        'key': tf.TensorSpec([None], dtype=tf.string, name='key'),
        'features': tf.TensorSpec([None, 10], dtype=tf.float32, name='features')
    }])
    def keyed_serving_fn(inputs):
        features = inputs['features']
        key = inputs['key'] # Aislamos el key

        prediction = keras_model(features)

        # Devolvemos el key intacto en el output map
        return {'key': key, 'prediction': prediction}

    keras_model.save(export_path, signatures={'serving_default': keyed_serving_fn})

```

### Anti-Patrón

* NO utilizar funciones de ordenamiento global (`.orderBy()` o `.sort()`) sobre el conjunto de datos de predicciones para intentar emparejarlo con las entradas originales; el *shuffle* masivo destruirá el rendimiento y escalabilidad del clúster.
* NO incluir la columna `key` dentro del vector `features` (`VectorAssembler`) bajo ninguna circunstancia. El modelo interpretará el identificador como una señal matemática, arruinando la validez de la predicción.
* NO depender de la generación de identificadores sintéticos secuenciales en el servidor post-procesamiento (ej. `monotonically_increasing_id()`) asumiendo erróneamente que las particiones mantuvieron su orden interno inalterado.
* NO devolver únicamente la predicción y forzar al cliente a intentar deducir a qué entrada correspondía mediante heurísticas u orden de llegada.

---

## Two-Phase Predictions

### Qué Es

Patrón arquitectónico que divide un problema de inferencia en dos fases para equilibrar complejidad, latencia y conectividad. La Fase 1 consiste en un modelo ligero y de baja latencia desplegado directamente en el dispositivo del usuario (*edge*) para tareas de filtrado o clasificación simple. La Fase 2 consiste en un modelo complejo y de alta precisión desplegado en la nube, el cual solo se invoca cuando el modelo de la Fase 1 lo requiere.

### Cuándo Usarlo

* SI los dispositivos cliente tienen conectividad a internet intermitente, poco confiable o nula, ENTONCES desplegar un modelo de Fase 1 en el *edge* para garantizar funcionalidad offline.

* SI la inferencia continua en la nube es demasiado costosa o introduce una latencia inaceptable (ej. escuchar continuamente una palabra de activación o procesar telemetría IoT de alta frecuencia), ENTONCES usar un modelo local para filtrar candidatos.

* SI los dispositivos tienen restricciones estrictas de memoria y almacenamiento, ENTONCES reducir la complejidad de la tarea usando un modelo de Fase 1 simplificado (ej. clasificación binaria) y delegar el cómputo complejo a la Fase 2.

* SI una flota de sensores genera miles de eventos por segundo, ENTONCES usar la Fase 1 en los sensores para identificar candidatos a anomalías y enviar solo esos casos a la nube para validación consolidada.

### Reglas Arquitectónicas

1. **Reducción de Complejidad (Fase 1):** El modelo de *edge* debe ser optimizado agresivamente. Elegir arquitecturas algorítmicas más simples (ej. regresión lineal, árboles de decisión simples) o aplicar *quantization* (cuantización) para reducir el peso de los parámetros a 8-bits.

2. **Entrenamiento Especializado (Fase 2):** Entrenar el modelo de la nube exclusivamente con los datos que superan el umbral de activación de la Fase 1 (distribución condicionada), maximizando su precisión en la tarea compleja.

3. **Paridad de Evaluación MLOps:** Implementar un mecanismo de telemetría que guarde un subconjunto de predicciones locales en el dispositivo *offline* y las sincronice con el sistema central cuando haya conexión, para ejecutar evaluación continua y detectar *data drift*.

4. **Fallback Funcional:** Diseñar la aplicación cliente para que retenga cierto valor funcional (*offline fallback*) operando únicamente con las predicciones del modelo de Fase 1 cuando el modelo en la nube sea inaccesible.

### Plantilla PySpark

```python
import pyspark.sql.functions as F
from pyspark.sql import SparkSession, DataFrame
from pyspark.ml import Pipeline, PipelineModel
from pyspark.ml.classification import LogisticRegression, RandomForestClassifier
from pyspark.ml.feature import VectorAssembler

class TwoPhasePipelineOrchestrator:
    """
    Orquestador PySpark para entrenar concurrentemente modelos de Fase 1 (Edge)
    y Fase 2 (Cloud) utilizando el mismo Data Lake, optimizando cada uno
    para sus restricciones específicas de latencia y complejidad.
    """
    def __init__(self, spark: SparkSession):
        self.spark = spark

    def train_phase1_edge_model(self, df: DataFrame) -> PipelineModel:
        """
        Regla Arquitectónica 1: Modelo simple de baja latencia para el Edge.
        Filtra eventos de alta frecuencia (ej. ruido vs anomalía candidata).
        """
        # Se usan menos features para minimizar la memoria en el dispositivo
        assembler = VectorAssembler(
            inputCols=["sensor_1", "sensor_2"],
            outputCol="edge_features"
        )

        # Clasificación binaria ultra-ligera (Regresión Lineal/Logística)
        lr = LogisticRegression(
            featuresCol="edge_features",
            labelCol="is_candidate",
            maxIter=10,
            regParam=0.1
        )

        pipeline = Pipeline(stages=[assembler, lr])
        edge_model = pipeline.fit(df)

        # Nota MLOps: Este modelo debe exportarse a TFLite, ONNX o MLeap
        # aplicando cuantización (Quantization) post-entrenamiento.
        return edge_model

    def train_phase2_cloud_model(self, df: DataFrame) -> PipelineModel:
        """
        Regla Arquitectónica 2: Modelo complejo para la Nube.
        Entrenado solo en el subconjunto de datos que el Edge clasifica como positivo.
        """
        # Filtrar solo el tráfico que el modelo Edge dejará pasar
        cloud_training_data = df.filter(F.col("is_candidate") == 1).cache()

        # Se pueden usar vectores de features masivos (no hay restricción de memoria)
        assembler = VectorAssembler(
            inputCols=["sensor_1", "sensor_2", "sensor_3", "sensor_4", "sensor_5"],
            outputCol="cloud_features"
        )

        # Modelo complejo multiclasificación de alta precisión
        rf = RandomForestClassifier(
            featuresCol="cloud_features",
            labelCol="anomaly_type_id",
            numTrees=200,
            maxDepth=10
        )

        pipeline = Pipeline(stages=[assembler, rf])
        return pipeline.fit(cloud_training_data)

# Ejemplo de uso MLOps:
# orchestrator = TwoPhasePipelineOrchestrator(spark)
#
# 1. Entrenar modelo de filtrado local
# edge_pipeline = orchestrator.train_phase1_edge_model(historical_telemetry_df)
#
# 2. Entrenar modelo experto en la nube
# cloud_pipeline = orchestrator.train_phase2_cloud_model(historical_telemetry_df)

```

### Anti-Patrón

* NO intentar desplegar arquitecturas pesadas (redes profundas complejas o ensambles de cientos de árboles) directamente en el dispositivo del usuario; esto agotará la memoria y la batería.

* NO transmitir secuencias continuas de datos crudos (ej. audio continuo o logs de telemetría crudos) directamente a la API en la nube sin un modelo disparador local que filtre los candidatos; esto saturará la red y disparará los costos.

* NO entrenar el modelo de Fase 2 (Nube) con la distribución completa de datos (incluyendo verdaderos negativos abrumadores); debe entrenarse asumiendo que los datos ya pasaron por el filtro de la Fase 1.

* NO abandonar el monitoreo del modelo de Fase 1 asumiendo que el entorno offline es estático; omitir la captura y evaluación diferida de predicciones locales causará ceguera ante el *data drift*.

---

## Windowed Inference

### Qué Es

Patrón arquitectónico diseñado para modelos que requieren una secuencia continua de instancias o agregados temporales (promedios, desviaciones, tendencias) para realizar inferencias precisas. En lugar de procesar eventos de forma aislada, este patrón externaliza el estado del modelo hacia un pipeline de análisis de flujo (*stream analytics*), permitiendo que las características dinámicas dependientes del tiempo se repitan correctamente entre el entrenamiento y el servicio, eliminando el *training-serving skew* temporal.

### Cuándo Usarlo

* **SI** la predicción de una instancia depende críticamente del contexto temporal reciente (ej. detectar si un retraso es anómalo comparado con las últimas 2 horas).

* **SI** el modelo requiere características que son agregados sobre ventanas de tiempo (medias móviles, conteos por sesión, varianza en tiempo real).

* **SI** se utilizan modelos de secuencias (ej. RNN o LSTM) que necesitan ver varios elementos sucesivos antes de realizar la traducción o predicción.

* **SI** se procesan flujos de datos de alto rendimiento (*high-throughput*) donde el volumen de elementos impide re-escanear el historial completo en cada inferencia.

### Reglas Arquitectónicas

1. **Externalización del Estado**: El estado del modelo (parámetros como medias móviles o coeficientes) debe residir fuera de la función de servicio estática, gestionado por el motor de streaming.

2. **Uso de Ventanas Deslizantes (*Sliding Windows*)**: Implementar ventanas con un tamaño fijo (duración) y un intervalo de deslizamiento periódico para actualizar el estado del modelo de forma eficiente.

3. **Actualización Online de Parámetros**: En flujos masivos, mantener solo acumuladores necesarios (ej. suma, suma de cuadrados y conteo) para actualizar promedios y varianzas de forma incremental sin guardar el dataframe completo en memoria.

4. **Separación Entrenamiento/Inferencia**: El pipeline debe separar el cálculo costoso del estado (ej. recalcular la media de la ventana cada 10 min) de la aplicación barata de la inferencia (clasificar cada evento entrante según ese estado).

5. **Consistencia de Lógica**: Utilizar lógica de agregación idéntica (preferiblemente SQL de streaming) tanto en la creación del dataset de entrenamiento como en el pipeline de inferencia para evitar discrepancias operativas.

### Plantilla PySpark

```python
from pyspark.sql import DataFrame
from pyspark.sql.functions import col, window, mean, stddev
import pyspark.sql.functions as F

class WindowedInferenceProcessor:
    """
    Implementa Windowed Inference usando Spark Structured Streaming.
    Calcula estadísticas de ventana (estado externo) y las aplica para
    detectar anomalías en tiempo real.
    """
    def __init__(self, window_duration="2 hours", slide_duration="10 minutes"):
        self.window_duration = window_duration
        self.slide_duration = slide_duration

    def process_stream(self, raw_stream_df: DataFrame) -> DataFrame:
        # 1. Definir Watermark para manejar datos tardíos y limitar el estado en memoria
        streaming_df = raw_stream_df.withWatermark("timestamp", "10 minutes")

        # 2. Asociar cada evento a su ventana y calcular el estado externo
        stream_with_window = streaming_df.withColumn(
            "event_window",
            window(col("timestamp"), self.window_duration, self.slide_duration)
        )

        windowed_stats = stream_with_window.groupBy(
            "event_window"
        ).agg(
            mean("delay").alias("prediction"),
            stddev("delay").alias("std_dev")
        )

        # 3. Unir cada evento con el estado calculado para su propia ventana
        joined_df = stream_with_window.join(
            windowed_stats,
            on="event_window",
            how="left"
        )

        # 4. Inferencia: Aplicar lógica del modelo basada en el estado de la ventana
        # Se define anomalía como una desviación mayor a 4 sigmas (Regla de negocio)
        inference_df = joined_df.withColumn(
            "is_anomaly",
            F.abs(col("delay") - col("prediction")) > (col("std_dev") * 4)
        )

        return inference_df.select(
            "timestamp", "delay", "prediction", "std_dev", "is_anomaly"
        )

# Ejemplo de uso en producción:
# processor = WindowedInferenceProcessor(window_duration="120 minutes", slide_duration="10 minutes")
# query = (processor.process_stream(raw_events_df)
#          .writeStream
#          .outputMode("append")
#          .format("console")
#          .start())

```

### Anti-Patrón

* **NO** intentar realizar inferencias sobre una instancia aislada si el modelo fue entrenado con contexto temporal; la falta de historial invalida la firma del modelo.

* **NO** almacenar todos los registros de la ventana en memoria (ej. listas crecientes en UDFs) para calcular agregados en flujos de alto rendimiento; esto causa fallos por memoria (OOM).

* **NO** usar ventanas globales en streaming sin definir un *watermark* adecuado; el estado acumulado en los workers crecerá indefinidamente hasta agotar el disco o la RAM.
* **NO** traducir la lógica de ventanas de SQL (usada en entrenamiento) a implementaciones manuales en Python o Java para producción si el motor de streaming soporta SQL nativo; esto introduce sesgo lógico indetectable.

---
