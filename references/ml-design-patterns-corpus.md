# ML Design Patterns Corpus

Fuente consolidada generada a partir de las referencias curadas de la skill `ml-design-patterns`.
Usar este archivo como respaldo o lectura corrida; para trabajo normal, priorizar los archivos temáticos en `references/`.

## Índice del Corpus

- `00-overview.md`: Mapa de navegación
- `feature-and-data-engineering.md`: Ingeniería de features y datos
- `modeling-and-training.md`: Modelado y entrenamiento
- `serving-and-inference.md`: Serving e inferencia
- `evaluation-and-monitoring.md`: Evaluación y monitoreo
- `mlops-and-orchestration.md`: MLOps y orquestación
- `synergies.md`: Sinergias entre patrones

---
# Mapa de Referencia de Patrones de Diseño de ML

Mapa de navegación para elegir qué reference cargar según la etapa del ciclo de vida de ML.

## Cómo Navegar

- Cargar `feature-and-data-engineering.md` para features, esquemas, splits reproducibles y plataformas de features.
- Cargar `modeling-and-training.md` para formulación del problema, arquitectura del modelo, optimización y escalado de entrenamiento.
- Cargar `serving-and-inference.md` para serving síncrono/asíncrono, claves de predicción y ventanas de inferencia.
- Cargar `evaluation-and-monitoring.md` para benchmarks, monitoreo continuo, explicabilidad y equidad.
- Cargar `mlops-and-orchestration.md` para pipelines, versionado y automatización operativa.
- Cargar `synergies.md` cuando el problema combine patrones y no se resuelva con uno solo.

## Referencias Temáticas

- `feature-and-data-engineering.md`
- `modeling-and-training.md`
- `serving-and-inference.md`
- `evaluation-and-monitoring.md`
- `mlops-and-orchestration.md`
- `synergies.md`

## Fuente Completa

- `ml-design-patterns-corpus.md` queda como respaldo completo y fuente consolidada.

---
# Ingeniería de Features y Datos

Patrones para representación de features, transformaciones reproducibles, esquemas puente y plataformas de features.

## Contenido

- Hashed Feature
- Embeddings
- Feature Cross
- Multimodal Input
- Transform
- Repeatable Splitting
- Bridged Schema
- Feature Store

---

## Hashed Feature

### Qué Es

Patrón de representación para variables categóricas que reemplaza un vocabulario explícito por una asignación de cada valor a un **bucket fijo** usando un hash **determinista** y **portable**. Se usa para resolver tres problemas operativos de features categóricas: **vocabulario incompleto**, **alta cardinalidad** y **cold start**, aceptando **colisiones** como trade-off de diseño.

### Cuándo Usarlo

* **SI** una feature categórica tiene **alta cardinalidad** y un one-hot directo vuelve impráctico el tamaño del modelo o la memoria, **ENTONCES** usar `Hashed Feature`.
* **SI** el vocabulario disponible en entrenamiento es **incompleto** o no representa bien lo que aparecerá en producción, **ENTONCES** usar `Hashed Feature`.
* **SI** habrá categorías nuevas en serving y se necesita tolerancia a **out-of-vocabulary** y **cold start**, **ENTONCES** usar `Hashed Feature`.
* **SI** no es deseable almacenar/versionar el vocabulario completo para inferencia, **ENTONCES** usar `Hashed Feature`, porque el modelo opera sobre `num_buckets` y no sobre el vocabulario original.
* **SI** el problema puede tolerar explícitamente pérdida de precisión por colisiones a cambio de resiliencia operativa, **ENTONCES** usar `Hashed Feature`.

### Reglas Arquitectónicas

1. Convertir cada categoría a una **cadena única y estable** antes de hashear.
2. Usar una función de hash **determinista**, **portable** y de tipo **fingerprint**, no criptográfica.
3. Calcular el bucket con este orden exacto: `bucket = abs(mod(hash(value), num_buckets))`. El orden importa: primero `MOD`, luego `ABS`, para evitar overflow sobre enteros firmados.
4. Tratar `num_buckets` como **hiperparámetro** y ajustarlo con validación. El texto recomienda como regla práctica apuntar a **~5 entradas por bucket**.
5. No depender del vocabulario para serving; la misma transformación debe ejecutarse idénticamente en entrenamiento e inferencia.
6. Si la distribución categórica está muy **sesgada** o las colisiones son frecuentes, agregar una **feature agregada complementaria** para recuperar señal individual.
7. Considerar **L2 regularization** sobre el modelo downstream para amortiguar buckets vacíos y evitar inestabilidad ante OOV que caiga en buckets no observados.

### Plantilla PySpark

```python
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence

from pyspark.ml import Transformer, Pipeline
from pyspark.ml.classification import LogisticRegression
from pyspark.ml.linalg import VectorUDT, Vectors
from pyspark.ml.param.shared import HasInputCols, HasOutputCol, Param, Params, TypeConverters
from pyspark.ml.util import DefaultParamsReadable, DefaultParamsWritable
from pyspark.sql import DataFrame
from pyspark.sql import functions as F
from pyspark.sql.types import StringType

@dataclass(frozen=True)
class HashedFeatureConfig:
    input_cols: Sequence[str]
    num_buckets: int
    output_col: str
    missing_token: str = "__MISSING__"
    prefix_with_column_name: bool = True

    def validate(self) -> None:
        if not self.input_cols:
            raise ValueError("input_cols must contain at least one categorical column")
        if self.num_buckets <= 1:
            raise ValueError("num_buckets must be greater than 1")
        if not self.output_col:
            raise ValueError("output_col must be a non-empty string")

class HashedFeatureTransformer(
    Transformer,
    HasInputCols,
    HasOutputCol,
    DefaultParamsReadable,
    DefaultParamsWritable,
):
    """
    Transformador de hashed features nativo de Spark.

    Objetivos de diseño:
    - Sin vocabulario explícito.
    - Asignación determinista de buckets.
    - Tolerancia a OOV por construcción.
    - Compatible con `pyspark.ml.Pipeline`.

    Salida:
    - Columna vectorial dispersa con dimensión = len(input_cols) * num_buckets
    """

    numBuckets = Param(
        Params._dummy(),
        "numBuckets",
        "Number of hash buckets per categorical column",
        typeConverter=TypeConverters.toInt,
    )

    missingToken = Param(
        Params._dummy(),
        "missingToken",
        "Token used for null/empty values",
        typeConverter=TypeConverters.toString,
    )

    prefixWithColumnName = Param(
        Params._dummy(),
        "prefixWithColumnName",
        "Whether to prefix feature values with the source column name",
        typeConverter=TypeConverters.toBoolean,
    )

    def __init__(
        self,
        inputCols: Optional[List[str]] = None,
        outputCol: Optional[str] = None,
        numBuckets: int = 1024,
        missingToken: str = "__MISSING__",
        prefixWithColumnName: bool = True,
    ) -> None:
        super().__init__()
        self._setDefault(
            numBuckets=1024,
            missingToken="__MISSING__",
            prefixWithColumnName=True,
        )

        kwargs = self._input_kwargs
        self.setParams(**kwargs)

    def setParams(
        self,
        inputCols: Optional[List[str]] = None,
        outputCol: Optional[str] = None,
        numBuckets: int = 1024,
        missingToken: str = "__MISSING__",
        prefixWithColumnName: bool = True,
    ) -> "HashedFeatureTransformer":
        return self._set(**self._input_kwargs)

    def _transform(self, dataset: DataFrame) -> DataFrame:
        input_cols: List[str] = self.getInputCols()
        output_col: str = self.getOutputCol()
        num_buckets: int = self.getOrDefault(self.numBuckets)
        missing_token: str = self.getOrDefault(self.missingToken)
        prefix_with_column_name: bool = self.getOrDefault(self.prefixWithColumnName)

        for col_name in input_cols:
            if col_name not in dataset.columns:
                raise ValueError(f"Missing input column: {col_name}")

        vector_size = len(input_cols) * num_buckets
        working_df = dataset

        bucket_index_cols: List[str] = []

        for idx, col_name in enumerate(input_cols):
            normalized = F.when(
                F.col(col_name).isNull() | (F.trim(F.col(col_name).cast(StringType())) == ""),
                F.lit(missing_token),
            ).otherwise(F.trim(F.col(col_name).cast(StringType())))

            token = (
                F.concat(F.lit(f"{col_name}="), normalized)
                if prefix_with_column_name
                else normalized
            )

            # Hashing determinista nativo de Spark
            # `pmod` evita índices de bucket negativos
            bucket_col = f"__bucket_idx__{col_name}"
            global_bucket_col = f"__global_bucket_idx__{col_name}"

            working_df = (
                working_df
                .withColumn(bucket_col, F.pmod(F.xxhash64(token), F.lit(num_buckets)))
                .withColumn(global_bucket_col, F.col(bucket_col) + F.lit(idx * num_buckets))
            )

            bucket_index_cols.append(global_bucket_col)

        # Convertir índices de bucket en un vector disperso.
        # Se usa un UDF pequeño solo al final porque Spark no ofrece un
        # constructor nativo de sparse vectors desde arreglos arbitrarios por fila.
        @F.udf(returnType=VectorUDT())
        def build_sparse_vector(*bucket_indexes: int):
            indices = sorted(set(int(x) for x in bucket_indexes if x is not None))
            values = [1.0] * len(indices)
            return Vectors.sparse(vector_size, indices, values)

        working_df = working_df.withColumn(
            output_col,
            build_sparse_vector(*[F.col(c) for c in bucket_index_cols]),
        )

        columns_to_drop = bucket_index_cols + [c.replace("__global_", "__") for c in bucket_index_cols]
        existing_to_drop = [c for c in columns_to_drop if c in working_df.columns]

        return working_df.drop(*existing_to_drop)

def build_hashed_feature_pipeline(
    categorical_cols: Sequence[str],
    output_col: str = "hashed_features",
    num_buckets: int = 1024,
    label_col: str = "label",
) -> Pipeline:
    """
    Ejemplo integral de pipeline para entrenamiento distribuido en Spark.
    Incluye LogisticRegression con regularización L2 como modelo downstream.
    """

    hashed_stage = HashedFeatureTransformer(
        inputCols=list(categorical_cols),
        outputCol=output_col,
        numBuckets=num_buckets,
        missingToken="__MISSING__",
        prefixWithColumnName=True,
    )

    model_stage = LogisticRegression(
        featuresCol=output_col,
        labelCol=label_col,
        regParam=0.01,      # Regularización L2
        elasticNetParam=0.0,
        maxIter=100,
    )

    return Pipeline(stages=[hashed_stage, model_stage])

# -----------------------------------
# Ejemplo de uso
# -----------------------------------
# Se asume disponibilidad de `SparkSession`
#
# df = spark.createDataFrame(
#     [
#         ("ORD", 1.0),
#         ("BTV", 0.0),
#         ("MCI", 1.0),
#         ("ORD", 1.0),
#         ("SFO", 0.0),
#         (None, 0.0),
#         ("NEW_AIRPORT", 1.0),
#     ],
#     ["airport", "label"],
# )
#
# pipeline = build_hashed_feature_pipeline(
#     categorical_cols=["airport"],
#     output_col="features",
#     num_buckets=64,
#     label_col="label",
# )
#
# model = pipeline.fit(df)
#
# serving_df = spark.createDataFrame(
#     [
#         ("ORD",),
#         ("UNKNOWN_FUTURE_AIRPORT",),
#         ("",),
#         (None,),
#     ],
#     ["airport"],
# )
#
# predictions = model.transform(serving_df)
# predictions.select("airport", "probability", "prediction").show(truncate=False)
```

### Notas Arquitectónicas de PySpark

* Para hashing distribuido, preferir `xxhash64` + `pmod` sobre lógica Python local.
* El bucket debe construirse sin diccionario en memoria.
* La salida debe ser compatible con `pyspark.ml` para poder encadenarse con modelos Spark.
* Si el patrón requiere composición con otros stages, lo correcto es exponerlo como `Transformer`.
* El uso de UDF aquí queda restringido únicamente al ensamblado final del `SparseVector`; toda la lógica costosa permanece en Spark SQL nativo.

### Anti-Patrón

* **NO** generar soluciones basadas en `collect()` para construir vocabularios gigantes en driver.
* **NO** usar `pandas` o `scikit-learn` como camino principal dentro de pipelines de big data.
* **NO** hashear con `python hash()` porque rompe reproducibilidad entre procesos.
* **NO** usar `StringIndexer` como reemplazo directo si el problema exige tolerancia real a OOV/cold start.
* **NO** introducir UDFs fila a fila para la lógica principal de hashing si Spark ya ofrece primitivas nativas.

---

## Embeddings

### Qué Es

Representación matemática que transforma datos de alta cardinalidad (texto, imágenes, IDs masivos) en vectores densos, continuos y de baja dimensión. Resuelve la esparcidad extrema generada por representaciones ortogonales (como One-Hot Encoding) y permite capturar relaciones semánticas, jerárquicas o de similitud entre las diferentes categorías o tokens de entrada dentro del espacio vectorial.

### Cuándo Usarlo

* SI la cardinalidad de la feature (ej. `user_id`, `video_id`) supera los umbrales manejables por arquitecturas lineales y el One-Hot Encoding produce matrices demasiado dispersas (sparse).
* SI existe una relación semántica o estadística de cercanía entre categorías que el modelo downstream necesita aprovechar (ej. "quadruplets" y "quintuplets" tienen impactos similares en el peso de nacimiento).
* SI se requiere fusionar datos no estructurados (texto libre en lenguaje natural) con features tabulares estructuradas en un modelo de predicción consolidado.
* SI se necesita realizar una reducción de dimensionalidad no lineal sobre los datos de entrada aprovechando aprendizaje no supervisado (Autoencoders o BERT/Word2Vec).

### Reglas Arquitectónicas

1. Seleccionar la dimensionalidad inicial del vector de embedding aplicando la regla empírica de la raíz cuarta de la cardinalidad total de la categoría, o bien `1.6 * sqrt(cardinalidad)`. Ajustar posteriormente vía hyperparameter tuning.
2. Para procesamiento de NLP nativo en un clúster, encapsular la tokenización y el algoritmo `Word2Vec` dentro de un `pyspark.ml.Pipeline` para garantizar la paridad train/serve.
3. Para embeddings de costo computacional extremo (ej. inferencia de imágenes con ResNet/Inception), calcularlos como una tarea batch auxiliar (offline), almacenarlos físicamente como arrays de tipo numérico en el Feature Store (Data Warehouse) y consumirlos vía joins distribuidos.
4. Definir y gestionar explícitamente el tamaño máximo de vocabulario (`minCount` o `maxVocabSize`) para evitar explosión de metadatos en memoria del driver.

### Plantilla PySpark

```python
from pyspark.sql import DataFrame
from pyspark.ml import Pipeline, PipelineModel
from pyspark.ml.feature import RegexTokenizer, StopWordsRemover, Word2Vec
import pyspark.sql.functions as F
from pyspark.sql.types import ArrayType, FloatType

def build_text_embedding_pipeline(
    input_col: str,
    output_col: str,
    vector_size: int = 100,
    min_count: int = 5
) -> Pipeline:
    """
    Construye un pipeline nativo de PySpark para transformar texto crudo
    en embeddings densos distribuidos.

    Args:
        input_col: Nombre de la columna de texto de origen.
        output_col: Nombre de la columna del vector de salida.
        vector_size: Dimensionalidad del espacio de embedding (ej. regla 1.6 * sqrt(N)).
        min_count: Frecuencia mínima del token para ser incluido en el vocabulario.
    """
    # 1. Tokenización distribuida
    tokenizer = RegexTokenizer(
        inputCol=input_col,
        outputCol="tokens_raw",
        pattern="\\W+"
    )

    # 2. Limpieza de StopWords (opcional pero recomendado para ruido)
    remover = StopWordsRemover(
        inputCol="tokens_raw",
        outputCol="tokens_clean"
    )

    # 3. Capa de Embedding distribuida basada en CBOW/Skip-Gram
    word2vec = Word2Vec(
        vectorSize=vector_size,
        minCount=min_count,
        inputCol="tokens_clean",
        outputCol=output_col,
        seed=42
    )

    # Encapsulamiento para garantizar paridad Train/Serve
    return Pipeline(stages=[tokenizer, remover, word2vec])

def generate_embeddings_from_text(df: DataFrame, text_col: str, embed_col: str, vector_dim: int) -> DataFrame:
    """
    Entrena y aplica el pipeline de embeddings sobre un DataFrame distribuido.
    """
    pipeline = build_text_embedding_pipeline(
        input_col=text_col,
        output_col=embed_col,
        vector_size=vector_dim
    )

    # Entrenamiento (ajuste de pesos del embedding)
    model: PipelineModel = pipeline.fit(df)

    # Transformación y limpieza de columnas intermedias
    df_embedded = model.transform(df).drop("tokens_raw", "tokens_clean")

    return df_embedded

# -------------------------------------------------------------------------
# Alternativa MLOps: Lectura de embeddings pre-calculados desde Feature Store
# -------------------------------------------------------------------------
def join_precomputed_embeddings(df_features: DataFrame, df_feature_store: DataFrame, join_key: str) -> DataFrame:
    """
    Realiza un join distribuido eficiente cuando los embeddings se calcularon offline.
    """
    return df_features.join(
        F.broadcast(df_feature_store), # Broadcast si la tabla de vocabulario es suficientemente pequeña
        on=join_key,
        how="left"
    )

```

### Anti-Patrón

* NO utilizar representaciones de One-Hot Encoding para vocabularios de texto naturales o IDs únicos masivos; rompe la escalabilidad y satura la memoria con esparcidad.
* NO realizar iteraciones locales (bucles `for` nativos de Python) o diccionarios masivos alojados en el driver para mapear palabras a vectores, produciendo inyecciones OOM (Out of Memory).
* NO utilizar Python UDFs apoyados en librerías locales no serializables (como cargar modelos pesados de spaCy/Gensim en el UDF de cada partición) si existe una solución nativa de `pyspark.ml` escalable.
* NO obviar la estrategia de `minCount` o límite de vocabulario; incluir tokens con frecuencia = 1 arrastra ruido semántico y dispara el tamaño de las matrices de peso en memoria sin beneficio en el modelo final.

---

## Feature Cross

### Qué Es

Característica sintética formada mediante la concatenación (producto cartesiano) de dos o más características categóricas para capturar la interacción conjunta entre ellas. Permite codificar relaciones no lineales directamente en el espacio de características, otorgando a modelos simples (como la regresión lineal) un poder predictivo comparable al de redes neuronales profundas, pero reduciendo drásticamente la complejidad y el tiempo de entrenamiento.

### Cuándo Usarlo

* SI se necesita capturar el impacto combinado de dos variables que interactúan entre sí de forma no lineal (ej. "Día de la semana" y "Hora del día" para predecir tráfico).

* SI se entrena un modelo lineal a escala masiva y se requiere aumentar su capacidad predictiva sin migrar a arquitecturas de Deep Learning costosas.

* SI el dataset contiene coordenadas físicas o temporales densas (ej. latitud y longitud) que deben representarse como una cuadrícula espacial, ENTONCES discretizar primero y aplicar este patrón.

### Reglas Arquitectónicas

1. Discretizar (bucketizar) obligatoriamente las variables numéricas o continuas antes de ejecutar el cruce; de lo contrario, se generará una cardinalidad infinita e inmanejable.

2. Aplicar técnicas de hashing para dimensionar el vector esparzo resultante, configurando un tamaño de bucket lo suficientemente grande para mitigar colisiones cuando la cardinalidad multiplicativa sea extrema.

3. Integrar regularización L1 o L2 en el modelo downstream para evitar el sobreajuste (overfitting) generado por la alta esparcidad y los buckets con escasez de ejemplos.

4. Anidar la salida del Feature Cross en una capa de Embeddings si la dimensionalidad resultante impacta negativamente el rendimiento computacional o si se requiere inferir similitud entre los cruces.

5. Evitar cruzar características que presenten una correlación alta o dependencia lineal directa, dado que el espacio cruzado no inyectará nueva información predictiva.

### Plantilla PySpark

```python
from pyspark.sql import DataFrame
from pyspark.ml import Pipeline, PipelineModel
from pyspark.ml.feature import Bucketizer, SQLTransformer, FeatureHasher
from pyspark.ml.classification import LogisticRegression

def build_feature_cross_pipeline(
    lat_col: str,
    lon_col: str,
    lat_splits: list,
    lon_splits: list,
    hash_num_features: int = 10000
) -> Pipeline:
    """
    Construye un pipeline distribuido para discretizar variables continuas,
    cruzar sus categorías y aplicar hashing para controlar la dimensionalidad.
    """
    # 1. Bucketización de variables continuas
    lat_bucketizer = Bucketizer(splits=lat_splits, inputCol=lat_col, outputCol="lat_bucket")
    lon_bucketizer = Bucketizer(splits=lon_splits, inputCol=lon_col, outputCol="lon_bucket")

    # 2. Cruce de características (Concatenación equivalente a Producto Cartesiano)
    # Se utiliza SQLTransformer para operar eficientemente sobre DataFrames distribuidos
    cross_query = f"""
        SELECT *,
        CONCAT(CAST(lat_bucket AS STRING), '_', CAST(lon_bucket AS STRING)) AS location_cross
        FROM __THIS__
    """
    crosser = SQLTransformer(statement=cross_query)

    # 3. Hashing para acotar la explosión combinatoria
    hasher = FeatureHasher(
        inputCols=["location_cross"],
        outputCol="crossed_location_features",
        numFeatures=hash_num_features
    )

    # 4. Integración en Pipeline para paridad train/serve
    return Pipeline(stages=[lat_bucketizer, lon_bucketizer, crosser, hasher])

def train_linear_model_with_cross(df_train: DataFrame) -> PipelineModel:
    """
    Ejemplo de orquestación del Feature Cross acoplado a un modelo lineal con regularización.
    """
    # Splints de ejemplo
    lat_boundaries = [-90.0, 0.0, 45.0, 90.0]
    lon_boundaries = [-180.0, -90.0, 0.0, 90.0, 180.0]

    cross_pipeline = build_feature_cross_pipeline(
        lat_col="pickup_latitude",
        lon_col="pickup_longitude",
        lat_splits=lat_boundaries,
        lon_splits=lon_boundaries,
        hash_num_features=5000
    )

    # Modelo lineal con regularización ElasticNet (control de overfitting por esparcidad)
    lr = LogisticRegression(
        featuresCol="crossed_location_features",
        labelCol="label",
        elasticNetParam=0.5, # Balance entre L1 y L2
        regParam=0.1
    )

    full_pipeline = Pipeline(stages=[cross_pipeline, lr])
    return full_pipeline.fit(df_train)

```

### Anti-Patrón

* NO cruzar características continuas sin aplicar un transformador de discretización previo; es matemáticamente imposible enumerar un continuo.

* NO definir límites de bucket excesivamente finos; genera memorización exacta del dataset de entrenamiento (overfitting).

* NO omitir los parámetros de regularización en el entrenamiento; la falta de control sobre matrices ralas dispersas genera inestabilidad numérica en los pesos aprendidos.

* NO cruzar variables linealmente dependientes (por ejemplo, cruzar el precio de un trayecto y la distancia exacta si el primero se deriva matemáticamente del segundo); se crearán buckets vacíos o redundantes.

---
## Multimodal Input

### Qué Es

Patrón de diseño que permite **combinar múltiples modalidades de datos o múltiples representaciones de una misma señal en un único modelo de machine learning**.

Cada modalidad (tabular, texto, imagen, metadata, etc.) se transforma primero en una **representación numérica independiente** mediante su propio pipeline de procesamiento. Posteriormente estas representaciones se **fusionan mediante concatenación de features**, generando un vector de entrada unificado para el modelo final.

El patrón también aplica cuando **una misma señal se representa de varias formas** para capturar distintos tipos de información (por ejemplo embeddings + bag-of-words para texto).

### Cuándo Usarlo

Aplicar este patrón cuando se cumpla al menos una de estas condiciones:

#### Mezcla de modalidades de datos

* **SI** el modelo debe consumir **datos heterogéneos** (ej: texto + tabular + imagen), **ENTONCES** usar Multimodal Input.
* **SI** existe **metadata contextual adicional** que puede mejorar la predicción (hora, clima, ubicación, dispositivo), **ENTONCES** usar Multimodal Input.

Ejemplos:

```
texto + rating + precio
imagen + clima + hora
sensores + metadata del dispositivo
logs + embeddings de eventos
```

#### Múltiples representaciones de la misma información

* **SI** una misma variable puede representarse de varias formas útiles, **ENTONCES** usar Multimodal Input.

Ejemplos del documento:

```
texto → embeddings + bag_of_words
rating → numérico + bucket categórico
imagen → pixel_values + CNN_features
```

Esto permite capturar **señales complementarias**.

#### Recuperación de información perdida en transformaciones

* **SI** una transformación elimina información útil (ej: embeddings eliminan longitud de texto), **ENTONCES** añadir features tabulares derivadas y usar Multimodal Input.

Ejemplos:

```
text_length
word_count
presence_of_question_mark
```

### Reglas Arquitectónicas

#### 1. Construir un pipeline independiente por modalidad

Cada tipo de dato debe procesarse de forma separada.

Ejemplo:

```
text_pipeline
tabular_pipeline
image_pipeline
metadata_pipeline
```

#### 2. Convertir cada modalidad a representación numérica

No combinar datos crudos.

Transformaciones típicas:

| Tipo de dato | Transformación    |
| ------------ | ----------------- |
| texto        | BOW / embeddings  |
| imagen       | CNN features      |
| categórico   | one-hot / hashing |
| numérico     | scaling           |
| metadata     | tabular features  |

#### 3. Combinar modalidades mediante concatenación de features

Una vez transformadas las modalidades, concatenarlas en un único vector.

Arquitectura conceptual:

```
text_features
        \
         -> feature_concat -> model
        /
tabular_features
```

#### 4. Permitir múltiples representaciones de la misma señal

Ejemplo texto:

```
text
 ├─ embedding_representation
 └─ bag_of_words_representation
```

Ambas representaciones se concatenan.

#### 5. Separar pipelines hasta la etapa final

Mantener independencia entre pipelines facilita:

* debugging
* experimentación
* sustitución de representaciones

#### 6. Incorporar metadata contextual

Variables contextuales pueden aumentar la capacidad predictiva:

```
time_of_day
weather
location
device
user_profile
```

Estas deben tratarse como **features tabulares adicionales**.

#### 7. Controlar dimensionalidad final

La concatenación de múltiples modalidades puede producir vectores grandes.

Se recomienda:

```
PCA
feature selection
regularización del modelo
```

#### 8. Cuidado con interpretabilidad

Combinar múltiples representaciones puede hacer más difícil explicar predicciones.

### Plantilla PySpark

#### Objetivo

Pipeline distribuido que:

1. procesa texto
2. procesa features tabulares
3. genera representaciones independientes
4. concatena features
5. entrena un modelo final

---

```python
from pyspark.sql import DataFrame
from pyspark.sql import functions as F
from pyspark.ml import Pipeline
from pyspark.ml.feature import (
    Tokenizer,
    StopWordsRemover,
    CountVectorizer,
    HashingTF,
    IDF,
    StringIndexer,
    OneHotEncoder,
    VectorAssembler,
    StandardScaler
)
from pyspark.ml.classification import LogisticRegression

class MultimodalFeaturePipeline:
    """
    Pipeline de ingeniería multimodal de features para cargas de trabajo ML con PySpark.

    Soporta:
    - features de texto
    - features numéricas tabulares
    - metadata categórica
    """

    def __init__(
        self,
        text_column: str,
        numeric_columns: list,
        categorical_columns: list,
        label_column: str
    ):
        self.text_column = text_column
        self.numeric_columns = numeric_columns
        self.categorical_columns = categorical_columns
        self.label_column = label_column

    def build_pipeline(self):

        # -------------------------
        # PIPELINE DE TEXTO
        # -------------------------

        tokenizer = Tokenizer(
            inputCol=self.text_column,
            outputCol="tokens"
        )

        stopwords = StopWordsRemover(
            inputCol="tokens",
            outputCol="clean_tokens"
        )

        hashing_tf = HashingTF(
            inputCol="clean_tokens",
            outputCol="bow_features",
            numFeatures=5000
        )

        idf = IDF(
            inputCol="bow_features",
            outputCol="text_features"
        )

        # -------------------------
        # PIPELINE CATEGÓRICO
        # -------------------------

        indexers = [
            StringIndexer(
                inputCol=col,
                outputCol=f"{col}_index",
                handleInvalid="keep"
            )
            for col in self.categorical_columns
        ]

        encoders = [
            OneHotEncoder(
                inputCol=f"{col}_index",
                outputCol=f"{col}_onehot"
            )
            for col in self.categorical_columns
        ]

        # -------------------------
        # PIPELINE NUMÉRICO
        # -------------------------

        numeric_vector = VectorAssembler(
            inputCols=self.numeric_columns,
            outputCol="numeric_features"
        )

        scaler = StandardScaler(
            inputCol="numeric_features",
            outputCol="scaled_numeric_features"
        )

        # -------------------------
        # CONCATENACIÓN MULTIMODAL
        # -------------------------

        final_features = VectorAssembler(
            inputCols=[
                "text_features",
                "scaled_numeric_features",
                *[f"{col}_onehot" for col in self.categorical_columns]
            ],
            outputCol="features"
        )

        # -------------------------
        # MODELO
        # -------------------------

        model = LogisticRegression(
            featuresCol="features",
            labelCol=self.label_column,
            maxIter=50
        )

        stages = (
            [tokenizer, stopwords, hashing_tf, idf] +
            indexers +
            encoders +
            [numeric_vector, scaler, final_features, model]
        )

        pipeline = Pipeline(stages=stages)

        return pipeline

# ---------------------------
# Ejemplo de uso
# ---------------------------

def train_multimodal_model(df: DataFrame):

    pipeline_builder = MultimodalFeaturePipeline(
        text_column="review_text",
        numeric_columns=["price"],
        categorical_columns=["meal_type"],
        label_column="rating"
    )

    pipeline = pipeline_builder.build_pipeline()

    model = pipeline.fit(df)

    return model
```

### Anti-Patrón

#### 1. Mezclar datos crudos sin representación

❌ Incorrecto

```
model(text_raw + image_raw + metadata)
```

Cada modalidad debe tener su pipeline.

#### 2. Un único pipeline para todas las modalidades

❌

```
single_feature_engineering_block
```

Esto rompe modularidad.

#### 3. Ignorar metadata contextual

Si existen variables contextuales relevantes:

```
time
weather
location
device
```

deben incorporarse al modelo.

#### 4. Usar únicamente una representación de señales complejas

❌ solo embeddings
❌ solo bag-of-words

El documento recomienda evaluar **múltiples representaciones simultáneas**.

#### 5. Crear vectores extremadamente grandes sin control

Concatenar muchas modalidades puede producir vectores gigantes.

Evitar:

```
vocabularios gigantes
embeddings sin reducción
concatenaciones masivas
```

---

## Transform

### Qué Es

Patrón arquitectónico que resuelve el sesgo entre entrenamiento y servicio (*training-serving skew*) capturando explícitamente las transformaciones de datos. Separa estrictamente los *inputs* (datos crudos) de los *features* (representaciones numéricas usadas por el modelo). Almacena la lógica de transformación y los artefactos (ej. medias, varianzas, vocabularios) dentro del grafo del modelo o pipeline serializado , garantizando que en producción se apliquen exactamente las mismas operaciones deterministas.

### Cuándo Usarlo

* SI las entradas crudas del modelo difieren de las características numéricas finales requeridas para la computación.

* SI el preprocesamiento requiere transformaciones a nivel de dataset (dataset-level) que dependen de un paso completo por los datos para calcular estadísticas globales (ej. escalado con media/varianza).

* SI se necesita asegurar la reproducibilidad de las transformaciones de ingeniería de características sin depender de código externo en el cliente de inferencia.

### Reglas Arquitectónicas

1. **Desacoplamiento Input/Feature**: Diseñar el modelo para que la firma de entrada (*input signature*) acepte únicamente los datos crudos.

2. **Serialización Conjunta**: Agrupar los transformadores lógicos y estadísticos junto con el estimador de Machine Learning en un único artefacto exportable.

3. **Uso de Pipelines Nativos**: En ecosistemas distribuidos, utilizar contenedores de etapas (*stages*) como `pyspark.ml.Pipeline` para encadenar las fases de extracción, transformación y predicción.
4. **Captura de Artefactos**: Para transformaciones a nivel de dataset, asegurar que los parámetros calculados (ej. límites de *buckets*, componentes principales) se congelen tras el entrenamiento y se apliquen estáticamente en la inferencia.

### Plantilla PySpark

```python
from pyspark.ml import Pipeline, PipelineModel
from pyspark.ml.feature import StringIndexer, StandardScaler, VectorAssembler
from pyspark.ml.regression import LinearRegression
from pyspark.sql import DataFrame

class TransformPatternPipeline:
    """
    Implementa el Transform Pattern usando pyspark.ml.Pipeline.
    Garantiza que la lógica de transformación y los artefactos estadísticos
    se serialicen junto con el modelo predictivo para inferencia cruda.
    """
    def __init__(self, cat_cols: list, num_cols: list, label_col: str):
        self.cat_cols = cat_cols
        self.num_cols = num_cols
        self.label_col = label_col

    def build_and_train(self, df_raw_train: DataFrame) -> PipelineModel:
        stages = []

        # 1. Transformaciones de nivel Dataset (Requieren pasadas por los datos y guardan estado)
        indexed_cols = [c + "_idx" for c in self.cat_cols]
        for col, idx_col in zip(self.cat_cols, indexed_cols):
            # StringIndexer guarda el vocabulario (artefacto)
            stages.append(StringIndexer(inputCol=col, outputCol=idx_col, handleInvalid="keep"))

        # 2. Ensamblado de características numéricas
        assembler_num = VectorAssembler(inputCols=self.num_cols, outputCol="raw_num_features")
        stages.append(assembler_num)

        # 3. Escalado estadístico (guarda media y varianza como artefactos)
        scaler = StandardScaler(inputCol="raw_num_features", outputCol="scaled_num_features",
                                withStd=True, withMean=True)
        stages.append(scaler)

        # 4. Ensamblaje final de todos los features
        final_assembler = VectorAssembler(
            inputCols=indexed_cols + ["scaled_num_features"],
            outputCol="model_features"
        )
        stages.append(final_assembler)

        # 5. Estimador ML
        lr = LinearRegression(featuresCol="model_features", labelCol=self.label_col)
        stages.append(lr)

        # 6. Agrupación en Pipeline (Implementación del Transform Pattern)
        pipeline = Pipeline(stages=stages)

        # El método fit() calcula y congela todos los artefactos de transformación
        pipeline_model = pipeline.fit(df_raw_train)

        return pipeline_model

# Ejemplo de uso (entrenamiento):
# transform_pipeline = TransformPatternPipeline(cat_cols=["station_name"], num_cols=["hour"], label_col="duration")
# saved_model = transform_pipeline.build_and_train(raw_training_data)
# saved_model.save("/path/to/model_registry/v1")

# Ejemplo de uso (serving e inferencia; recibe datos crudos):
# loaded_model = PipelineModel.load("/path/to/model_registry/v1")
# predictions = loaded_model.transform(raw_inference_data)

```

### Anti-Patrón

* NO aplicar lógica de transformación usando scripts de Pandas o R previos a la carga de datos en Spark si esa lógica no se va a exportar junto con el modelo.

* NO obligar al sistema cliente (REST API o consumidor Batch) a realizar cálculos como *One-Hot Encoding* o escalado matemático antes de invocar la inferencia.

* NO utilizar valores fijos (hardcoded) para transformaciones que deben derivarse estadísticamente de los datos en entornos distribuidos.

---

## Repeatable Splitting

### Qué Es

Patrón de arquitectura que utiliza una función hash determinista sobre una columna específica para dividir grandes volúmenes de datos en conjuntos de entrenamiento, validación y prueba.  Su objetivo es garantizar la reproducibilidad exacta de las particiones independientemente del lenguaje o la semilla aleatoria, y evitar la fuga de datos (*data leakage*) agrupando obligatoriamente las filas correlacionadas dentro de la misma partición.

### Cuándo Usarlo

* SI las filas del dataset presentan correlaciones naturales (ej. vuelos de un mismo día, múltiples reseñas de un mismo usuario, lecturas continuas de un dispositivo).

* SI se requiere que el *split* sea reproducible en diferentes ejecuciones, *frameworks* o lenguajes sin depender del estado global de un generador de números aleatorios.

* SI se ejecutan técnicas iterativas como validación cruzada, *bootstrapping* o *hyperparameter tuning*, donde comparar modelos exige evaluarlos exactamente sobre el mismo conjunto de prueba en cada iteración.

### Reglas Arquitectónicas

1. **Identificar columna correlacional:** Seleccionar una columna (o concatenar múltiples para un *feature cross*) que capture la relación entre filas dependientes (ej. `date`, `user_id`, `session_id`).

2. **Aplicar Hash Determinista:** Calcular el hash de la columna seleccionada y usar una operación matemática de módulo (ej. módulo 10) para asignar cada registro a un *bucket* específico.

3. **Excluir del modelado:** No utilizar la columna empleada para realizar el *split* como una variable predictiva (*feature*) de entrada del modelo, ya que el modelo no verá el 100% de los valores posibles durante el entrenamiento.

4. **Validar cardinalidad:** Asegurar que la columna tenga al menos de 3 a 5 veces más valores únicos que el denominador utilizado en la operación de módulo, garantizando una distribución estadística viable.

5. **Verificar paridad:** Comprobar que la distribución de la etiqueta (*label*) objetivo y otras *features* clave sea similar entre entrenamiento, validación y prueba.

6. **Priorizar división secuencial en Time-Series:** Si el modelo predice series temporales, clima o detección de fraude reactivo, ignorar este patrón y realizar divisiones secuenciales/cronológicas para evaluar el comportamiento futuro correctamente.

### Plantilla PySpark

```python
import pyspark.sql.functions as F
from pyspark.sql import DataFrame
from typing import Dict, List

def apply_repeatable_splitting(
    df: DataFrame,
    split_cols: List[str],
    num_buckets: int = 100,
    train_ratio: int = 80,
    val_ratio: int = 10
) -> Dict[str, DataFrame]:
    """
    Aplica el patrón Repeatable Splitting en PySpark usando hash determinista nativo.

    Args:
        df: DataFrame de entrada.
        split_cols: Lista de columnas correlacionales a usar para el hash (ej. ["user_id", "date"]).
        num_buckets: Denominador para la operación módulo (ej. 100 para granularidad de 1%).
        train_ratio: Porcentaje asignado a entrenamiento (0 a num_buckets).
        val_ratio: Porcentaje asignado a validación.

    Returns:
        Diccionario con DataFrames 'train', 'val' y 'test'.
    """

    # REGLA 1: Concatenar columnas si hay múltiples (Feature Cross)
    if len(split_cols) > 1:
        concat_col = F.concat_ws("_", *[F.col(c) for c in split_cols])
    else:
        concat_col = F.col(split_cols[0])

    # REGLA 2: Usar `xxhash64` + `pmod` para un split portable y determinista
    normalized_key = F.coalesce(concat_col.cast("string"), F.lit("__NULL__"))
    hashed_df = df.withColumn(
        "hash_bucket",
        F.pmod(F.xxhash64(normalized_key), F.lit(num_buckets))
    )

    # Lógica de asignación de particiones basada en umbrales matemáticos
    val_threshold = train_ratio + val_ratio

    train_df = hashed_df.filter(F.col("hash_bucket") < train_ratio).drop("hash_bucket")

    val_df = hashed_df.filter(
        (F.col("hash_bucket") >= train_ratio) &
        (F.col("hash_bucket") < val_threshold)
    ).drop("hash_bucket")

    test_df = hashed_df.filter(F.col("hash_bucket") >= val_threshold).drop("hash_bucket")

    # REGLA 3: Es responsabilidad del pipeline asegurar que 'split_cols' no entren al modelo
    return {
        "train": train_df,
        "val": val_df,
        "test": test_df
    }

```

### Anti-Patrón

* NO dividir el dataset utilizando funciones de generación de números aleatorios (ej. `np.random.rand()` o `.randomSplit()` en Spark) cuando existan filas correlacionadas; esto destruye la validez del modelo por fuga de información (*leakage*).

* NO realizar este particionamiento estadístico aleatorio *después* de haber generado *embeddings* o pre-entrenado *autoencoders* sobre el corpus entero; la partición debe ser estrictamente el primer paso del *pipeline*.

* NO concatenar operaciones de módulo redundantes al submuestrear (ej. filtrar 1 de cada 70 filas con `MOD(x, 70) == 0` y luego particionar intentando usar `MOD(x, 10) < 8`), porque los divisores se solapan y arruinan la selección.

* NO utilizar la misma columna correlacional con la que se hizo el split de los datos como variable predictiva o de entrada dentro del grafo de Machine Learning.

---

## Bridged Schema

### Qué Es

El patrón **Bridged Schema** proporciona mecanismos para adaptar datos de entrenamiento procedentes de un esquema original antiguo a un esquema de datos nuevo y mejorado. Permite utilizar la mayor cantidad posible de datos nuevos, pero aumentándolos con datos antiguos transformados para mejorar la precisión del modelo. Este patrón actúa como un puente temporal mientras se recolecta suficiente volumen del nuevo esquema para entrenar un modelo de reemplazo completo.

### Cuándo Usarlo

* SI un proveedor de datos mejora su flujo de entrada (ej. mayor granularidad en categorías), pero la cantidad de datos con el nuevo esquema es insuficiente para un entrenamiento robusto.

* SI la nueva información es extremadamente valiosa y ya está disponible en producción para el sistema de predicción, por lo que se desea integrar en el modelo lo antes posible.

* SI se introducen nuevas características (*features*) o aumenta la precisión de las existentes (ej. más decimales o niveles geográficos) y se requiere retro-compatibilidad en el dataset de entrenamiento.

* SI la calidad del modelo entrenado solo con datos nuevos es deficiente debido a la falta de escala.

### Reglas Arquitectónicas

1. **Imputación Estática:** Se recomienda transformar los datos antiguos utilizando las probabilidades a priori de las nuevas clases estimadas a partir de los datos nuevos disponibles.

2. **Representación de Categorías:** Las variables categóricas puenteadas en el esquema antiguo deben representarse como vectores de probabilidad (basados en su frecuencia en los datos nuevos) en lugar de una clase única, mientras que los datos nuevos mantienen su codificación *one-hot* real.

3. **Aislamiento de Evaluación:** El dataset de evaluación debe consistir exclusivamente en ejemplos que sigan el esquema nuevo; nunca debe contener ejemplos antiguos puenteados.

4. **Tuning de Aumentación:** La cantidad de ejemplos antiguos a incluir es un hiperparámetro que debe ajustarse mediante experimentación para encontrar el punto donde la métrica de evaluación deja de mejorar.

5. **Reglas de Imputación para Nuevos Features:**
* **Numéricos:** Usar la media para distribuciones normales o la mediana para distribuciones sesgadas con valores atípicos.

* **Categóricos:** Usar la mediana si son ordenables o la moda si no lo son.

* **Booleanos:** Usar la frecuencia de aparición del valor "verdadero" en el dataset nuevo.

6. **Control de Overfitting:** Debido a que el set de evaluación se usa para validar el valor del puente, se deben evitar técnicas como *early stopping* o *checkpoint selection*; en su lugar, utilizar regularización estricta.

### Plantilla PySpark

```python
import pyspark.sql.functions as F
from pyspark.sql import SparkSession, DataFrame
from pyspark.ml.linalg import Vectors, VectorUDT

class BridgedSchemaOrchestrator:
    """
    Implementación PySpark del patrón Bridged Schema.
    Transforma datos antiguos (esquema simplificado) para que coincidan
    con el esquema granular nuevo mediante imputación estática probabilística.
    """
    def __init__(self, spark: SparkSession):
        self.spark = spark

    def bridge_categorical_feature(self, old_df: DataFrame, new_df: DataFrame,
                                 target_col: str, subcategories: list) -> DataFrame:
        """
        Regla Arquitectónica 1 & 2: Imputación estática basada en
        probabilidades a priori del dataset nuevo.
        """
        # 1. Calcular frecuencias del esquema nuevo (Prior Probabilities)
        total_new = new_df.count()
        # Estimación de frecuencias relativas para las nuevas subcategorías
        priors = (
            new_df.groupBy(target_col)
            .count()
            .withColumn("prob", F.col("count") / total_new)
            .collect()
        )

        # Mapeo de subcategoría a su probabilidad estática
        prob_map = {row[target_col]: row["prob"] for row in priors}

        # 2. Crear el vector estático de imputación (Bridged Vector)
        # El orden debe coincidir con el ensamblador de características final
        bridged_vector = [prob_map.get(sub, 0.0) for sub in subcategories]

        # 3. Aplicar a los datos antiguos
        # Nota: Se asume que el dato antiguo tenía un valor genérico (ej. 'Card')
        return old_df.withColumn(
            target_col + "_vector",
            F.lit(bridged_vector)
        )

    def prepare_augmented_training_set(self, old_bridged_df: DataFrame,
                                    new_train_df: DataFrame,
                                    num_bridged_samples: int) -> DataFrame:
        """
        Regla Arquitectónica 3 & 4: Unión de datasets para entrenamiento
        con volumen controlado de datos antiguos.
        """
        # Tuning del volumen de aumentación (Regla 4)
        sampled_old = old_bridged_df.limit(num_bridged_samples)

        # El dataset de evaluación NO se incluye aquí (Regla 3)
        augmented_train = sampled_old.unionByName(new_train_df, allowMissingColumns=True)

        return augmented_train

# Ejemplo de uso:
# spark = SparkSession.builder.getOrCreate()
# orchestrator = BridgedSchemaOrchestrator(spark)
#
# # 'payment_type' pasó de ['Cash', 'Card'] a ['Cash', 'Gift', 'Debit', 'Credit']
# sub_types = ['Cash', 'Gift', 'Debit', 'Credit']
# old_bridged = orchestrator.bridge_categorical_feature(old_data, new_data, "payment_type", sub_types)
# training_set = orchestrator.prepare_augmented_training_set(old_bridged, new_train_data, num_bridged_samples=20000)

```

### Anti-Patrón

* NO utilizar el enfoque de **Union Schema** (mantener categorías viejas y nuevas como valores independientes), ya que el valor antiguo nunca se presentará en el tiempo de predicción, invalidando esos ejemplos.

* NO incluir datos antiguos puenteados en los conjuntos de validación o prueba; esto produce métricas de rendimiento engañosas sobre el esquema de producción real.

* NO implementar el método de **Cascade** (entrenar un modelo para predecir el valor faltante) a menos que la imputación estática falle, debido a su excesiva complejidad operativa.

* NO ignorar el ajuste del número de ejemplos puenteados; usar demasiados datos antiguos puede diluir la señal de los datos nuevos más precisos.

---

## Feature Store

### Qué Es

El patrón **Feature Store** desacopla el proceso de creación de características del desarrollo de los modelos que las utilizan. Consiste en un repositorio centralizado que almacena y documenta conjuntos de características, actuando como interfaz entre los pipelines de ingeniería de datos y los flujos de trabajo de ciencia de datos. Se caracteriza por soportar dos modos de acceso: uno de alto rendimiento para entrenamiento (*batch*) y otro de ultra baja latencia para inferencia (*online*).

### Cuándo Usarlo

* **SI** las características se recrean repetidamente de forma redundante entre diferentes proyectos o equipos, desperdiciando tiempo y recursos.

* **SI** existe un riesgo elevado de *training-serving skew* debido a que los pipelines de preprocesamiento offline difieren de los utilizados en producción.

* **SI** la organización requiere una gobernanza de datos estricta sobre cómo se computan características a partir de datos sensibles.

* **SI** se necesita gestionar características complejas que involucran agregaciones temporales (ej. pedidos en el último mes) o procesos costosos (ej. *embeddings*).

* **SI** la infraestructura debe manejar simultáneamente terabytes de datos históricos y respuestas de milisegundos para aplicaciones en tiempo real.

### Reglas Arquitectónicas

1. **Dualidad de Almacenamiento**: Implementar un almacén *online* (ej. Redis o Cassandra) para acceso de baja latencia y un almacén *offline* o histórico (ej. BigQuery o Hive) para entrenamiento masivo.

2. **Modelado por Entidades**: Definir las características en relación con "entidades" (identificadores únicos como `customer_id` o `product_id`) que sirvan como claves de búsqueda y unión.

3. **Consistencia de Pipeline**: Utilizar motores de procesamiento distribuido como **Spark** o Beam para asegurar que la misma lógica de transformación alimente tanto el almacén *online* como el *offline*.

4. **Registro y Metadatos**: Mantener una capa de metadatos que registre versiones, esquemas, fuentes y documentación para facilitar el descubrimiento de características.

5. **Uniones Correctas en el Tiempo**: El sistema debe garantizar uniones de "punto en el tiempo" (*point-in-time joins*) al recuperar datos históricos para evitar la fuga de etiquetas (*label leakage*).

### Plantilla PySpark

```python
from pyspark.sql import SparkSession, DataFrame
import pyspark.sql.functions as F
from pyspark.sql.window import Window
from typing import List

class PySparkFeatureEngineeringPipeline:
    """
    Pipeline de ingeniería de características distribuido diseñado para
    alimentar un Feature Store. Se enfoca en el cálculo de entidades y
    agregaciones temporales consistentes.
    """
    def __init__(self, spark: SparkSession):
        self.spark = spark

    def compute_taxi_features(self, raw_trips_df: DataFrame) -> DataFrame:
        """
        Regla Arquitectónica 2: Definir características basadas en entidades (taxi_id).
        Regla Arquitectónica 3: Lógica distribuida para batch/streaming.
        """
        # Limpieza y preparación básica
        base_df = raw_trips_df.filter(F.col("taxi_id").isNotNull()) \
                              .withColumn("timestamp", F.to_timestamp("pickup_datetime"))

        # Definición de ventana temporal por entidad (taxi_id)
        window_spec = Window.partitionBy("taxi_id").orderBy("timestamp") \
                            .rangeBetween(Window.unboundedPreceding, 0)

        # Cálculo de características agregadas (ej. promedios históricos)
        feature_df = base_df.withColumn(
            "avg_fare_per_taxi",
            F.avg("fare_amount").over(window_spec)
        ).withColumn(
            "total_trips_per_taxi",
            F.count("fare_amount").over(window_spec)
        )

        return feature_df.select(
            "taxi_id",
            "timestamp",
            "avg_fare_per_taxi",
            "total_trips_per_taxi",
            "pickup_latitude",
            "pickup_longitude"
        )

    def ingest_to_offline_store(self, feature_df: DataFrame, table_name: str):
        """
        Regla Arquitectónica 1: Almacenamiento histórico para entrenamiento (High Throughput).
        """
        feature_df.write \
            .mode("overwrite") \
            .format("parquet") \
            .partitionBy("taxi_id") \
            .saveAsTable(table_name)

    def sync_to_online_store(self, feature_df: DataFrame, redis_options: dict):
        """
        Regla Arquitectónica 1: Sincronización a almacén de baja latencia (Low Latency).
        """
        # Simulación de carga a un Key-Value store como Redis para servir en <10ms
        # Se toma solo el último estado por entidad para el almacén online
        latest_features = feature_df.groupBy("taxi_id").agg(
            F.last("avg_fare_per_taxi").alias("avg_fare_per_taxi"),
            F.last("total_trips_per_taxi").alias("total_trips_per_taxi")
        )

        # En producción, se usaría un conector específico (ej. spark-redis)
        print(f"Sincronizando {latest_features.count()} entidades al almacén online...")
        # latest_features.write.format("org.apache.spark.sql.redis").options(**redis_options).save()

# Ejemplo de orquestación
# spark = SparkSession.builder.appName("FeatureStoreIngest").getOrCreate()
# pipeline = PySparkFeatureEngineeringPipeline(spark)
# features = pipeline.compute_taxi_features(raw_data)
# pipeline.ingest_to_offline_store(features, "feature_store_taxi_historical")

```

### Anti-Patrón

* **NO** crear características de forma ad-hoc en notebooks de experimentación que no puedan ser migradas directamente a un pipeline de producción centralizado.

* **NO** utilizar pipelines de transformación distintos para el entrenamiento y para la inferencia; esto garantiza la aparición de *training-serving skew*.

* **NO** ignorar la dimensión temporal; recuperar características históricas sin considerar la marca de tiempo exacta del evento provoca fuga de datos (*data leakage*).

* **NO** acoplar la creación de características al entorno de software específico del modelo (VM o librerías locales), lo que impide la reutilización por parte de otros equipos.

* **NO** intentar usar una única base de datos para ambos casos de uso si esta no puede escalar a terabytes y responder simultáneamente con latencias menores a 10ms.

---

---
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

---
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

---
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

---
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

---
# Sinergias entre Patrones

Combinaciones de patrones cuando una sola técnica no cubre por completo el problema de diseño.

## Contenido

- Sinergia: FEATURE CROSS + EMBEDDINGS
- Sinergia: KEYED PREDICTIONS + BATCH SERVING
- Sinergia: HASHED FEATURE + REPEATABLE SPLITTING
- Matriz de sinergias: PATTERNS BY USE CASE ("MEAL PLANS")

---

## Sinergia: FEATURE CROSS + EMBEDDINGS

### Lógica de Enrutamiento

* **SI** el modelo tiene una complejidad insuficiente para aprender relaciones no lineales entre características por separado.

* **SI** al realizar el cruce de características (*Feature Cross*) la cardinalidad resultante es masiva (explosión combinatoria), **ENTONCES** envolver el resultado en una capa de *Embedding*.

### Reglas de Integración

1. **Densificación Post-Cruce:** El *Feature Cross* genera un espacio disperso (*sparse*); la capa de *Embedding* debe transformar esta interacción en una representación densa de baja dimensión antes de pasar a las capas ocultas.

2. **Dimensionamiento dinámico:** La dimensión del *embedding* resultante debe ser proporcional a la cardinalidad del cruce, idealmente determinada mediante el patrón de *Hyperparameter Tuning*.

### Plantilla de Orquestación PySpark

```python
from pyspark.ml.feature import Interaction, VectorAssembler

def orchestrate_cross_and_embedding(df, col_a, col_b):
    """
    Orquestación: Cruce de interacciones para posterior representación densa.
    """
    # 1. Crear interacción (Feature Cross)
    # REGLA: Spark genera un vector de interacción que debe ser mapeado
    # a un índice para que el modelo (downstream) aplique el Embedding.
    interaction = Interaction(inputCols=[col_a, col_b], outputCol="crossed_feature")

    # REGLA: En entornos MLOps, este vector resultante se pasa a un
    # framework de DL (TF/PyTorch) donde reside la capa de Embedding.
    return interaction.transform(df)

```

### Anti-Patrón de Integración

* **NO** intentar realizar el cruce sobre *Embeddings* ya calculados; el cruce debe ser sobre las variables categóricas originales o sus índices.

---

## Sinergia: KEYED PREDICTIONS + BATCH SERVING

### Lógica de Enrutamiento

* **SI** se utiliza infraestructura de procesamiento distribuido para inferencia asíncrona sobre volúmenes masivos de datos (*Batch Serving*).

* **SI** el framework de procesamiento (ej. Spark) no garantiza el orden de salida, **ENTONCES** es obligatorio inyectar un *Keyed Prediction*.

### Reglas de Integración

1. **Pass-through de Clave:** El pipeline de *Batch Serving* debe aceptar una columna de ID que no participe en la inferencia pero que se propague hasta el sumidero (*sink*) de datos.

2. **Join de Reconciliación:** Utilizar la clave para unir las predicciones desordenadas con los metadatos originales del cliente si es necesario.

### Plantilla de Orquestación PySpark

```python
def orchestrate_batch_keyed_inference(df, key_col, model_udf):
    """
    Sincroniza el procesamiento masivo desordenado con la trazabilidad de la entrada.
    """
    # REGLA: El UDF de inferencia debe devolver un Struct(key, prediction)
    # para asegurar que el motor de ejecución distribuida no pierda la relación.
    inference_df = df.withColumn("output", model_udf(F.col("features"), F.col(key_col)))

    # REGLA: Persistir con la clave para permitir joins asíncronos posteriores.
    inference_df.select(f"output.{key_col}", "output.prediction") \
        .write.mode("overwrite").parquet("gs://serving_path/predictions")

```

### Anti-Patrón de Integración

* **NO** confiar en el orden de las filas del DataFrame tras una operación de *Batch Serving*; sin una clave explícita, los datos están técnicamente "corruptos" para el cliente.

---

## Sinergia: HASHED FEATURE + REPEATABLE SPLITTING

### Lógica de Enrutamiento

* **SI** se utiliza el algoritmo de hash (Farm Fingerprint) para manejar el vocabulario incompleto y la cardinalidad (*Hashed Feature*).

* **ENTONCES** usar la misma lógica de hash para el particionado determinista de los datos (*Repeatable Splitting*).

### Reglas de Integración

1. **Consistencia Algorítmica:** Se debe emplear exactamente la misma función de hash y semilla (si aplica) en ambos patrones para asegurar que el modelo sea evaluado bajo las mismas condiciones de representación.

2. **Determinismo:** El *split* debe ser una función de la columna que captura la correlación, la cual suele ser la misma que se somete a *hashing* para el modelo.

### Plantilla de Orquestación PySpark

```python
import pyspark.sql.functions as F

def orchestrate_consistent_hashing(df, shared_col):
    """
    Garantiza que la representación de la feature y el split del dataset
    compartan la misma base determinista.
    """
    # REGLA: `xxhash64` + `pmod` como base portable y determinista de ambos patrones
    normalized_key = F.coalesce(F.col(shared_col).cast("string"), F.lit("__NULL__"))
    df_hashed = df.withColumn(
        "hash_base",
        F.pmod(F.xxhash64(normalized_key), F.lit(10_000))
    )

    # 1. Feature Representation (Hashed Feature logic)
    # 2. Dataset Split (Repeatable Splitting logic)
    train_df = df_hashed.filter((F.col("hash_base") % 10) < 8)

    return train_df

```

### Anti-Patrón de Integración

* **NO** usar diferentes algoritmos de hash para el *feature engineering* y para el *data splitting* en el mismo flujo de trabajo.

---

---

## Matriz de sinergias: PATTERNS BY USE CASE ("MEAL PLANS")

Esta sección instruye al generador sobre qué sub-conjuntos de patrones invocar según el dominio del problema:

| Caso de Uso | Stack de Patrones Requerido [cite] |
| --- | --- |
| **NLU (Texto)** | Embeddings + Hashed Feature + Neutral Class + Multimodal Input + Transfer Learning + Two-Phase Predictions + Cascade + Windowed Inference

 |
| **Computer Vision** | Reframing + Neutral Class + Multimodal Input + Transfer Learning + Embeddings + Multilabel + Cascade + Two-Phase Predictions

 |
| **Predictive Analytics** | Feature Store + Feature Cross + Embeddings + Ensemble + Transform + Reframing + Cascade + Multilabel + Neutral Class + Windowed Inference + Batch Serving

 |
| **IoT Analytics** | Feature Store + Transform + Reframing + Hashed Feature + Cascade + Neutral Class + Two-Phase Predictions + Stateless Serving Function + Windowed Inference

 |
| **RecSys** | Embeddings + Ensemble + Multilabel + Transfer Learning + Feature Store + Hashed Feature + Reframing + Transform + Windowed Inference + Two-Phase Predictions + Neutral Class + Multimodal Input + Batch Serving

 |
| **Fraud & Anomaly** | Rebalancing + Feature Cross + Embeddings + Ensemble + Two-Phase Predictions + Transform + Feature Store + Cascade + Neutral Class + Reframing

 |

---
