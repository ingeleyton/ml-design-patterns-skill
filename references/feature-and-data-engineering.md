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
