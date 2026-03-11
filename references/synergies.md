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
