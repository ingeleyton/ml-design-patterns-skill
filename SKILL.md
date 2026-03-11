---
name: ml-design-patterns
description: Patrones de diseño de Machine Learning para seleccionar, comparar y aplicar decisiones de arquitectura en feature engineering, entrenamiento, serving, evaluación y MLOps. Usar cuando Codex necesite recomendar un patrón de ML, justificar trade-offs, adaptar reglas arquitectónicas a PySpark o combinar patrones como Feature Store, Batch Serving, Transfer Learning, Model Versioning, Fairness Lens o Fully Automated MLOps Orchestration.
---

# ML Design Patterns

## Resumen

Usar esta skill como guía de decisión para problemas de arquitectura de ML, especialmente cuando la conversación pide elegir patrones, explicar por qué aplican, comparar alternativas o adaptar plantillas PySpark.

Priorizar las referencias temáticas en `references/` y usar `references/ml-design-patterns-corpus.md` solo como respaldo completo cuando una sección no esté clara o haga falta revisar la fuente consolidada.

## Flujo de Trabajo

1. Identificar la etapa principal del problema: features, modelado, entrenamiento, serving, evaluación o MLOps.
2. Abrir `references/00-overview.md` si hace falta ubicar rápidamente el archivo temático correcto.
3. Cargar solo el `references/*.md` temático relevante y, si aplica, `references/synergies.md`.
4. Consultar `references/ml-design-patterns-corpus.md` solo como fallback para validar contexto adicional o recuperar material no curado todavía.
5. Responder con el patrón recomendado, el problema que resuelve, los trade-offs y las reglas arquitectónicas que sí cambian la implementación.
6. Adaptar la plantilla PySpark solo cuando el usuario pida diseño técnico o código.

## Referencias

### Vista general

- `references/00-overview.md`: mapa de navegación por etapa del ciclo de ML.

### Feature engineering y datos

- `references/feature-and-data-engineering.md`: hashing, embeddings, cruces, transforms, esquemas puente, splits reproducibles y feature store.

### Modelado y entrenamiento

- `references/modeling-and-training.md`: reframing, multilabel, ensembles, cascadas, desbalance, checkpoints, transfer learning, escalado distribuido y tuning.

### Serving e inferencia

- `references/serving-and-inference.md`: serving sin estado, batch inference, keyed predictions, two-phase predictions y windowed inference.

### Evaluación y monitoreo

- `references/evaluation-and-monitoring.md`: continued evaluation, heuristic benchmark, explainability y fairness.

### MLOps y orquestación

- `references/mlops-and-orchestration.md`: workflow pipeline, model versioning y fully automated MLOps orchestration.

### Composición de patrones

- `references/synergies.md`: integraciones entre patrones y matriz de combinaciones.

## Cómo Buscar

Usar `rg` sobre los references temáticos para evitar cargar el corpus completo cuando no haga falta.

```bash
rg -n "^## " references/00-overview.md references/*.md
rg -n "Hashed Feature|Embeddings|Feature Store" references/feature-and-data-engineering.md
rg -n "Transfer Learning|Hyperparameter Tuning|Cascade" references/modeling-and-training.md
rg -n "Batch Serving|Keyed Predictions|Windowed Inference" references/serving-and-inference.md
rg -n "Heuristic Benchmark|Explainable Predictions|Fairness Lens" references/evaluation-and-monitoring.md
rg -n "Workflow Pipeline|Model Versioning|Fully Automated MLOps Orchestration" references/mlops-and-orchestration.md
rg -n "Sinergia|Matriz de sinergias" references/synergies.md
```

## Reglas de Respuesta

- Recomendar el patrón por nombre explícito.
- Explicar primero el problema operativo que resuelve y luego el costo o trade-off.
- Citar solo las reglas arquitectónicas que afectan la decisión o la implementación.
- Si el caso toca varias etapas, proponer una composición de patrones en lugar de una sola pieza aislada.
- Si el corpus repite un patrón, sintetizar la versión más completa en vez de copiar una sola ocurrencia.
- Si el corpus contiene artefactos de extracción de texto, depurar el contenido antes de reutilizarlo como respuesta final o código.

## Recursos

- Leer primero `references/00-overview.md`.
- Preferir los `references/*.md` temáticos para el trabajo normal.
- Leer `references/ml-design-patterns-corpus.md` solo como fuente consolidada de respaldo.
