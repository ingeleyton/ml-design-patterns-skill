# ML Design Patterns

Skill para seleccionar, comparar y aplicar patrones de diseño de Machine Learning a lo largo del ciclo de vida completo: feature engineering, modelado, entrenamiento, serving, evaluación y MLOps. Convierte preguntas de arquitectura, trade-offs y diseño técnico en una recomendación accionable con patrón sugerido, justificación, reglas arquitectónicas y rutas de implementación en PySpark cuando aplica.

Repositorio público sugerido: `ingeleyton/ml-design-patterns-skill`  
Skill invocable: `$ml-design-patterns`

## Qué resuelve

Usa esta skill cuando necesites ayuda con:

- selección de patrones de diseño para sistemas de ML
- trade-offs entre alternativas de features, entrenamiento, serving y operación
- composición de varios patrones en una misma arquitectura
- decisiones sobre `Feature Store`, `Batch Serving`, `Transfer Learning`, `Model Versioning` o `Fairness Lens`
- adaptación de patrones a implementaciones PySpark
- diseño de pipelines de MLOps y automatización operativa

## Instalación recomendada

La forma más simple es instalarla directo desde GitHub:

```bash
npx skills add ingeleyton/ml-design-patterns-skill -g -y
```

Notas:

- `-g` instala la skill a nivel de usuario.
- `-y` evita prompts interactivos.
- No necesitas clonar el repo para usarla.
- Reemplaza `ingeleyton/ml-design-patterns-skill` por el repo público real cuando lo publiques.

## Si prefieres clonar el repo

Hay dos escenarios distintos y conviene no mezclarlos:

### Opción 1: clonar el repo y luego instalarlo con el CLI desde la copia local

Este flujo sigue usando `npx skills`, pero toma como origen tu clon local en vez de GitHub:

```bash
git clone https://github.com/ingeleyton/ml-design-patterns-skill.git
cd ml-design-patterns-skill
npx skills add . -g -y
```

Ventajas:

- el CLI detecta la skill desde la raíz del repo
- crea los enlaces o copias donde el agente los espera
- evita instalación manual por ruta

### Opción 2: clonar o copiar el repo manualmente, sin usar `npx skills`

En este caso tú eres quien debe poner la carpeta en la ruta de skills del agente.

Importante:

- el nombre de la skill es `ml-design-patterns`
- si haces instalación manual, la carpeta final que contiene `SKILL.md` debería llamarse `ml-design-patterns`
- mantén juntas estas rutas: `SKILL.md`, `agents/` y `references/`

## Instalación manual por sistema operativo

En macOS y Linux, `~` significa tu carpeta home.  
En Windows, el equivalente suele ser `$HOME` en PowerShell o `%USERPROFILE%` en CMD.

### macOS y Linux

#### Clonar directo en la carpeta global de Codex

```bash
mkdir -p ~/.codex/skills
git clone https://github.com/ingeleyton/ml-design-patterns-skill.git ~/.codex/skills/ml-design-patterns
```

#### Si ya clonaste el repo en otra ruta

Puedes enlazarlo con un symlink:

```bash
ln -s /ruta/a/ml-design-patterns-skill ~/.codex/skills/ml-design-patterns
```

Si no quieres usar symlink, copia la carpeta completa asegurándote de que el destino final sea `~/.codex/skills/ml-design-patterns`.

### Windows

#### Clonar directo en la carpeta global de Codex con PowerShell

```powershell
New-Item -ItemType Directory -Force "$HOME\.codex\skills" | Out-Null
git clone https://github.com/ingeleyton/ml-design-patterns-skill.git "$HOME\.codex\skills\ml-design-patterns"
```

#### Si ya clonaste el repo en otra ruta

Puedes crear un enlace simbólico desde PowerShell:

```powershell
New-Item -ItemType Directory -Force "$HOME\.codex\skills" | Out-Null
New-Item -ItemType SymbolicLink -Path "$HOME\.codex\skills\ml-design-patterns" -Target "C:\ruta\a\ml-design-patterns-skill"
```

Notas:

- en Windows, crear symlinks puede requerir Developer Mode o permisos de administrador
- si prefieres evitar symlinks, copia el contenido del repo a `$HOME\.codex\skills\ml-design-patterns`

## Rutas manuales comunes por agente

Si no usas `npx skills`, estas son rutas globales útiles para instalación manual.

| Agente | macOS / Linux | Windows |
| --- | --- | --- |
| Codex | `~/.codex/skills/ml-design-patterns` | `%USERPROFILE%\.codex\skills\ml-design-patterns` |
| Claude Code | `~/.claude/skills/ml-design-patterns` | `%USERPROFILE%\.claude\skills\ml-design-patterns` |
| Cursor | `~/.cursor/skills/ml-design-patterns` | `%USERPROFILE%\.cursor\skills\ml-design-patterns` |
| Cline | `~/.agents/skills/ml-design-patterns` | `%USERPROFILE%\.agents\skills\ml-design-patterns` |
| Gemini CLI | `~/.gemini/skills/ml-design-patterns` | `%USERPROFILE%\.gemini\skills\ml-design-patterns` |
| GitHub Copilot | `~/.copilot/skills/ml-design-patterns` | `%USERPROFILE%\.copilot\skills\ml-design-patterns` |

Si tu agente soporta instalación por proyecto en vez de global, una ruta frecuente es:

```text
.agents/skills/ml-design-patterns
```

Ese patrón es útil cuando quieres que la skill viva junto al repositorio de trabajo y no a nivel global del usuario.

## Cómo usarla

Una vez instalada, invócala por nombre:

```text
Usa $ml-design-patterns para elegir el patrón correcto para este sistema de recomendación. Tengo features categóricas de alta cardinalidad, serving batch y necesidad de versionado de modelos.
```

También funciona bien para casos como:

```text
Usa $ml-design-patterns para revisar esta arquitectura de ML y proponer qué patrones aplicar entre Feature Store, Batch Serving, Keyed Predictions y Continued Model Evaluation.
```

```text
Usa $ml-design-patterns para convertir este problema de regresión con distribución bimodal en una solución de diseño más robusta y sugerir una implementación PySpark.
```

## Qué contexto conviene pasarle

Para obtener una respuesta útil, incluye:

- etapa del problema: features, entrenamiento, serving, evaluación o MLOps
- restricciones principales: latencia, costo, cardinalidad, explicabilidad, fairness, versionado o resiliencia
- stack técnico: PySpark, Spark SQL, TensorFlow, PyTorch, scikit-learn, batch o streaming
- patrón sospechado si ya tienes una hipótesis
- evidencia concreta: código, arquitectura actual, síntomas o trade-offs que necesitas resolver

## Qué devuelve

La skill está diseñada para responder con:

- patrón o combinación de patrones recomendada
- justificación técnica y trade-offs
- reglas arquitectónicas relevantes para la decisión
- referencias temáticas dentro de la base de conocimiento
- adaptación a PySpark cuando el caso requiere diseño técnico o código

## Qué incluye este repo

- [SKILL.md](./SKILL.md): workflow principal, reglas de navegación y contrato de respuesta
- [references/00-overview.md](./references/00-overview.md): mapa de navegación por etapa del ciclo de ML
- [references/feature-and-data-engineering.md](./references/feature-and-data-engineering.md): patrones de features, esquemas y transformaciones
- [references/modeling-and-training.md](./references/modeling-and-training.md): patrones de modelado y entrenamiento
- [references/serving-and-inference.md](./references/serving-and-inference.md): patrones de serving e inferencia
- [references/evaluation-and-monitoring.md](./references/evaluation-and-monitoring.md): patrones de evaluación, explicabilidad y equidad
- [references/mlops-and-orchestration.md](./references/mlops-and-orchestration.md): patrones de pipelines, versionado y operación
- [references/synergies.md](./references/synergies.md): combinaciones entre patrones
- [agents/openai.yaml](./agents/openai.yaml): metadata de interfaz para clientes compatibles

## Licencia

Este repositorio usa licencia [MIT](./LICENSE).

## Cómo se actualiza

Si instalaste la skill desde GitHub con `npx skills add`, puedes volver a correr el mismo comando cuando quieras refrescar la instalación.

Si clonaste el repo manualmente:

- si lo clonaste directo en la carpeta final del agente, actualízalo con `git pull` dentro de esa carpeta
- si usas un symlink, actualiza el repo original con `git pull`
- si copiaste archivos manualmente, tendrás que volver a copiar después de cada actualización

## Desarrollo local

Si quieres validar o probar la skill desde este repo:

```bash
npx skills-ref validate .
npx skills add . -g -y
```

## Antes de publicar

Para dejar el repo realmente listo para el mundo, te recomiendo completar estas piezas antes de hacerlo público:

- confirmar si quieres mantener la licencia `MIT`
- crear el repo público en GitHub y reemplazar `ingeleyton/ml-design-patterns-skill` en este README
- añadir topics del repo en GitHub como `ai-skill`, `codex-skill`, `machine-learning`, `mlops`, `pyspark`
- verificar que el repo público expone directamente `SKILL.md`, `agents/` y `references/` en la raíz

## Checklist final de publicación

1. Crear el repositorio público en GitHub, idealmente con nombre `ml-design-patterns-skill`.
2. Subir como raíz del repo el contenido actual de esta carpeta, sin envolverlo en otra carpeta adicional.
3. Reemplazar `ingeleyton/ml-design-patterns-skill` en este README por la ruta real del repositorio.
4. Verificar que [SKILL.md](./SKILL.md), [agents/openai.yaml](./agents/openai.yaml) y [references/00-overview.md](./references/00-overview.md) estén visibles desde la raíz del repo.
5. Añadir topics en GitHub como `ai-skill`, `codex-skill`, `machine-learning`, `mlops`, `pyspark` y `pyspark-ml`.
6. Probar instalación local con `npx skills add . -g -y`.
7. Probar instalación remota con `npx skills add ingeleyton/ml-design-patterns-skill -g -y` una vez publicado el repo.
8. Hacer una prueba de invocación real con `$ml-design-patterns` para confirmar que el agente detecta la skill y navega bien las referencias.
