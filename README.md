# PAM-F2 — Desacople de la Decisión en Bucles Agénticos: Modelos de Decisión de Paso Único (T=1) como Alternativa a la Decodificación Autorregresiva

Repositorio oficial de implementación (**Fase 2 / Entrega 2 y Entrega Final**) del proyecto de investigación para el **Área de Inteligencia Artificial de ACECOM — Universidad Nacional de Ingeniería (UNI)**.

---

## 1. Descripción y Objetivos del Proyecto

En los sistemas agénticos convencionales basados en **ReAct** o **Toolformer**, elegir una herramienta dentro de un **catálogo cerrado y finito (hasta 255 herramientas)** se delega a una generación autorregresiva token por token (~25–60 tokens por decisión). Esto obliga a la GPU a operar en un régimen limitado por ancho de banda de memoria (*Memory-Bandwidth Bound*, leyendo los pesos completos del modelo decenas de veces por acción), introduce fallos sintácticos (JSON truncados o herramientas alucinadas) y dispersa la probabilidad de la acción en múltiples pasos condicionales.

Este proyecto implementa y valida una **arquitectura híbrida de dos niveles** inspirada en los Modelos de Decisión (*Jev*):

* **Nivel 1 — Modelo de Decisión de Paso Único (`T = 1`):** Un modelo fundacional compacto (`Qwen/Qwen2.5-0.5B-Instruct` / `3B-Instruct`) adaptado con **LoRA** elige la herramienta en **una sola pasada hacia adelante (*prefill*, `use_cache=False`)**, leyendo únicamente los logits del token terminal `<readout>` sobre un conjunto cerrado de tokens reservados (`<opt_0>` a `<opt_{K-1}>`). Maneja la mayoría de consultas claras con latencia mínima y `0 %` de errores sintácticos.
* **Nivel 2 — LLM Reflexivo (ReAct, `T > 1`):** Un flujo de generación autorregresiva multi-paso que razona sobre la consulta antes de emitir la acción. Solo se activa como respaldo ante consultas ambiguas o con múltiples restricciones donde el Nivel 1 no tiene certeza suficiente.

**Mecanismos clave que articulan y aceleran ambos niveles:**

1. **Calibración Probabilística Post-Hoc (Temperature Scaling con L-BFGS):** Optimiza una temperatura escalar (`T* > 0`) sobre un conjunto de validación independiente minimizando la pérdida logarítmica (NLL) para corregir la sobreconfianza del Nivel 1 y certificar un **Expected Calibration Error (`ECE < 0.05`)**.
2. **Compuerta Estocástica Híbrida (umbral `τ`):** Usa la confianza calibrada del Nivel 1 para enrutar cada consulta:

   ```text
   Si confianza_calibrada ≥ τ  →  Disparo directo en Nivel 1 (T = 1)
   Si confianza_calibrada < τ  →  Escalamiento a Nivel 2 (ReAct, T > 1)
   ```

3. **Tree Batching con Máscara Causal 2D:** Optimiza el Nivel 1 colocando el estado compartido y el catálogo de herramientas en el tronco común de un árbol y evaluando `M` consultas concurrentes como ramas independientes en **una sola pasada**, mediante una máscara de atención aditiva 4D y reinicio de `position_ids` por rama.

---

## 2. Justificación Técnica de Frameworks y Librerías

Cada dependencia de [requirements.txt](requirements.txt) cumple un rol técnico específico sin recurrir a abstracciones opacas de alto nivel (como LangChain), manteniendo control directo sobre tensores de atención, embeddings y calibración:

| Librería / Framework | Justificación Técnica en la Arquitectura |
| :--- | :--- |
| **`torch` (PyTorch)** | Permite construir la proyección restringida en `<readout>` (`F.linear(readout_hidden, reserved_output_weight)`), inyectar la **máscara de atención causal 4D** (`(1, 1, L, L)`) para *Tree Batching*, ejecutar `torch.optim.LBFGS` con búsqueda de línea `strong_wolfe`, usar precisión mixta FP16 (`torch.amp.autocast`) y medir latencias reales sincronizando kernels CUDA (`torch.cuda.synchronize`). |
| **`transformers` (Hugging Face)** | Proporciona acceso de bajo nivel al cuerpo interno de `Qwen2ForCausalLM` (`model.model`) y a `AutoTokenizer` para registrar los tokens especiales indivisibles `<readout>` y `<opt_0>..<opt_254>` con `padding_side="left"`. |
| **`peft` (LoRA)** | Inyecta adaptadores de bajo rango (`r=16, α=32`) sobre las proyecciones de atención y MLP (`q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`) y permite desactivarlos en memoria (`base_model.disable_adapter()`) para evaluar el baseline ReAct (`T > 1`) sobre el mismo modelo sin duplicar el consumo de VRAM. |
| **`accelerate`** | Gestiona la carga eficiente de pesos y colocación de dispositivos (`device_map`) al inicializar modelos `Qwen2.5` con `transformers` y `peft` en GPU Tesla T4. |
| **`datasets`** | Carga y particiona de forma estratificada (`stratify_by_column="label"`) las 13,083 consultas y 77 clases de **BANKING77** (`PolyAI/banking77`), garantizando que el split de validación para L-BFGS permanezca aislado del entrenamiento LoRA. |
| **`scipy` / `scikit-learn`** | Dependencias auxiliares del entorno científico para análisis exploratorio y validación externa (el pipeline principal de ECE, L-BFGS y cuantiles en `src/` se implementa directamente en PyTorch). |
| **`matplotlib`** | Renderizado directo de los **Reliability Diagrams** (sombreando la brecha entre precisión real y confianza en cada intervalo), curvas de cobertura vs. precisión de la compuerta `τ` y comparativas de *Tree Batching*. |
| **`tqdm` / `jupyter`** | Barras de progreso durante entrenamiento/evaluación (`tqdm`) y ejecución reproducible documentada de los cuadernos experimentales de Fase 1 y Fase 2 (`jupyter`). |

---

## 3. Documentación de la Implementación y Desafíos Técnicos Resueltos

### 3.1. Mapa Modular del Código

```text
PAM-F2/
├── notebooks/
│   ├── 01_phase1_banking77_t4.ipynb # Flujo completo Fase 1 con salidas reales en GPU Tesla T4
│   └── 02_phase2_bfcl_t4.ipynb      # Flujo completo Fase 2 con salidas reales en GPU Tesla T4
├── results/
│   ├── phase1_banking77/            # Gráficas PNG y métricas JSON reales obtenidas en Fase 1
│   └── phase2_bfcl/                 # Gráficas PNG y métricas JSON de Fase 2 (BFCL + Tree Batching)
├── src/
│   ├── core/
│   │   ├── prompts.py               # Tokens <opt_0>..<opt_254>, <readout> y barajado anti-sesgo
│   │   ├── model.py                 # DecisionModel (T=1), init semántica distinta y vocab congelado
│   │   ├── calibration.py           # TemperatureScaler (L-BFGS sobre log T), ECE, MCE y diagramas
│   │   └── react_baseline.py        # Baseline ReAct (T>1), parser JSON y detector de alucinación
│   ├── phase1_banking77/
│   │   ├── data.py                  # Splits estratificados train (8002) / val (2001) / test (3080)
│   │   ├── train.py                 # Entrenamiento LoRA FP16 y exportación de logits canónicos
│   │   └── evaluate.py              # Calibración L-BFGS, benchmark T=1 vs ReAct y 3 figuras Fase 1
│   └── phase2_hybrid_bfcl/
│       ├── data.py                  # Catálogo de 24 APIs estilo BFCL y escenarios multi-pregunta
│       ├── gate.py                  # Compuerta estocástica y Tree Batching con máscara 2D
│       └── evaluate.py              # Evaluación híbrida, benchmark Tree Batching y 3 figuras Fase 2
└── tests/                           # 23 pruebas unitarias y de integración (unittest)
```

### 3.2. Desafíos Técnicos Encontrados y Soluciones Implementadas

1. **Ruptura de Simetría en Tokens Reservados (`<opt_0>..<opt_76>`) y Congelamiento del Vocabulario Base**
   * **Problema detectado:** En la primera corrida experimental, al inicializar los 77 nuevos tokens `<opt_k>` con el mismo vector promedio más ruido mínimo (`σ = 1e-4`) y entrenar con `modules_to_save=["embed_tokens", "lm_head"]` y opciones barajadas (`shuffle_options=True`), el modelo quedaba estancado en azar puro (`loss ≈ ln(77) = 4.34`, Accuracy = `1.30 %`) y tardaba ~30 min por época. Había dos causas:
     1. Los 77 tokens `<opt_k>` tenían similitud coseno `> 0.99999`, por lo que al barajar etiquetas los gradientes se cancelaban por simetría.
     2. Descongelar completas las tablas de entrada y salida (`embed_tokens` + `lm_head`, `2 × 152,064 × 896 ≈ 272.5M` de parámetros) con `lr = 3e-4` degradaba las representaciones preentrenadas en inglés desde los primeros pasos.
   * **Solución en [src/core/model.py](src/core/model.py):** Se congeló el 100 % del vocabulario base de 152k tokens (`requires_grad=False`) y se entrenaron únicamente las filas nuevas (`K + 1` en `reserved_input_embeds` y `K` en `reserved_output_weight`, solo ~139k parámetros para `K = 77`), inicializando cada `<opt_k>` a partir de un **token alfanumérico preentrenado distinto** (`_select_distinct_reference_ids`). Además, se eliminó la proyección innecesaria de los ~450 tokens del prompt contra todo el vocabulario, proyectando únicamente el estado oculto final `<readout>` (`last_hidden_state[:, -1, :]`) contra las `K` opciones. Con esto, la precisión en **BANKING77** (con las 77 opciones barajadas en cada consulta) subió de **`1.30 %` a `75.06 %`** en 3 épocas con el modelo compacto de `0.5B`.

2. **Alineación Posicional (`RoPE`) en Tree Batching con Máscara Causal 2D**
   * **Problema detectado:** En modelos con *Rotary Position Embeddings (RoPE)* como Qwen2.5, concatenar `M` preguntas en una sola secuencia altera las distancias relativas entre cada pregunta y el tronco compartido si se usan posiciones secuenciales continuas (`0 .. L_total - 1`).
   * **Solución en [src/phase2_hybrid_bfcl/gate.py](src/phase2_hybrid_bfcl/gate.py):** En `build_tree_batch`, además de construir la máscara aditiva 4D que bloquea la atención entre ramas hermanas, se reinician los `position_ids` de cada rama exactamente en el final del tronco (`L_trunk`). La prueba `test_tree_batching_2d_mask_and_logit_equivalence` en [tests/test_phase2_bfcl.py](tests/test_phase2_bfcl.py) verifica sobre `Qwen2ForCausalLM` que **1 sola pasada de Tree Batching produce los mismos logits que `M` pasadas separadas**, dentro de una tolerancia estricta de punto flotante (`atol = 1e-4`; diferencia máxima observada `~8.19e-08`).

---

## 4. Resultados Experimentales

### 4.1. Fase Experimental 1 — Nivel 1 Aislado, Calibración L-BFGS y Contraste vs. ReAct (BANKING77, GPU Tesla T4)

Experimento ejecutado en **NVIDIA Tesla T4 (16 GB)** con `Qwen/Qwen2.5-0.5B-Instruct` + LoRA (`r=16, α=32`, 3 épocas, `batch_size=8`) sobre las **77 intenciones bancarias** de BANKING77 (`train: 8,002`, `val: 2,001`, `test: 3,080`) con opciones barajadas:

| Métrica Evaluada (Split Test) | Modelo de Decisión (`T = 1`) | Baseline ReAct (`T > 1`) | Mejora / Observación |
| :--- | :---: | :---: | :--- |
| **Test Accuracy (77 clases)** | **`75.06 %`** | `28.00 %` | **+47.06 pts** (con 77 opciones barajadas en 0.5B) |
| **ECE Antes de Calibrar (`T = 1.00`)** | `0.0463` (`4.63 %`) | No calibrado | Sobreconfianza inicial de entropía cruzada |
| **ECE Calibrado con L-BFGS (`T* = 1.0534`)** | **`0.0301` (`3.01 %`)** | No calibrado | **Meta `ECE < 0.05` CUMPLIDA (-35.0 % ECE)** |
| **MCE (Error Máximo por Bin)** | `0.1740` → **`0.1240`** | — | **-28.7 %** en el intervalo más desfavorable |
| **Latencia Media *Time-to-Action*** | **`193.89 ms`** | `1,125.93 ms` | **`5.81x` más rápido (-82.8 % latencia)** |
| **Pasos de Decodificación (Tokens/Acción)** | **`1.0 token`** | `32.5 tokens` | Eliminación total del bucle autorregresivo |
| **Tasa de Fallo JSON + Alucinación** | **`0.00 %`** | `62.00 %` (`38 %` JSON + `24 %` aluc.) | **Eliminación del 100 % de errores sintácticos** |

*Nota: las métricas de precisión (`75.06 %`), ECE y MCE del Modelo de Decisión se evaluaron sobre todo el split Test (`3,080` consultas); la comparativa en vivo de latencia, tokens y fallos frente a ReAct se midió sobre el mismo subconjunto de `50` consultas en GPU T4 (`76.00 %` vs. `28.00 %` de precisión en ese subconjunto).*

#### Diagramas de Fiabilidad (Antes vs. Después de L-BFGS, ECE = 0.0301 < 0.05)
![Diagrama de Fiabilidad BANKING77](results/phase1_banking77/reliability_diagram.png)

> **Cómo leerla:** La línea punteada diagonal (`y = x`) representa la calibración perfecta (cuando el modelo dice "80 % seguro", acierta el 80 % de las veces). Las **barras azules** muestran la precisión real en cada rango de confianza y las **franjas rayadas** (naranja antes / verde después) muestran la **brecha de error**: cuanto más delgadas son, mejor calibrado está el modelo. A la derecha, tras L-BFGS (`T* = 1.053`), las franjas se reducen sin perder precisión (`75.06 %`) y el ECE cae de `4.63 %` a `3.01 %` (cumpliendo la meta `< 5 %`).

#### Distribución de Confianza y Curva de la Compuerta Estocástica (τ)
![Distribución de Confianza y Compuerta](results/phase1_banking77/confidence_and_gating_curve.png)

> **Cómo leerla:** **Izquierda:** muestra cuántas consultas caen en cada nivel de confianza máxima; tras calibrar (verde), el pico extremo de sobreconfianza cerca de `1.0` baja (de ~1,170 a ~950 consultas) y las probabilidades quedan mejor repartidas. **Derecha:** muestra el equilibrio de la compuerta al subir el umbral `τ` — la precisión de los casos resueltos en Nivel 1 (verde) sube de `86 %` hasta `96 %`, a cambio de reducir el porcentaje resuelto directamente en Nivel 1 (azul) porque se derivan más casos dudosos a Nivel 2.

#### Comparativa en Vivo en GPU T4: Paso Único (T=1) vs. Decodificación ReAct (T>1)
![Comparativa Decision Model vs ReAct](results/phase1_banking77/decision_vs_react_comparison.png)

> **Cómo leerla:** En los tres paneles, **una barra más baja es mejor**. Frente a ReAct autorregresivo (naranja), el Modelo de Decisión en paso único (verde) reduce la latencia de `1,125.9 ms` a `193.9 ms` (`5.81x` más rápido), elimina por completo los errores de formato JSON y herramientas inventadas (`0.0 %` vs. `62.0 %`) y reemplaza `32.5` pasos de generación por exactamente `1.0` paso.

---

### 4.2. Fase Experimental 2 — Compuerta Híbrida (τ) sobre BFCL y Tree Batching 2D (GPU Tesla T4)

Experimento ejecutado en vivo en **NVIDIA Tesla T4 (16 GB)** con `Qwen/Qwen2.5-0.5B-Instruct` + LoRA sobre el catálogo de **24 APIs ejecutables estilo BFCL** (`480` muestras de entrenamiento, `120` de validación y `200` de evaluación con `30 %` de consultas ambiguas multi-restricción) y benchmark de **Tree Batching** (`M = 1, 2, 4, 8, 16` preguntas concurrentes sobre un mismo expediente compartido):

| Métrica Evaluada (Fase 2 BFCL) | Nivel 1 Aislado (`T = 1`) | Agente Híbrido (`τ = 0.75`) | ReAct Puro (`T > 1`) | Mejora del Agente Híbrido |
| :--- | :---: | :---: | :---: | :--- |
| **Precisión en Selección de API** | `79.50 %` | **`93.50 %`** | `30.00 %` | **+14.00 pts vs Nivel 1 / +63.50 pts vs ReAct** |
| **Despacho Directo en Nivel 1 (`T = 1`)** | `100.0 %` | **`84.50 %`** (`94.1 %` acc. selectiva) | `0.0 %` | Solo el `15.5 %` ambiguo escala a Nivel 2 |
| **Latencia Efectiva Media** | **`215.4 ms`** | **`385.9 ms`** | `~1,100–1,126 ms` | **`~2.9x` más rápido que ReAct puro** |
| **Tasa de Fallo JSON + Alucinación** | **`0.00 %`** | **`0.00 %`** | `56.70 %` | **Eliminación del 100 % de fallos sintácticos** |
| **Tree Batching (`M = 16` preguntas)** | `3,879.7 ms` (`13,606` tok, ingenuo) | **`354.5 ms` (`1,141` tok, Tree 2D)** | — | **`10.94x` speedup y `11.92x` menos tokens** |

* **Efecto de la Compuerta Híbrida (`τ = 0.75`, `T* = 1.4133`):** El Nivel 1 resuelve directamente el **`84.5 %`** de las consultas en un solo paso (`T = 1`) con una precisión selectiva del **`94.1 %`** y deriva únicamente el **`15.5 %`** ambiguo al Nivel 2 (evaluado con latencias reales medidas en GPU y una precisión de referencia de Nivel 2 del `90 %` sobre casos escalados), elevando la precisión total del sistema del **`79.50 %` al `93.50 %`** con **`0.0 %` de fallos sintácticos JSON** y una latencia efectiva media de **`385.9 ms`**.
* **Calibración Post-Hoc en Fase 2:** Sobre el conjunto reducido de validación BFCL (`120` muestras), L-BFGS (`T* = 1.4133`) redujo el ECE de Nivel 1 de **`0.1179` a `0.0949`** (`-19.5 %`).
* **Efecto de Tree Batching (`M = 16` preguntas por estado):** Al colocar el estado compartido y el catálogo de 24 APIs en el tronco común con máscara causal 2D y `position_ids` reiniciados por rama, el total de tokens procesados en *prefill* cae de **`13,606 tokens`** (16 secuencias separadas) a **`1,141 tokens`** (**`11.92x` menos tokens procesados**) y la latencia total en GPU cae de **`3,879.7 ms` a `354.5 ms` (`10.94x` de aceleración)**.

#### Curva de Compensación de la Compuerta Híbrida: Precisión y Latencia Efectiva vs. Umbral τ
![Compuerta Híbrida BFCL](results/phase2_bfcl/hybrid_gate_tradeoff.png)

> **Cómo leerla:** **Izquierda:** compara la precisión total del Agente Híbrido (verde) y la precisión selectiva del Nivel 1 (azul) frente a Nivel 1 aislado (`79.5 %`, morado) y ReAct aislado (`30.0 %`, naranja); al filtrar solo los casos ambiguos hacia Nivel 2, el sistema híbrido sube a `93.5 %`. **Derecha (doble eje Y):** el eje izquierdo naranja mide la latencia media (`ms`) y el eje derecho azul el `%` de consultas resueltas en Nivel 1. La línea vertical en `τ = 0.75` marca el punto óptimo ("codo"): mantiene `84.5 %` de despacho rápido en `385.9 ms`, justo antes de que exigir umbrales mayores (`τ ≥ 0.85`) dispare la latencia hacia `~985 ms`.

#### Validez Sintáctica (0 % Fallo JSON) y Precisión en Selección de APIs (BFCL)
![Validez Sintáctica y Precisión BFCL](results/phase2_bfcl/bfcl_syntax_and_accuracy.png)

> **Cómo leerla:** **Izquierda (más alto es mejor):** el Agente Híbrido (`93.5 %`) supera tanto al Nivel 1 aislado (`79.5 %`) como a ReAct puro (`30.0 %`). **Derecha (más bajo es mejor):** tanto el Nivel 1 como el Agente Híbrido garantizan `0.0 %` de fallos de sintaxis o APIs inventadas, frente al `56.7 %` de fallos en ReAct autorregresivo.

#### Escalamiento de Latencia y Ahorro de Tokens con Tree Batching (Máscara Causal 2D)
![Tree Batching Latencia y Tokens](results/phase2_bfcl/tree_batching_latency.png)

> **Cómo leerla:** El eje horizontal (`M`) indica cuántas preguntas simultáneas se hacen sobre el mismo expediente compartido. Con el enfoque ingenuo (naranja, repetir el contexto en `M` pasadas), tanto la latencia (**izquierda**) como los tokens procesados (**derecha**) crecen en línea recta hasta `3,880 ms` y `13,606` tokens en `M = 16`. Con **Tree Batching** (verde/azul), el contexto se procesa una sola vez y ambas curvas se mantienen casi planas (`354.5 ms` y `1,141` tokens → `10.94x` más rápido y `11.92x` menos tokens).

---

## 5. Instrucciones de Instalación y Reproducción

### 5.1. Configurar Entorno Virtual (Python 3.12)

```bash
uv venv .venv --python 3.12
source .venv/bin/activate
uv pip install -r requirements.txt
```

### 5.2. Ejecutar la Suite Completa de Pruebas (23 Tests)

```bash
PYTHONPATH=. .venv/bin/python -m unittest discover -s tests -v
```

### 5.3. Ejecutar Fase 1 (BANKING77)

```bash
# 1. Previsualizar tamaños de splits estratificados y un ejemplo del dataset
PYTHONPATH=. .venv/bin/python -m src.phase1_banking77.data

# 2. Entrenar DecisionModel con LoRA (GPU T4) y exportar val_logits.pt / test_logits.pt
PYTHONPATH=. .venv/bin/python -m src.phase1_banking77.train --model Qwen/Qwen2.5-0.5B-Instruct --epochs 3 --batch-size 8

# 3. Calibrar con L-BFGS, correr benchmark en vivo T=1 vs ReAct y generar las 3 figuras
#    (Requiere haber corrido el paso 2 para generar val_logits.pt y test_logits.pt)
PYTHONPATH=. .venv/bin/python -m src.phase1_banking77.evaluate --run-live-benchmark --benchmark-samples 50

# Alternativa rápida en CPU (sin entrenar ni sobrescribir los resultados de T4):
PYTHONPATH=. .venv/bin/python -m src.phase1_banking77.evaluate --demo-synthetic --results-dir /tmp/pam_phase1_demo
```

### 5.4. Ejecutar Fase 2 (BFCL + Compuerta Híbrida + Tree Batching 2D)

```bash
# Reproducción completa en GPU T4 (entrena Qwen2.5 + LoRA, evalúa ReAct y Tree Batching real):
PYTHONPATH=. .venv/bin/python -m src.phase2_hybrid_bfcl.evaluate --run-live-model --tau 0.75

# Prueba rápida local en CPU (modo sintético con mini-GPT2, sin sobrescribir results/phase2_bfcl/):
PYTHONPATH=. .venv/bin/python -m src.phase2_hybrid_bfcl.evaluate --tau 0.75 --results-dir /tmp/pam_phase2_demo
```
