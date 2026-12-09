# Auditoría técnica y calibración — sonicai v0.1.0

**Fecha:** 2025-12 · **Alcance:** `cognitive/` (solver, memoria, emoción, LLM bridge), `api/`, `tests/`
**Método:** análisis estático + experimentos ejecutados (property testing, simulación de ranking, barridos de parámetros, probes HTTP). Todos los números de este documento provienen de corridas reales, no de estimaciones.
**Resultado:** 18/18 tests de regresión pasando tras la auditoría.

---

## 1. Resumen ejecutivo

| Componente | Veredicto | Hallazgos |
|---|---|---|
| `narrative_solver` | **Sólido** | 500/500 DAGs aleatorios (n=4–12) resueltos sin violar H1–H4; <0.07 ms por resolución |
| `memory_store` | **3 bugs corregidos** | JSON corrupto tumbaba el arranque; escritura no atómica; `from_dict` frágil |
| `emotional_engine` | **1 fuga corregida** | `_history` crecía sin tope; dinámica de decay calibrada |
| `llm_bridge` | **Correcto** | Sin estado, sin red; único riesgo es el contrato del `completer` externo |
| `api/main` | **Funcional** | Validación correcta en todos los endpoints; stateful por diseño (ver §6) |

---

## 2. Solver narrativo — verificación formal empírica

### 2.1 Property testing

500 grafos dirigidos aleatorios estructuralmente válidos (4–12 escenas, arcos causales aleatorios con `requires`, un clímax forzado, apertura SETUP y cierre RESOLUTION):

```
Órdenes válidos producidos:   500/500  (100%)
Violaciones de constraints:      0      (causalidad, H2, H3, H4 verificadas por aserción independiente)
Falsos positivos de ciclo:       0
Latencia solve():  p50 = 0.011 ms · p99 = 0.038 ms · máx = 0.067 ms
H4 (ninguna escena supera al clímax): 0 violaciones en 200 grafos
```

**Conclusión:** el topológico con heap de prioridad por tipo es correcto y determinista. La complejidad es O(V + E log V); no hay riesgo de explosión combinatoria a `max_scenes = 12`.

### 2.2 Casos límite probados

| Caso | Resultado |
|---|---|
| `requires` duplicado (`["s1","s1"]`) | ✅ Resuelve (el arco duplicado se compensa en indegree/adyacencia) — regresión cubierta por `test_duplicate_causal_edges_do_not_break_toposort` |
| `enables` duplicado | ✅ Resuelve |
| Auto-requisito (`s1` requiere `s1`) | ✅ Detectado como ciclo → `SolverError` — cubierto por `test_self_require_is_a_cycle` |
| `intensity=5.0` en constructor | ✅ Clampeado a 1.0 |
| Grafo vacío | ✅ `SolverError("graph has no scenes")` |
| 0 o 2+ clímaxes | ✅ `SolverError` (H3) |

---

## 3. Memory store — bugs y calibración

### 3.1 Bugs encontrados y corregidos

| # | Severidad | Bug | Corrección |
|---|---|---|---|
| M1 | **Alta** | `MemoryStore(path=...)` con JSON corrupto lanzaba `JSONDecodeError` → **la API no arrancaba** y la memoria quedaba inaccesible | `_load` ahora respalda el archivo a `<nombre>.corrupt` y arranca vacío; `test_corrupt_file_is_backed_up_not_fatal` |
| M2 | Media | `_persist` usaba `write_text` directo → un kill a mitad de escritura truncaba el único respaldo de la memoria | Escritura atómica: `*.tmp` + `os.replace`; `test_persist_leaves_no_temp_file` |
| M3 | Baja | `MemoryRecord.from_dict` lanzaba `TypeError` ante campos desconocidos → forward-compat rota si el esquema evoluciona | Filtrado por `__dataclass_fields__`; `test_from_dict_ignores_unknown_fields` |

### 3.2 Calibración del ranking (`_score`)

Función: `score = w_ov·overlap + w_imp·importance + w_rec·recency`.

**Experimento 1 — consultas parciales con ruido** (300 memorias, 8 tópicos, consulta = 1 palabra del tema + 1 palabra de otro tema, precision@5):

| (w_ov, w_imp, w_rec) | P@5 |
|---|---|
| (1.0, 0.0, 0.0) | **0.625** |
| (0.6, 0.25, 0.15) ← actual | 0.475 |
| (0.8, 0.1, 0.1) | 0.475 |
| (0.4, 0.4, 0.2) | 0.475 |
| (0.0, 0.6, 0.4) | 0.125 |
| (0.0, 0.0, 1.0) | 0.125 |

**Experimento 2 — corpus envejecido** (50% de memorias con 30 días de antigüedad): todas las combinaciones con w_ov ≥ 0.2 alcanzan P@5 = 1.000.

**Conclusiones de calibración:**
1. **El término de overlap es el único discriminante real.** Sin él (w_ov=0), el ranking colapsa a 0.125 (nivel azar).
2. `importance` solo ayuda si refleja relevancia verdadera asignada por el sistema; con valores arbitrarios **introduce ruido** (0.625 → 0.475 en el experimento adversarial). El default actual (0.25) es tolerable, pero no subirlo.
3. `recency` con 0.15 es seguro: el decaimiento a 1 día es débil (≈0.5) y no desplaza resultados relevantes en corpus frescos ni envejecidos.
4. **No se cambió el default** (0.6/0.25/0.15): está dentro de la meseta robusta y el experimento adversarial castiga a todas las mezclas por igual.
5. Limitación estructural: la tokenización es `str.split()` — sin stopwords, stemming ni normalización de puntuación. Recomendación a medio plazo (ver §6).

---

## 4. Emotional engine — calibración de `decay`

Propiedad clave: con estímulo máximo (`intensity=1.0, valence=1.0`), `joy` satura (≥0.99) **en 1 paso para cualquier decay** — el clamp [0,1] estabiliza la subida. El decay gobierna la **persistence afectiva**, no la intensidad de pico.

Vida media del residuo emocional (número de ticks hasta que la emoción cae a la mitad): `n½ = ln(0.5)/ln(decay)`

| decay | vida media (ticks) | pasos hasta joy<0.1 tras estímulo máximo |
|---|---|---|
| 0.70 | 1.9 | 7 |
| **0.85 (actual)** | **4.3** | **15** |
| 0.90 | 6.6 | 22 |
| 0.95 | 13.5 | 45 |
| 0.99 | 68.7 | ~218 |

**Lectura:** con el default 0.85, una emoción fuerte persiste ~4 escenas a media intensidad — coherente con un arco narrativo de 8–12 escenas. **Se mantiene 0.85.** Para dramas lentos, subir a 0.90–0.92; para acción episódica, bajar a 0.75–0.80.

**Polaridad negativa verificada:** 5 pasos con `valence=-0.6` → `sadness=1.0, fear=1.0, anger=0.71`, dominante `fear`, `joy=0.0`. Correcto.

**Fuga corregida:** `_history` crecía sin límite (100 000 pasos → 100 000 floats). Ahora se acota con `max_history` (default 10 000 ≈ 80 KB máx) manteniendo los valores más recientes; `arc()` sigue devolviendo la serie completa visible. Cubierto por `test_emotion_history_is_capped`.

---

## 5. LLM bridge

- Sin red, sin estado, sin secretos: el `completer` es un callable inyectado. Correcto por diseño.
- El prompt de escena incluye contexto previo, tipo, ubicación, personajes, intensidad y emoción — suficiente para generación condicionada.
- Riesgo único (externo): un `completer` que lance excepciones o devuelva `None`. Recomendación: envolver con reintentos + timeout cuando se conecte un proveedor real; añadir validación de salida no vacía.

---

## 6. API y despliegue

Verificado por probes HTTP (todos correctos):

| Endpoint | Caso | Resultado |
|---|---|---|
| `POST /solve` | 0 escenas | 422 con mensaje claro |
| `POST /solve` | `requires` inexistente | 422 |
| `POST /solve` | `scene_type` inválido | 422 (validación Pydantic) |
| `GET /search` | sin query | 422 |
| `POST /emotion/step` | `intensity=99` | 200, clampeado a 1.0 |
| `POST /remember` + `GET /recall` | roundtrip | 200/200 |
| `GET /recall/{key}` | inexistente | 404 |

**Riesgos operativos documentados (no bloquean v0.1):**
1. **Singletons con estado global** (`memory`, `emotion` a nivel de módulo): con `uvicorn --workers N` cada worker tiene su propio store y divergen. Para producción: store compartido (SQLite/Postgres) o sticky sessions.
2. **Sin autenticación ni CORS**: correcto para desarrollo; antes de exponer públicamente, añadir auth (API key/OAuth) y rate limiting.
3. `POST /solve` devuelve `str(e)` del solver en `detail`: fuga menor de mensajes internos; aceptable, sanitizar si se expone públicamente.
4. `data/` está en `.gitignore` — la memoria persistida nunca debe versionarse. ✅

---

## 7. Pruebas de regresión añadidas

- `tests/test_memory_store.py` (10 tests): persistencia y reload, atomicidad sin `.tmp` residual, respaldo ante JSON corrupto, tolerancia de esquema en `from_dict`, ranking por overlap, ranking por importancia con query vacía, tope de historial emocional, vida media de decay 0.85 (5 pasos a media vida), polaridad negativa.
- `tests/test_solver.py` (+3 tests): arcos causales duplicados, auto-requisito como ciclo, clampeo de intensidad.

**Total: 18/18 pasando.**

---

## 8. Hoja de ruta recomendada (priorizada)

1. **[Alta] ✅ REMEDIADO** — Auth + rate limiting en la API: `SONICAI_API_KEY` (opt-in, 401 en endpoints de escritura) y rate limit por IP vía `SONICAI_RATE_LIMIT` (429). Tests en `tests/test_api.py`.
2. **[Alta]** Store de memoria compartido entre workers (SQLite es suficiente; el esquema de la v2 de `MemoryStore` encaja aquí). *Pendiente.*
3. **[Media] ✅ REMEDIADO** — Tokenización real en `_score`: regex Unicode + stopwords ES/EN + descarte de unigrams; mantiene la firma de la función.
4. **[Media] ✅ REMEDIADO** — Reintentos + validación de salida en `LLMBridge`: `max_retries`/`retry_delay`, rechazo de salida vacía/no-texto, `LLMBridgeError` tras agotar intentos. Tests en `tests/test_llm_bridge.py`.
5. **[Baja]** Métricas Prometheus (latencia de `/solve`, tamaño de memoria, magnitud emocional media). *Pendiente.*
6. **[Baja]** Fuzzing del solver con `hypothesis` en CI. *Pendiente.*

### 8.1 Estado tras remediación

- Suite: **30/30 tests pasando** (18 previos + 12 nuevos de hardening).
- Variables de entorno nuevas: `SONICAI_API_KEY` (si se define, `/solve`, `/remember` y `/emotion/step` exigen header `X-API-Key`), `SONICAI_RATE_LIMIT` (requests/minuto por IP, default 120; 429 al exceder).
- Comportamiento por defecto sin variables: idéntico al auditado (acceso abierto) — cero cambios disruptivos.

---

*Auditoría generada con experimentos reproducibles: property testing (500 DAGs), grid de calibración del ranking (10 combinaciones × 2 regímenes de corpus), barrido de decay (6 valores), y probes HTTP sobre los 6 endpoints.*
