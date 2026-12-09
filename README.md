# sonicai

Deterministic cognitive core for a narrative AI: a constraint-based
scene sequencer, a persistent memory store, an emotional engine, and a
provider-agnostic LLM bridge.

© 2025 Josue (jocervants). Todos los derechos reservados bajo la licencia
indicada abajo.

## Layout
- `cognitive/` — solver, memory, emotion, LLM bridge
- `api/` — FastAPI service
- `tests/` — real constraint tests

## Quickstart
```bash
pip install -r requirements.txt
pytest -v                       # run the solver tests
uvicorn api.main:app --reload   # start the API
```

Variables de entorno opcionales:
- `SONICAI_API_KEY` — si se define, `/solve`, `/remember` y `/emotion/step` exigen el header `X-API-Key`
- `SONICAI_RATE_LIMIT` — requests por minuto por IP (default 120; 429 al exceder)

## Design notes
- The solver is **deterministic and testable**; the LLM only fills prose.
- `LLMBridge` takes a `completer` callable — plug any provider, no hard-wiring.
- `MemoryStore` persists to JSON; swap `_score` for embeddings in production.

## Licencia / License

Este proyecto se distribuye bajo
**[CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/)**
(atribución + uso no comercial). Texto legal completo en el archivo
[`LICENSE`](./LICENSE).

Si usas, copias o modificas este código:

- **Créditos obligatorios** — debes atribuir la autoría a **Josue (jocervants)**,
  indicar que el proyecto es **sonicai** y enlazar al repositorio original.
- **Prohibido vender** — está **prohibido el uso comercial**, la venta,
  el cobro de licencias o cualquier explotación con fines de lucro del código
  original o de obras derivadas.
- **Indica los cambios** — si modificas el código, debes señalarlo.

---

This project is licensed under
**[CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/)**:
attribution is required and **commercial use, selling, or monetizing the
original code or derivatives is prohibited**.
