# El asistente de Colmena Coworking

Proyecto RAG del bootcamp AI Engineering de 4Geeks, hecho a partir del template [`machine-learning-python-template`](https://github.com/4GeeksAcademy/machine-learning-python-template). El asistente responde las preguntas de los miembros de Colmena Coworking usando solo sus documentos internos, cita de dónde saca cada dato y admite cuando no lo sabe.

## Qué hay

Sigue el enunciado del proyecto (dos partes: notebook y script).

| Ruta | Contenido |
|---|---|
| `data/raw/docs/` | Los 7 documentos internos de Colmena |
| `data/raw/preguntas_prueba.json` | Las preguntas de prueba (las 10 dadas y las propias), con documento, sección y sede; las usa `--evaluar` |
| `src/explore.ipynb` | Parte 1 (secciones 1 a 9) y respuestas de la parte 2 (10 a 14) |
| `src/rag.py` | El RAG como script: parte, embebe, busca con filtro por sede, aplica el umbral y genera citando `[documento › sección]` |
| `models/` | El índice (`indice.npy` y `chunks.json`), generado por `rag.py`; no se sube |

## Configuración

```sh
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # y rellenar la clave y los modelos; .env no se sube
```

`.env` necesita `LLM_API_URL`, `LLM_API_KEY`, `EMBEDDING_MODEL` (id completo del modelo pplx-embed) y `LLM_MODEL` (id completo de un modelo de chat), sin espacios alrededor del `=`. Los ids van sin el prefijo `litellm/` que muestra la web de 4Geeks (con él, el gateway responde 403), p. ej. `madrid-spain/openrouter/perplexity/pplx-embed-v1-0.6b`.

## Uso

```sh
python src/rag.py "¿Puedo traer a mi perro?" --sede Madrid   # responde e imprime los fragmentos usados
python src/rag.py --reconstruir                              # vuelve a partir y embeber los documentos
python src/rag.py --evaluar                                  # Recall@3; termina con error si baja del mínimo
```

La primera ejecución embebe los documentos y guarda el índice en `models/`; las siguientes lo cargan. El gateway admite 40 peticiones por minuto; `rag.py` espera y reintenta si se pasa.
