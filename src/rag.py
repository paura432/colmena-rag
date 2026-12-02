"""Asistente RAG de Colmena Coworking: el notebook pasado a script (parte 2 del proyecto).

Uso:
    python src/rag.py "¿Puedo traer a mi perro?" --sede Madrid
    python src/rag.py --reconstruir
    python src/rag.py --evaluar
    python src/rag.py --evaluar --tamano-fijo 40    # chunking peor, para comprobar la barrera
"""
import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

import numpy as np
import requests
from dotenv import load_dotenv
from langchain_text_splitters import MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter

ROOT = Path(__file__).resolve().parents[1]
DOCS_DIR = ROOT / "data" / "raw" / "docs"
PREGUNTAS = ROOT / "data" / "raw" / "preguntas_prueba.json"
MODELS_DIR = ROOT / "models"
MATRIZ_NPY = MODELS_DIR / "indice.npy"
CHUNKS_JSON = MODELS_DIR / "chunks.json"

load_dotenv(ROOT / ".env")
API_URL = os.getenv("LLM_API_URL", "").rstrip("/")
API_KEY = os.getenv("LLM_API_KEY", "")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "")
LLM_MODEL = os.getenv("LLM_MODEL", "")

# Decisiones: las mismas que en la celda «Decisiones» del notebook.
TAMANO_AVISO = 400                 # chunk_size para aviso-verano.md
SOLAPE_AVISO = 50                  # PROVISIONAL
TITULO_AVISO = "Aviso de verano"   # PROVISIONAL (si cambia, cambiar también la pregunta 8)
TODAS = ["Madrid", "Barcelona", "Lisboa"]
SEDES = {                          # PROVISIONAL: sedes a las que aplica cada documento; el resto, todas
    "lisbon_house_rules.md": ["Lisboa"],
    "aviso-verano.md": ["Madrid", "Barcelona"],
}
K = 3
UMBRAL = 0.35                      # PROVISIONAL
RECALL_MINIMO = 0.8                # PROVISIONAL

SYSTEM = """Eres el asistente de Colmena Coworking. Respondes las dudas de los miembros usando SOLO los fragmentos de documentos internos que se te dan.

Reglas:
- Usa únicamente la información de los fragmentos. No uses conocimiento general ni supongas nada que no esté escrito.
- Cita el documento y la sección de cada dato copiando literalmente la etiqueta «Fuente» del fragmento, con corchetes incluidos, por ejemplo [membresias.md › Planes disponibles].
- Si los fragmentos no contienen la respuesta, dilo claramente («No lo sé: no aparece en los documentos de Colmena») y sugiere consultarlo con el equipo de Colmena. No inventes.
- Si la pregunta no tiene que ver con Colmena, responde que solo puedes ayudar con dudas sobre Colmena.
- Si dos fragmentos dicen cosas distintas, fíjate en a qué sede, plan y fechas se aplica cada uno y responde con el que corresponde al caso de la pregunta, mencionando la diferencia.
- Si una norma o aviso solo aplica en unas fechas concretas, da esas fechas exactas en vez de generalizar.
- Responde en el idioma de la pregunta, de forma breve y directa."""

NO_LO_SE = "No lo sé: no encuentro nada sobre eso en los documentos de Colmena. Consúltalo con el equipo de Colmena."


def _post(ruta, payload, reintentos=4):
    if not (API_URL and API_KEY):
        raise RuntimeError("Faltan LLM_API_URL o LLM_API_KEY en .env")
    for intento in range(reintentos + 1):
        r = requests.post(f"{API_URL}/v1/{ruta}", json=payload,
                          headers={"Authorization": f"Bearer {API_KEY}"}, timeout=120)
        if r.status_code != 429 or intento == reintentos:
            break
        time.sleep(20 * (intento + 1))  # el gateway admite 40 peticiones por minuto
    if not r.ok:
        raise RuntimeError(f"{ruta} -> HTTP {r.status_code}: {r.text[:300]}")
    return r.json()


def embeber(textos, lote=64):
    """Textos -> matriz (n, dimensiones) con cada vector normalizado a longitud 1."""
    vecs = []
    for i in range(0, len(textos), lote):
        datos = _post("embeddings", {"model": EMBEDDING_MODEL, "input": textos[i:i + lote]})["data"]
        vecs += [d["embedding"] for d in sorted(datos, key=lambda d: d["index"])]
    v = np.array(vecs, dtype=np.float32)
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def partir(docs_dir=DOCS_DIR, tamano_fijo=None):
    """Chunks con el título del documento y de la sección dentro del texto, y sus datos al lado.

    tamano_fijo: chunking ingenuo, solo para probar la barrera de --evaluar: trozos de N caracteres
    del documento entero sin mirar los títulos; cada trozo cuenta como de la sección donde empieza.
    """
    por_titulos = MarkdownHeaderTextSplitter([("#", "titulo"), ("##", "seccion")])
    chunks = []
    for path in sorted(Path(docs_dir).glob("*.md")):
        texto = path.read_text(encoding="utf-8")
        if tamano_fijo:
            cortes = [(m.start(), m.group(1).strip()) for m in re.finditer(r"^##? (.+)$", texto, re.M)] or [(0, TITULO_AVISO)]
            partidor = RecursiveCharacterTextSplitter(chunk_size=tamano_fijo, chunk_overlap=0, add_start_index=True)
            trozos = []
            for d in partidor.create_documents([texto]):
                seccion = next((s for inicio, s in reversed(cortes) if inicio <= d.metadata["start_index"]), cortes[0][1])
                trozos.append((cortes[0][1], seccion, d.page_content))
        elif any(linea.startswith("#") for linea in texto.splitlines()):
            trozos = [(d.metadata.get("titulo", path.stem), d.metadata.get("seccion", d.metadata.get("titulo", path.stem)),
                       d.page_content) for d in por_titulos.split_text(texto)]
        else:  # aviso-verano.md no tiene títulos
            partidor = RecursiveCharacterTextSplitter(chunk_size=TAMANO_AVISO, chunk_overlap=SOLAPE_AVISO)
            trozos = [(TITULO_AVISO, TITULO_AVISO, t) for t in partidor.split_text(texto)]
        for n, (titulo, seccion, contenido) in enumerate(trozos):
            cabecera = titulo if titulo == seccion else f"{titulo} › {seccion}"
            chunks.append({
                "id": f"{path.name}#{n}",
                "documento": path.name,
                "titulo": titulo,
                "seccion": seccion,
                "sedes": SEDES.get(path.name, TODAS),
                "texto": contenido if tamano_fijo else f"{cabecera}\n\n{contenido}",
            })
    return chunks


def construir_indice(tamano_fijo=None):
    """Parte y embebe los documentos. La fila i de la matriz corresponde a chunks[i]."""
    chunks = partir(tamano_fijo=tamano_fijo)
    return chunks, embeber([c["texto"] for c in chunks])


def cargar_indice(reconstruir=False):
    """Embebe los documentos solo la primera vez (o con reconstruir) y los guarda en models/."""
    if reconstruir or not (MATRIZ_NPY.exists() and CHUNKS_JSON.exists()):
        chunks, matriz = construir_indice()
        MODELS_DIR.mkdir(exist_ok=True)
        np.save(MATRIZ_NPY, matriz)
        CHUNKS_JSON.write_text(json.dumps(chunks, ensure_ascii=False, indent=1), encoding="utf-8")
        return chunks, matriz
    return json.loads(CHUNKS_JSON.read_text(encoding="utf-8")), np.load(MATRIZ_NPY)


def buscar(pregunta, chunks, matriz, k=K, sede=None, vector=None):
    """Los k chunks más parecidos a la pregunta. Con sede, descarta los chunks de otras sedes."""
    q = embeber([pregunta])[0] if vector is None else vector
    puntajes = matriz @ q
    filas = [i for i in np.argsort(-puntajes) if sede is None or sede in chunks[i]["sedes"]]
    return [{**chunks[i], "puntaje": float(puntajes[i])} for i in filas[:k]]


def generar_respuesta(pregunta, fragmentos):
    contexto = "\n\n---\n\n".join(f"Fuente: [{f['documento']} › {f['seccion']}]\n{f['texto']}" for f in fragmentos)
    datos = _post("chat/completions", {"model": LLM_MODEL, "temperature": 0, "messages": [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": f"Fragmentos:\n\n{contexto}\n\nPregunta: {pregunta}"},
    ]})
    return datos["choices"][0]["message"]["content"].strip()


def preguntar(pregunta, chunks, matriz, k=K, sede=None, umbral=UMBRAL):
    """Busca y genera. Si el mejor chunk no llega al umbral, dice que no lo sabe sin llamar al modelo de chat."""
    fragmentos = buscar(pregunta, chunks, matriz, k, sede)
    mejor = fragmentos[0]["puntaje"] if fragmentos else None
    if mejor is None or mejor < umbral:
        return {"respuesta": NO_LO_SE, "fragmentos": [], "mejor_puntaje": mejor}
    return {"respuesta": generar_respuesta(pregunta, fragmentos), "fragmentos": fragmentos, "mejor_puntaje": mejor}


def recall_at_k(chunks, matriz, preguntas=None, k=K):
    """Recall@k: proporción de preguntas con respuesta cuyo documento y sección están entre los k primeros."""
    preguntas = preguntas or json.loads(PREGUNTAS.read_text(encoding="utf-8"))
    con_respuesta = [p for p in preguntas if p["documento"]]
    vectores = embeber([p["pregunta"] for p in con_respuesta])
    filas = []
    for p, v in zip(con_respuesta, vectores):
        top = buscar(p["pregunta"], chunks, matriz, k, p.get("sede"), vector=v)
        filas.append({
            "id": p["id"],
            "pregunta": p["pregunta"],
            "esperado": f"{p['documento']} › {p['seccion']}",
            "recuperados": [f"{f['documento']} › {f['seccion']}" for f in top],
            "acierto": any(f["documento"] == p["documento"] and f["seccion"] == p["seccion"] for f in top),
        })
    return sum(f["acierto"] for f in filas) / len(filas), filas


def main():
    ap = argparse.ArgumentParser(description="Asistente RAG de Colmena Coworking")
    ap.add_argument("pregunta", nargs="?", help="la pregunta del miembro")
    ap.add_argument("--sede", choices=TODAS, help="sede del miembro: descarta los chunks de otras sedes")
    ap.add_argument("--k", type=int, default=K, help=f"chunks a recuperar (por defecto {K})")
    ap.add_argument("--reconstruir", action="store_true", help="vuelve a partir y embeber los documentos")
    ap.add_argument("--evaluar", action="store_true", help="Recall@k con las preguntas de prueba")
    ap.add_argument("--minimo", type=float, default=RECALL_MINIMO, help=f"Recall mínimo de --evaluar (por defecto {RECALL_MINIMO})")
    ap.add_argument("--tamano-fijo", type=int, metavar="N",
                    help="con --evaluar: prueba un chunking peor (trozos de N caracteres sin mirar los títulos), sin tocar models/")
    args = ap.parse_args()

    if args.evaluar and args.tamano_fijo:
        chunks, matriz = construir_indice(args.tamano_fijo)
    else:
        chunks, matriz = cargar_indice(args.reconstruir)
    if args.reconstruir:
        print(f"Índice reconstruido: {matriz.shape[0]} chunks × {matriz.shape[1]} dimensiones, guardado en models/")

    if args.evaluar:
        recall, filas = recall_at_k(chunks, matriz, k=args.k)
        for f in filas:
            print(f"[{'OK' if f['acierto'] else 'FALLO'}] {f['id']}. {f['pregunta']}\n"
                  f"    esperado:    {f['esperado']}\n    recuperados: {' | '.join(f['recuperados'])}")
        aciertos = sum(f["acierto"] for f in filas)
        print(f"\n{len(chunks)} chunks · Recall@{args.k} = {recall:.2f} ({aciertos}/{len(filas)}) · mínimo {args.minimo:.2f}")
        if recall < args.minimo:
            sys.exit(f"ERROR: el Recall@{args.k} ({recall:.2f}) está por debajo del mínimo ({args.minimo:.2f})")
    elif args.pregunta:
        r = preguntar(args.pregunta, chunks, matriz, args.k, args.sede)
        print(r["respuesta"])
        if r["fragmentos"]:
            print("\nFragmentos usados:")
            for f in r["fragmentos"]:
                print(f"  {f['puntaje']:.3f}  {f['id']}  [{f['documento']} › {f['seccion']}]")
        else:
            print(f"\n(Ningún fragmento llega al umbral {UMBRAL}; el mejor puntúa {r['mejor_puntaje']:.3f})")
    elif not args.reconstruir:
        ap.print_help()


if __name__ == "__main__":
    main()
