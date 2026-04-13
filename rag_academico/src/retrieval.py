"""Módulo de recuperación para el sistema RAG Académico.

Este módulo consulta ChromaDB para encontrar los fragmentos más relevantes
(top-k) dados una pregunta del usuario.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import chromadb
from chromadb.utils.embedding_functions import OpenAIEmbeddingFunction
from dotenv import load_dotenv


# Cargamos variables de entorno para disponer de OPENAI_API_KEY.
load_dotenv()

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CHROMA_DB_DIR = PROJECT_ROOT / "chroma_db"
COLLECTION_NAME = "eif420_corpus"


def recuperar_chunks(query: str, k: int = 3) -> List[Dict[str, object]]:
    """Recupera los top-k chunks más relevantes para una consulta.

    Args:
        query: pregunta o consulta del usuario.
        k: cantidad de fragmentos a recuperar (por defecto 3).

    Returns:
        Lista de diccionarios con el formato:
        {text, source, page, score}

    Notas sobre score:
    - Chroma entrega distancias (menor es mejor).
    - Aquí transformamos a una similitud simple score = 1 / (1 + distancia)
      para mostrar un valor intuitivo entre 0 y 1.
    """
    if not query.strip():
        return []

    client = chromadb.PersistentClient(path=str(CHROMA_DB_DIR))
    embedding_function = OpenAIEmbeddingFunction(model_name="text-embedding-3-small")

    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        embedding_function=embedding_function,
    )

    resultado = collection.query(
        query_texts=[query],
        n_results=k,
        include=["documents", "metadatas", "distances"],
    )

    documentos = (resultado.get("documents") or [[]])[0]
    metadatas = (resultado.get("metadatas") or [[]])[0]
    distancias = (resultado.get("distances") or [[]])[0]

    chunks: List[Dict[str, object]] = []

    for doc, meta, dist in zip(documentos, metadatas, distancias):
        distancia = float(dist) if dist is not None else 1.0
        score = 1.0 / (1.0 + distancia)

        chunks.append(
            {
                "text": doc,
                "source": (meta or {}).get("source", "desconocido"),
                "page": (meta or {}).get("page", "?"),
                "score": round(score, 4),
            }
        )

    return chunks
