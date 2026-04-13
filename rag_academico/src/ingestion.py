"""Módulo de ingestión para el sistema RAG Académico.

Responsabilidades principales:
1) Leer todos los PDFs en /corpus.
2) Extraer texto por página.
3) Aplicar chunking con RecursiveCharacterTextSplitter.
4) Indexar cada chunk en ChromaDB con metadatos útiles para trazabilidad.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

import chromadb
from chromadb.utils.embedding_functions import OpenAIEmbeddingFunction
from dotenv import load_dotenv
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader


# Cargamos variables de entorno desde .env para poder leer OPENAI_API_KEY.
load_dotenv()


# Definimos rutas del proyecto de forma robusta usando pathlib.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
CORPUS_DIR = PROJECT_ROOT / "corpus"
CHROMA_DB_DIR = PROJECT_ROOT / "chroma_db"
COLLECTION_NAME = "eif420_corpus"


@dataclass
class Fragmento:
    """Representa un chunk listo para indexar.

    Usar una dataclass hace el flujo más legible para estudiantes,
    porque agrupa contenido y metadatos en una sola estructura.
    """

    id: str
    text: str
    metadata: Dict[str, object]


def _extraer_texto_paginas(pdf_path: Path) -> List[Dict[str, object]]:
    """Extrae texto por página de un PDF.

    Retorna una lista de diccionarios, cada uno con:
    - page: número de página (1-indexado)
    - text: texto extraído de esa página

    Si una página no tiene texto, se omite para evitar ruido en el índice.
    """
    reader = PdfReader(str(pdf_path))
    paginas: List[Dict[str, object]] = []

    for page_idx, page in enumerate(reader.pages, start=1):
        page_text = (page.extract_text() or "").strip()
        if page_text:
            paginas.append({"page": page_idx, "text": page_text})

    return paginas


def _chunkear_paginas(file_name: str, paginas: List[Dict[str, object]]) -> List[Fragmento]:
    """Convierte páginas en chunks usando RecursiveCharacterTextSplitter.

    Parámetros requeridos por la PP1:
    - chunk_size=500
    - chunk_overlap=50

    Además, guardamos metadatos de archivo, página y número de chunk.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    fragmentos: List[Fragmento] = []

    for page_data in paginas:
        page_number = int(page_data["page"])
        page_text = str(page_data["text"])

        # split_text devuelve una lista de strings (chunks).
        chunks = splitter.split_text(page_text)

        for chunk_idx, chunk_text in enumerate(chunks, start=1):
            chunk_id = f"{file_name}_p{page_number}_c{chunk_idx}"
            fragmentos.append(
                Fragmento(
                    id=chunk_id,
                    text=chunk_text,
                    metadata={
                        "source": file_name,
                        "page": page_number,
                        "chunk": chunk_idx,
                    },
                )
            )

    return fragmentos


def construir_indice(limpiar_antes: bool = True) -> int:
    """Procesa PDFs y construye el índice vectorial en ChromaDB.

    Args:
        limpiar_antes: si es True, elimina la colección previa para reindexar
        desde cero. Es útil para prácticas académicas donde se desea
        reproducibilidad en cada corrida.

    Returns:
        Cantidad total de chunks indexados.
    """
    if not CORPUS_DIR.exists():
        raise FileNotFoundError(f"No existe la carpeta de corpus: {CORPUS_DIR}")

    # Configuramos cliente persistente para que Chroma guarde en disco.
    client = chromadb.PersistentClient(path=str(CHROMA_DB_DIR))

    # Configuramos función de embeddings basada en OpenAI.
    # Modelo recomendado por costo/beneficio para embeddings: text-embedding-3-small.
    embedding_function = OpenAIEmbeddingFunction(model_name="text-embedding-3-small")

    if limpiar_antes:
        try:
            client.delete_collection(COLLECTION_NAME)
        except Exception:
            # Si la colección no existe, simplemente seguimos.
            pass

    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        embedding_function=embedding_function,
        metadata={"description": "Corpus EIF420 para RAG Académico"},
    )

    pdf_files = sorted(CORPUS_DIR.glob("*.pdf"))
    if not pdf_files:
        print("[INGESTION] No se encontraron PDFs en /corpus. Nada que indexar.")
        return 0

    total_chunks = 0

    for pdf_path in pdf_files:
        paginas = _extraer_texto_paginas(pdf_path)
        fragmentos = _chunkear_paginas(pdf_path.name, paginas)

        if not fragmentos:
            print(f"[INGESTION] El PDF {pdf_path.name} no produjo chunks.")
            continue

        # Insertamos por lotes para mantener el código simple y claro.
        # En corpus grandes podría hacerse batching explícito de tamaño fijo.
        collection.add(
            ids=[f.id for f in fragmentos],
            documents=[f.text for f in fragmentos],
            metadatas=[f.metadata for f in fragmentos],
        )

        total_chunks += len(fragmentos)
        print(f"[INGESTION] {pdf_path.name}: {len(fragmentos)} chunks indexados.")

    print(f"[INGESTION] Total de chunks indexados: {total_chunks}")
    return total_chunks
