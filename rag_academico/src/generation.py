"""Módulo de generación de respuestas con y sin RAG.

Este archivo encapsula las llamadas a OpenAI para:
1) Responder sin contexto externo (baseline sin RAG).
2) Responder con contexto recuperado (modo RAG con evidencia y citas).
"""

from __future__ import annotations

import os
from typing import Dict, List

from dotenv import load_dotenv
from openai import OpenAI


# Cargamos variables de entorno (.env) para obtener OPENAI_API_KEY y modelos.
load_dotenv()


# Prompt del sistema solicitado por la especificación de PP1.
SYSTEM_PROMPT_RAG = (
    "Eres un asistente académico. Responde ÚNICAMENTE basándote en los fragmentos "
    "de documentos proporcionados. Al final de tu respuesta, incluye una sección "
    "'📚 Fuentes:' listando cada documento y página usada. Si la información no está "
    "en los fragmentos, di explícitamente que no tienes evidencia suficiente."
)


def _get_openai_client() -> OpenAI:
    """Crea el cliente de OpenAI.

    Validamos la presencia de OPENAI_API_KEY para fallar de forma explícita y útil.
    """
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise ValueError(
            "Falta OPENAI_API_KEY. Crea un archivo .env en la raíz del proyecto."
        )

    return OpenAI(api_key=api_key)


def _get_chat_model() -> str:
    """Obtiene el modelo de chat desde variable de entorno o default.

    Se usa un modelo actual y económico por defecto.
    """
    return os.getenv("OPENAI_CHAT_MODEL", "gpt-4.1-mini")


def responder_sin_rag(query: str) -> str:
    """Genera respuesta sin recuperación de contexto (baseline)."""
    client = _get_openai_client()

    response = client.responses.create(
        model=_get_chat_model(),
        input=[
            {
                "role": "system",
                "content": "Eres un asistente académico útil y claro.",
            },
            {"role": "user", "content": query},
        ],
        temperature=0.2,
    )

    return response.output_text.strip()


def _formatear_contexto(chunks: List[Dict[str, object]]) -> str:
    """Convierte chunks recuperados en un bloque de contexto legible para el modelo."""
    if not chunks:
        return "No se recuperaron fragmentos relevantes."

    partes: List[str] = []

    for i, chunk in enumerate(chunks, start=1):
        source = chunk.get("source", "desconocido")
        page = chunk.get("page", "?")
        text = chunk.get("text", "")

        partes.append(
            f"[Fragmento {i}] Fuente: {source} | Página: {page}\n{text}"
        )

    return "\n\n".join(partes)


def responder_con_rag(query: str, chunks: List[Dict[str, object]]) -> str:
    """Genera respuesta usando contexto recuperado y forzando estilo con citas."""
    client = _get_openai_client()
    contexto = _formatear_contexto(chunks)

    # Estructuramos el prompt para separar claramente pregunta y evidencia.
    user_prompt = (
        "Pregunta del estudiante:\n"
        f"{query}\n\n"
        "Fragmentos de evidencia disponibles:\n"
        f"{contexto}\n\n"
        "Instrucción final: responde solo con base en esos fragmentos y agrega citas."
    )

    response = client.responses.create(
        model=_get_chat_model(),
        input=[
            {"role": "system", "content": SYSTEM_PROMPT_RAG},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0.1,
    )

    return response.output_text.strip()
