"""Script de demostración automática para PP1.

Ejecuta 3 consultas de prueba en modo comparación:
- Respuesta sin RAG
- Respuesta con RAG

Además, guarda todo en logs/consultas.json como evidencia académica.
"""

from __future__ import annotations

from src.generation import responder_con_rag, responder_sin_rag
from src.ingestion import construir_indice
from src.logger import guardar_consulta
from src.retrieval import recuperar_chunks


CONSULTAS_DEMO = [
    "¿Cuáles son los objetivos principales del curso EIF420?",
    "Explica la diferencia entre precisión y recall en evaluación de sistemas de información.",
    "¿Qué recomendaciones da el material sobre buenas prácticas para reducir alucinaciones en sistemas basados en LLM?",
]


def main() -> None:
    """Ejecuta la demo completa de comparación y guarda evidencia en logs."""
    print("=== Demo PP1: Comparación RAG vs Sin-RAG ===")

    # Para la demo académica, reindexamos siempre para reproducibilidad.
    total_chunks = construir_indice(limpiar_antes=True)
    print(f"[INGESTION] Chunks indexados: {total_chunks}")

    for idx, query in enumerate(CONSULTAS_DEMO, start=1):
        print(f"\n--- Consulta {idx} ---")
        print(f"Pregunta: {query}")

        chunks = recuperar_chunks(query=query, k=3)

        print("[Chunks recuperados]")
        if chunks:
            for i, chunk in enumerate(chunks, start=1):
                print(
                    f"  {i}. {chunk['source']} (página {chunk['page']}) | score={chunk['score']}"
                )
        else:
            print("  No se recuperaron chunks.")

        respuesta_sin_rag = responder_sin_rag(query)
        respuesta_con_rag = responder_con_rag(query, chunks)

        print("\n[Respuesta SIN RAG]")
        print(respuesta_sin_rag)
        print("\n[Respuesta CON RAG]")
        print(respuesta_con_rag)

        guardar_consulta(
            query=query,
            modo="sin_rag",
            chunks_recuperados=[],
            respuesta=respuesta_sin_rag,
        )
        guardar_consulta(
            query=query,
            modo="con_rag",
            chunks_recuperados=chunks,
            respuesta=respuesta_con_rag,
        )

    print("\n[DEMO] Finalizada. Revisa logs/consultas.json para la evidencia.")


if __name__ == "__main__":
    main()
