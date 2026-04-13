"""CLI principal del proyecto RAG Académico.

Flujo general:
1) Permite reindexar corpus (opcional).
2) Permite elegir modo:
   - Solo RAG
   - Comparación RAG vs Sin-RAG
3) Muestra chunks recuperados.
4) Muestra respuesta(s) y guarda logs automáticamente.
"""

from __future__ import annotations

from src.generation import responder_con_rag, responder_sin_rag
from src.ingestion import construir_indice
from src.logger import guardar_consulta
from src.retrieval import recuperar_chunks


def _imprimir_chunks(chunks: list[dict]) -> None:
    """Imprime los chunks recuperados de forma legible para revisión humana."""
    if not chunks:
        print("\n[RETRIEVAL] No se recuperaron chunks.\n")
        return

    print("\n[RETRIEVAL] Chunks recuperados:")
    for i, chunk in enumerate(chunks, start=1):
        fuente = chunk.get("source", "desconocido")
        pagina = chunk.get("page", "?")
        score = chunk.get("score", 0)
        texto = str(chunk.get("text", "")).replace("\n", " ").strip()
        preview = texto[:220] + ("..." if len(texto) > 220 else "")

        print(f"  {i}. Fuente={fuente} | Página={pagina} | Score={score}")
        print(f"     Texto: {preview}")

    print()


def _menu_modo() -> str:
    """Solicita al usuario el modo de ejecución del sistema."""
    print("Selecciona modo de ejecución:")
    print("  1) Solo RAG")
    print("  2) Comparación RAG vs Sin-RAG")

    while True:
        opcion = input("Ingresa 1 o 2: ").strip()
        if opcion in {"1", "2"}:
            return opcion
        print("Opción inválida. Intenta de nuevo.")


def main() -> None:
    """Punto de entrada del CLI interactivo."""
    print("=== RAG Académico - EIF420 ===")
    print("Reducir alucinaciones con evidencia y citas")

    # Reindexado opcional al inicio para facilitar pruebas del curso.
    reindexar = input("¿Deseas (re)indexar los PDFs en /corpus? (s/n): ").strip().lower()
    if reindexar == "s":
        total = construir_indice(limpiar_antes=True)
        print(f"[INGESTION] Proceso completado. Chunks indexados: {total}\n")

    modo = _menu_modo()

    while True:
        query = input("\nEscribe tu consulta (o 'salir'): ").strip()
        if query.lower() == "salir":
            print("Sesión finalizada.")
            break
        if not query:
            print("La consulta está vacía. Intenta de nuevo.")
            continue

        chunks = recuperar_chunks(query=query, k=3)
        _imprimir_chunks(chunks)

        if modo == "1":
            respuesta_rag = responder_con_rag(query, chunks)
            print("[RESPUESTA CON RAG]")
            print(respuesta_rag)

            guardar_consulta(
                query=query,
                modo="con_rag",
                chunks_recuperados=chunks,
                respuesta=respuesta_rag,
            )
            print("[LOG] Consulta guardada en logs/consultas.json")

        else:
            respuesta_sin_rag = responder_sin_rag(query)
            respuesta_rag = responder_con_rag(query, chunks)

            print("[RESPUESTA SIN RAG]")
            print(respuesta_sin_rag)
            print("\n[RESPUESTA CON RAG]")
            print(respuesta_rag)

            # Guardamos dos entradas separadas para facilitar análisis comparativo.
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
                respuesta=respuesta_rag,
            )
            print("[LOG] Resultados de comparación guardados en logs/consultas.json")


if __name__ == "__main__":
    main()
