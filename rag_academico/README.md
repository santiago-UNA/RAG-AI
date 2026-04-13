# RAG Académico - Reducir Alucinaciones con Evidencia y Citas

Proyecto para el curso **EIF420 (UCR)**.

El objetivo es comparar respuestas de un LLM **sin recuperación de contexto** vs **con RAG**, para evidenciar cómo las citas y la recuperación de fragmentos reducen alucinaciones.

## Estructura del proyecto

```plaintext
rag_academico/
├── corpus/              # PDFs y documentos del curso
├── chroma_db/           # Vector store persistente (ChromaDB)
├── logs/                # JSON logs de consultas
├── src/
│   ├── __init__.py
│   ├── init.py          # Archivo incluido para respetar la guía de estructura
│   ├── ingestion.py     # Carga, extracción y chunking de PDFs
│   ├── retrieval.py     # Búsqueda top-k en ChromaDB
│   ├── generation.py    # Llamadas a OpenAI con y sin contexto
│   └── logger.py        # Persistencia de consultas en logs/consultas.json
├── main.py              # CLI interactivo principal
├── demo_pp1.py          # Demostración automática (3 consultas)
├── requirements.txt
└── README.md
```

## Requisitos

- Python 3.10+
- Clave de OpenAI con acceso a modelos de chat y embeddings

## Instalación

1. Entrar al proyecto:

```bash
cd rag_academico
```

1. Crear entorno virtual e instalar dependencias:

```bash
python -m venv .venv
# Windows PowerShell
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

1. Configurar variables de entorno:

- Copiar `.env.example` a `.env`
- Colocar tu clave real en `OPENAI_API_KEY`

Ejemplo de `.env`:

```env
OPENAI_API_KEY=sk-...
OPENAI_CHAT_MODEL=gpt-4.1-mini
```

## Preparar corpus

Coloca tus PDFs del curso en:

- `corpus/`

## Uso del CLI interactivo

Ejecutar:

```bash
python main.py
```

El CLI te permite:

- Reindexar corpus al inicio (opcional)
- Elegir modo:
  - `1` Solo RAG
  - `2` Comparación RAG vs Sin-RAG
- Ver chunks recuperados antes de responder
- Guardar logs automáticos en `logs/consultas.json`

## Demo automática PP1

Ejecutar:

```bash
python demo_pp1.py
```

Este script:

- Reindexa el corpus
- Corre 3 consultas de prueba
- Muestra comparación SIN RAG vs CON RAG
- Guarda resultados en `logs/consultas.json` como evidencia académica

## Prompt del sistema para modo RAG

El sistema usa exactamente el siguiente prompt en `generation.py`:

> "Eres un asistente académico. Responde ÚNICAMENTE basándote en los fragmentos de documentos proporcionados. Al final de tu respuesta, incluye una sección '📚 Fuentes:' listando cada documento y página usada. Si la información no está en los fragmentos, di explícitamente que no tienes evidencia suficiente."

## Notas de diseño

- Chunks: `chunk_size=500` y `chunk_overlap=50`
- Retrieval: top-k configurable (default `k=3`)
- Metadatos por chunk: nombre de archivo, página y número de chunk
- Logging: guarda timestamp, query, modo, chunks y respuesta

## Sugerencia para reporte académico

Para evidenciar reducción de alucinaciones, compara en tu informe:

- Respuesta sin RAG (puede sonar plausible, pero sin trazabilidad)
- Respuesta con RAG + sección de fuentes (trazable y verificable)

Con esto puedes discutir calidad, verificabilidad y confiabilidad del sistema.
