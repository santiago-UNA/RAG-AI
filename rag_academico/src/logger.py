"""Módulo de logging de consultas para evidencia académica.

Cada interacción se guarda en logs/consultas.json para que el equipo del curso
pueda revisar qué se consultó, qué evidencias se recuperaron y qué respondió el sistema.
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Dict, List


PROJECT_ROOT = Path(__file__).resolve().parent.parent
LOGS_DIR = PROJECT_ROOT / "logs"
LOG_FILE = LOGS_DIR / "consultas.json"


def _cargar_logs() -> List[Dict[str, object]]:
    """Lee el archivo de logs existente o retorna lista vacía si no existe."""
    if not LOG_FILE.exists():
        return []

    try:
        return json.loads(LOG_FILE.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        # Si el JSON está corrupto, no detenemos el sistema;
        # iniciamos de cero para mantener continuidad del flujo.
        return []


def guardar_consulta(
    query: str,
    modo: str,
    chunks_recuperados: List[Dict[str, object]],
    respuesta: str,
) -> None:
    """Agrega una consulta al log en formato JSON.

    Campos requeridos por la PP1:
    - timestamp
    - query
    - modo (sin_rag / con_rag)
    - chunks_recuperados
    - respuesta
    """
    LOGS_DIR.mkdir(parents=True, exist_ok=True)

    registros = _cargar_logs()
    registros.append(
        {
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "query": query,
            "modo": modo,
            "chunks_recuperados": chunks_recuperados,
            "respuesta": respuesta,
        }
    )

    LOG_FILE.write_text(
        json.dumps(registros, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
