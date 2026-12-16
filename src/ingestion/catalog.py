"""Lectura del catálogo normativo (``catalogo_normativo.json``).

El catálogo lo genera ``rag-istae-api`` desde la matriz de reglamentos y se copia a
``storage/catalog/`` con ``rag-istae-query/scripts/import_catalog.py``. Ingestión solo lo lee.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class CatalogEntry:
    document_id: str
    code: str
    name: str
    issuer: str = ""
    rank: int | None = None
    rank_label: str = ""

    @property
    def acronym(self) -> str:
        """Sigla corta del código: ``EXT-RRA`` → ``RRA``; ``INT-PRAL-P`` → ``PRAL-P``."""
        head, _, rest = self.code.partition("-")
        return rest if head in ("EXT", "INT") and rest else self.code


def load_catalog_entries(path: Path) -> dict[str, CatalogEntry]:
    """``document_id`` → entrada del catálogo."""
    data = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    entries = {}
    for item in data["documents"]:
        entry = CatalogEntry(
            document_id=item["document_id"], code=item.get("code") or item["document_id"],
            name=item.get("name") or item["document_id"], issuer=item.get("issuer") or "",
            rank=item.get("rank"), rank_label=item.get("rank_label") or "",
        )
        entries[entry.document_id] = entry
    return entries
