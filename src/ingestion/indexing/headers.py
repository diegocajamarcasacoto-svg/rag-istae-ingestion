"""Encabezado de contexto de cada fragmento, para la búsqueda (nunca se envía al LLM).

Un fragmento corto («Las horas … hasta máximo cinco (5) años…») no dice de qué norma ni de qué artículo es.
El encabezado lo agrega, de forma determinista, a partir de ``units.jsonl`` (unidad de cada fragmento) y
del catálogo normativo:

    [EXT-RRA] Reglamento de Régimen Académico (RRA) · CES · CAPÍTULO I VINCULACIÓN CON LA SOCIEDAD · Art. 43. Características…
    [EXT-MEE24] Modelo de Evaluación Externa 2024… (MEE24) · CACES · Indicador 4.1.8 ACOMPAÑAMIENTO PEDAGÓGICO A ESTUDIANTES · Evidencias

No usa los ``headings`` de Docling: en los DOCX faltan en el 65 % de los fragmentos.

**Indicadores (EXT09, EXT10):** las secciones «Estándar», «Descripción», «Evidencias»… heredan el indicador
que las precede (título ``N.N.N. INDICADOR …`` en mayúsculas). El contexto se reinicia con un título de
primer nivel (``5. GLOSARIO``) o con otro indicador.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass, field

from ingestion.catalog import CatalogEntry

HEADER_VERSION = "1.0.0"
SEPARATOR = " · "

DEFAULT_INDICATOR_PATTERN = r"^(?P<number>\d+(?:\.\d+)+)\.?\s+INDICADOR\s+(?P<name>.+?)\s*$"
DEFAULT_TOP_LEVEL_PATTERN = r"^\d+\.?\s+\S"
# Segmentos de la ruta de la unidad que se consideran estructura real (el detector de unidades a veces
# toma como ruta una línea del texto, p. ej. «Y en la Disposición transitoria…» en EXT09).
STRUCTURAL_SEGMENT = re.compile(r"^(T[ÍI]TULO|CAP[ÍI]TULO|SECCI[ÓO]N|PAR[ÁA]GRAFO|DISPOSICI[ÓO]N(ES)?)\b", re.IGNORECASE)
PATH_SEPARATOR = "›"


@dataclass(frozen=True)
class HeaderOptions:
    include_issuer: bool = True
    include_path: bool = True
    indicator_pattern: str = DEFAULT_INDICATOR_PATTERN
    top_level_pattern: str = DEFAULT_TOP_LEVEL_PATTERN

    @classmethod
    def from_dict(cls, data: dict | None) -> HeaderOptions:
        data = data or {}
        unknown = set(data) - set(cls.__dataclass_fields__)
        if unknown:
            raise ValueError(f"Opciones de encabezado desconocidas: {sorted(unknown)}")
        return cls(**data)


@dataclass
class ContextHeaderBuilder:
    """Calcula el encabezado de cada fragmento. Se construye una vez con las unidades y el catálogo."""

    units: list[dict]
    catalog: dict[str, CatalogEntry]
    options: HeaderOptions = field(default_factory=HeaderOptions)

    def __post_init__(self) -> None:
        self._indicator = re.compile(self.options.indicator_pattern)
        self._top_level = re.compile(self.options.top_level_pattern)
        self._unit_by_chunk: dict[str, dict] = {}
        self._indicator_by_unit: dict[str, str] = {}
        for unit in self.units:
            for chunk_id in unit.get("chunk_ids") or []:
                self._unit_by_chunk[chunk_id] = unit
        self._assign_indicators()

    def _assign_indicators(self) -> None:
        by_document: dict[str, list[dict]] = {}
        for unit in self.units:
            by_document.setdefault(unit["document_id"], []).append(unit)
        for units in by_document.values():
            units.sort(key=lambda u: (u.get("first_chunk_index") is None, u.get("first_chunk_index") or 0))
            current = ""
            for unit in units:
                title = (unit.get("title") or "").strip()
                match = self._indicator.match(title)
                if match:
                    current = f"Indicador {match.group('number')} {match.group('name').strip()}"
                elif unit.get("kind") != "seccion" or self._top_level.match(title):
                    current = ""
                if current:
                    self._indicator_by_unit[unit["unit_id"]] = current

    def unit_for(self, chunk_id: str) -> dict | None:
        return self._unit_by_chunk.get(chunk_id)

    def header_for(self, chunk_id: str, document_id: str | None = None) -> str:
        """Encabezado del fragmento; si no hay unidad, solo la norma."""
        unit = self.unit_for(chunk_id)
        document_id = (unit or {}).get("document_id") or document_id or chunk_id.split(":", 1)[0]
        parts = [self._document_part(document_id)]
        if unit is None:
            return SEPARATOR.join(p for p in parts if p)
        entry = self.catalog.get(document_id)
        if self.options.include_issuer and entry and entry.issuer:
            parts.append(entry.issuer)
        if self.options.include_path:
            parts.append(structural_path(unit.get("path") or ""))
        indicator = self._indicator_by_unit.get(unit["unit_id"])
        if indicator:
            parts.append(indicator)
        parts.append(self._unit_part(unit, indicator))
        return SEPARATOR.join(_dedupe(p for p in parts if p))

    def _document_part(self, document_id: str) -> str:
        entry = self.catalog.get(document_id)
        if entry is None:
            return f"[{document_id}]"
        name = entry.name
        if entry.acronym and entry.acronym.lower() not in name.lower():
            name = f"{name} ({entry.acronym})"
        return f"[{entry.code}] {name}"

    @staticmethod
    def _unit_part(unit: dict, indicator: str | None) -> str:
        kind, label, title = unit.get("kind"), (unit.get("label") or "").strip(), (unit.get("title") or "").strip()
        if kind == "preambulo":
            return ""
        if kind == "seccion":  # «Sección 50» no informa; el título sí (salvo que repita el indicador)
            return "" if indicator and indicator.split(" ", 2)[-1] in title else title
        if label and title:
            return f"{label}. {title}"
        return label or title


def structural_path(path: str) -> str:
    """Conserva solo los segmentos estructurales de la ruta (``TÍTULO XI … › DISPOSICIONES GENERALES``)."""
    segments = [" ".join(s.split()) for s in path.split(PATH_SEPARATOR)]
    return f" {PATH_SEPARATOR} ".join(s for s in segments if s and STRUCTURAL_SEGMENT.match(s))


def _dedupe(parts: Iterable[str]) -> list[str]:
    seen, result = set(), []
    for part in parts:
        key = part.casefold()
        if key not in seen:
            seen.add(key)
            result.append(part)
    return result
