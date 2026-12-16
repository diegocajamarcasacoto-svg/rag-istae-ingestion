"""Especificación declarativa de una colección Qdrant (``config/collections/<colección>.json``).

Una especificación dice **qué** tiene la colección; ``builder.CollectionBuilder`` sabe **cómo** construirla.
Así, cada colección del proyecto queda descrita en un archivo versionado y se puede reconstruir igual.

Ejemplo con un vector copiado de otra colección::

    {
      "collection_name": "istae_chunks_e5_v2",
      "source_collection": "istae_chunks_e5_base",
      "vectors": [{"name": "e5", "source": "copy"}, {"name": "e5_ctx", "source": "header_text"}],
      "text_fields": [{"name": "text", "source": "text", "normalization": "none"}, ...],
      "header": {"include_issuer": true, "include_path": true}
    }

Fuentes de un vector: ``copy`` (el vector de ``source_collection``, sin recalcular), ``text`` (E5 sobre el
fragmento) o ``header_text`` (E5 sobre encabezado + fragmento). Fuentes de un campo de texto: ``text`` o
``header_text``, con una normalización de ``ingestion.text_normalization.MODES``.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

from ingestion.indexing.headers import HeaderOptions
from ingestion.text_normalization import MODES

VECTOR_SOURCES = ("copy", "text", "header_text")
TEXT_SOURCES = ("text", "header_text")
# El campo «text» es el que leen la consulta (contexto parcial) y el LLM: siempre el fragmento original.
ORIGINAL_TEXT_FIELD = "text"


@dataclass(frozen=True)
class VectorField:
    name: str
    source: str


@dataclass(frozen=True)
class TextField:
    name: str
    source: str
    normalization: str = "none"


@dataclass(frozen=True)
class CollectionSpec:
    collection_name: str
    vectors: tuple[VectorField, ...]
    text_fields: tuple[TextField, ...]
    description: str = ""
    source_collection: str | None = None
    source_vector: str | None = None  # nombre del vector en la colección origen; None = vector sin nombre
    header: HeaderOptions = field(default_factory=HeaderOptions)

    @property
    def uses_header(self) -> bool:
        return any(v.source == "header_text" for v in self.vectors) or any(
            t.source == "header_text" for t in self.text_fields)

    @property
    def copies_vectors(self) -> bool:
        return any(v.source == "copy" for v in self.vectors)

    def to_dict(self) -> dict:
        data = asdict(self)
        data["vectors"] = [asdict(v) for v in self.vectors]
        data["text_fields"] = [asdict(t) for t in self.text_fields]
        data["header"] = asdict(self.header)
        return data

    def sha256(self) -> str:
        """Huella de la especificación (orden de claves fijo): identifica la receta de la colección."""
        canonical = json.dumps(self.to_dict(), ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    def validate(self) -> None:
        if not self.collection_name:
            raise ValueError("collection_name es obligatorio.")
        if self.source_collection and self.source_collection == self.collection_name:
            raise ValueError("La colección destino no puede ser la colección origen (se protege LB-1).")
        names = [v.name for v in self.vectors]
        if not names or len(set(names)) != len(names):
            raise ValueError(f"Se necesita al menos un vector y nombres únicos: {names}")
        for vector in self.vectors:
            if vector.source not in VECTOR_SOURCES:
                raise ValueError(f"Fuente de vector desconocida {vector.source!r}; use {VECTOR_SOURCES}.")
            if vector.source == "copy" and not self.source_collection:
                raise ValueError(f"El vector {vector.name!r} se copia, pero falta source_collection.")
        fields = [t.name for t in self.text_fields]
        if len(set(fields)) != len(fields):
            raise ValueError(f"Nombres de campos de texto repetidos: {fields}")
        for text_field in self.text_fields:
            if text_field.source not in TEXT_SOURCES:
                raise ValueError(f"Fuente de texto desconocida {text_field.source!r}; use {TEXT_SOURCES}.")
            if text_field.normalization not in MODES:
                raise ValueError(f"Normalización desconocida {text_field.normalization!r}; use {MODES}.")
        original = next((t for t in self.text_fields if t.name == ORIGINAL_TEXT_FIELD), None)
        if original and (original.source, original.normalization) != ("text", "none"):
            raise ValueError("El campo «text» debe ser el fragmento original (source=text, normalization=none).")


def spec_from_dict(data: dict) -> CollectionSpec:
    known = {"collection_name", "description", "source_collection", "source_vector", "vectors", "text_fields", "header"}
    unknown = set(data) - known
    if unknown:
        raise ValueError(f"Claves desconocidas en la especificación: {sorted(unknown)}")
    spec = CollectionSpec(
        collection_name=data["collection_name"],
        description=data.get("description", ""),
        source_collection=data.get("source_collection"),
        source_vector=data.get("source_vector"),
        vectors=tuple(VectorField(**v) for v in data.get("vectors", [])),
        text_fields=tuple(TextField(**t) for t in data.get("text_fields", [])),
        header=HeaderOptions.from_dict(data.get("header")),
    )
    spec.validate()
    return spec


def load_spec(path: Path) -> CollectionSpec:
    return spec_from_dict(json.loads(Path(path).read_text(encoding="utf-8")))
