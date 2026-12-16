"""Construye una colección Qdrant según una ``CollectionSpec``.

Pasos (``CollectionBuilder.build``):
1. Encabezados de contexto (si la especificación los usa).
2. Lectura de la colección origen, solo lectura (si algún vector se copia): vectores y payload por ``chunk_id``.
3. Creación de la colección destino con vectores con nombre (nunca sobre una existente sin ``recreate``).
4. Carga por lotes: vectores copiados o calculados con E5, payload original + campos de texto + metadatos.
5. Índices de texto (tokenización por defecto, la única que admite Qdrant local) sobre cada campo de texto.
6. Verificación: número de puntos, IDs y, en los vectores copiados, igualdad exacta con la origen.

No modifica la colección origen ni los fragmentos: los ``chunk_id`` y el payload original se conservan.
"""

from __future__ import annotations

import time
import uuid
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Protocol

from ingestion.indexing.headers import HEADER_VERSION, ContextHeaderBuilder
from ingestion.indexing.spec import CollectionSpec
from ingestion.text_normalization import NORMALIZATION_VERSION, normalize

BUILDER_VERSION = "1.0.0"
METADATA_KEY = "_index_metadata"


class Embedder(Protocol):
    dimension: int

    def encode(self, passages: Sequence[str]) -> list[list[float]]: ...


def stable_point_id(chunk_id: str) -> str:
    """Mismo ID que ``scripts/lb1_index_vectors.py`` (LB-1): UUID5 reproducible a partir del ``chunk_id``."""
    return str(uuid.uuid5(uuid.NAMESPACE_URL, "rag-istae:" + chunk_id))


def json_safe(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    return str(value)


@dataclass
class SourcePoint:
    point_id: Any
    vector: list[float] | None
    payload: dict


@dataclass
class BuildReport:
    collection_name: str
    spec_sha256: str
    points: int = 0
    computed_vectors: dict[str, int] = field(default_factory=dict)
    copied_vectors: dict[str, int] = field(default_factory=dict)
    text_indexes: list[str] = field(default_factory=list)
    verification: dict[str, Any] = field(default_factory=dict)
    seconds: float = 0.0


class CollectionBuilder:
    def __init__(self, client: Any, spec: CollectionSpec, *, embedder_factory: Callable[[], Embedder] | None = None,
                 batch_size: int = 32, log: Callable[[str], None] = print) -> None:
        self.client = client
        self.spec = spec
        self.embedder_factory = embedder_factory
        self.batch_size = batch_size
        self.log = log
        self._embedder: Embedder | None = None

    # -- pasos ---------------------------------------------------------------------------------------------

    def headers(self, chunks: list[dict], units: list[dict], catalog: dict) -> dict[str, str]:
        if not self.spec.uses_header:
            return {}
        builder = ContextHeaderBuilder(units, catalog, self.spec.header)
        return {c["chunk_id"]: builder.header_for(c["chunk_id"], c.get("document_id")) for c in chunks}

    def read_source(self, chunk_ids: set[str]) -> dict[str, SourcePoint]:
        """Lee la colección origen (solo lectura) y la indexa por ``chunk_id``."""
        from qdrant_client import models  # noqa: F401  (solo para dejar explícita la dependencia)

        name = self.spec.source_collection
        if not self.client.collection_exists(name):
            raise RuntimeError(f"No existe la colección origen: {name}")
        points: dict[str, SourcePoint] = {}
        offset = None
        while True:
            batch, offset = self.client.scroll(collection_name=name, limit=512, offset=offset,
                                               with_payload=True, with_vectors=True)
            for point in batch:
                vector = point.vector
                if isinstance(vector, dict):
                    vector = vector.get(self.spec.source_vector or "")
                elif self.spec.source_vector:
                    raise ValueError(f"La colección origen no tiene el vector con nombre {self.spec.source_vector!r}")
                chunk_id = (point.payload or {}).get("chunk_id")
                points[chunk_id] = SourcePoint(point.id, list(vector) if vector is not None else None,
                                               dict(point.payload or {}))
            if offset is None:
                break
        missing = chunk_ids - set(points)
        extra = set(points) - chunk_ids
        if missing or extra:
            raise RuntimeError(f"La colección origen no coincide con chunks.jsonl: faltan {len(missing)}, "
                               f"sobran {len(extra)} (p. ej. {sorted(missing or extra)[:3]})")
        return points

    def create_collection(self, dimension: int, *, recreate: bool) -> None:
        from qdrant_client import models

        name = self.spec.collection_name
        if self.client.collection_exists(name):
            if not recreate:
                raise RuntimeError(f"La colección {name} ya existe; use recreate=True (--recreate) para reconstruirla.")
            self.log(f"Eliminando la colección existente {name} (recreate)")
            self.client.delete_collection(name)
        self.client.create_collection(
            collection_name=name,
            vectors_config={v.name: models.VectorParams(size=dimension, distance=models.Distance.COSINE)
                            for v in self.spec.vectors},
        )

    def create_text_indexes(self) -> list[str]:
        from qdrant_client import models

        for text_field in self.spec.text_fields:
            self.client.create_payload_index(
                collection_name=self.spec.collection_name, field_name=text_field.name,
                field_schema=models.TextIndexParams(type=models.TextIndexType.TEXT, tokenizer=models.TokenizerType.WORD,
                                                    lowercase=True, scoring=True),
                wait=True,
            )
        return [t.name for t in self.spec.text_fields]

    # -- construcción ---------------------------------------------------------------------------------------

    def build(self, chunks: list[dict], units: list[dict], catalog: dict, *, recreate: bool = False,
              source_metadata: dict | None = None) -> BuildReport:
        from qdrant_client import models

        started = time.perf_counter()
        spec = self.spec
        report = BuildReport(spec.collection_name, spec.sha256())
        chunk_ids = {c["chunk_id"] for c in chunks}
        if len(chunk_ids) != len(chunks):
            raise ValueError("chunks.jsonl tiene chunk_id repetidos.")

        headers = self.headers(chunks, units, catalog)
        self.log(f"[1/5] Encabezados: {len(headers):,}" if headers else "[1/5] Sin encabezados (no los usa la especificación)")

        source = self.read_source(chunk_ids) if spec.copies_vectors else {}
        if source:
            self.log(f"[2/5] Colección origen {spec.source_collection}: {len(source):,} puntos leídos (solo lectura)")

        needs_model = any(v.source != "copy" for v in spec.vectors)
        if needs_model:
            if self.embedder_factory is None:
                raise ValueError("La especificación calcula vectores, pero no hay embedder_factory.")
            self._embedder = self.embedder_factory()
        dimension = (len(next(iter(source.values())).vector) if source else self._embedder.dimension)
        self.create_collection(dimension, recreate=recreate)
        self.log(f"[3/5] Colección {spec.collection_name} creada ({dimension} dim; vectores "
                 f"{', '.join(v.name for v in spec.vectors)})")

        metadata = {
            "collection": spec.collection_name, "spec_sha256": report.spec_sha256,
            "builder_version": BUILDER_VERSION, "header_version": HEADER_VERSION,
            "normalization_version": NORMALIZATION_VERSION, "source_collection": spec.source_collection,
            "built_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), **(source_metadata or {}),
        }
        for vector in spec.vectors:
            (report.copied_vectors if vector.source == "copy" else report.computed_vectors)[vector.name] = 0

        total = len(chunks)
        for start in range(0, total, self.batch_size):
            batch = chunks[start:start + self.batch_size]
            texts = [c["text"] for c in batch]
            header_texts = [f"{headers[c['chunk_id']]}\n{c['text']}" if headers else c["text"] for c in batch]
            vectors_by_name: dict[str, list[list[float]]] = {}
            for vector in spec.vectors:
                if vector.source == "copy":
                    vectors_by_name[vector.name] = [source[c["chunk_id"]].vector for c in batch]
                    report.copied_vectors[vector.name] += len(batch)
                else:
                    passages = texts if vector.source == "text" else header_texts
                    vectors_by_name[vector.name] = self._embedder.encode(passages)
                    report.computed_vectors[vector.name] += len(batch)
            points = []
            for i, chunk in enumerate(batch):
                cid = chunk["chunk_id"]
                if source:
                    payload = {k: v for k, v in source[cid].payload.items() if k != METADATA_KEY}
                    payload["_source_index_metadata"] = source[cid].payload.get(METADATA_KEY)
                    point_id = source[cid].point_id
                else:
                    payload = {k: json_safe(v) for k, v in chunk.items()}
                    point_id = stable_point_id(cid)
                if headers:
                    payload["context_header"] = headers[cid]
                for text_field in spec.text_fields:
                    raw = texts[i] if text_field.source == "text" else header_texts[i]
                    payload[text_field.name] = normalize(raw, text_field.normalization)
                payload[METADATA_KEY] = metadata
                points.append(models.PointStruct(
                    id=point_id, payload=payload,
                    vector={name: vectors[i] for name, vectors in vectors_by_name.items()},
                ))
            self.client.upsert(collection_name=spec.collection_name, points=points, wait=True)
            done = start + len(batch)
            if done == total or done % 1000 < self.batch_size:
                self.log(f"[4/5] Puntos cargados: {done:,}/{total:,}")

        report.text_indexes = self.create_text_indexes()
        report.verification = self.verify(chunk_ids, source)
        report.points = report.verification["points"]
        report.seconds = round(time.perf_counter() - started, 1)
        status = "OK" if report.verification["passed"] else "ERROR"
        self.log(f"[5/5] Verificación {status}: {report.verification}")
        return report

    def verify(self, chunk_ids: set[str], source: dict[str, SourcePoint], sample: int = 200) -> dict[str, Any]:
        name = self.spec.collection_name
        count = self.client.count(collection_name=name, exact=True).count
        result: dict[str, Any] = {"points": count, "expected": len(chunk_ids), "copied_vectors_checked": 0,
                                  "copied_vectors_equal": True}
        copied = [v.name for v in self.spec.vectors if v.source == "copy"]
        if source and copied:
            ids = sorted(chunk_ids)[:: max(1, len(chunk_ids) // sample)][:sample]
            stored = self.client.retrieve(collection_name=name, ids=[source[c].point_id for c in ids],
                                          with_vectors=copied)
            by_id = {p.id: p for p in stored}
            for cid in ids:
                point = by_id.get(source[cid].point_id)
                for vname in copied:
                    equal = point is not None and _close(point.vector[vname], source[cid].vector)
                    result["copied_vectors_equal"] &= equal
                result["copied_vectors_checked"] += 1
        result["passed"] = count == len(chunk_ids) and result["copied_vectors_equal"]
        return result


def _close(a: Sequence[float], b: Sequence[float], tol: float = 1e-6) -> bool:
    return len(a) == len(b) and all(abs(x - y) <= tol for x, y in zip(a, b))
