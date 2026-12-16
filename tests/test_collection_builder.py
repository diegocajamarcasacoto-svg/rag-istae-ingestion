"""Especificación y construcción de colecciones (indexing/spec.py, indexing/builder.py).

Usa Qdrant en memoria y un embedder falso: no toca storage/ ni carga modelos.

    python -m unittest tests.test_collection_builder -v
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from qdrant_client import QdrantClient, models  # noqa: E402

from ingestion.catalog import CatalogEntry  # noqa: E402
from ingestion.indexing.builder import CollectionBuilder, stable_point_id  # noqa: E402
from ingestion.indexing.spec import load_spec, spec_from_dict  # noqa: E402

CHUNKS = [
    {"chunk_id": "EXT02:00001", "document_id": "EXT02", "text": "Artículo 43.- Las prácticas se convalidan hasta diez años."},
    {"chunk_id": "EXT02:00002", "document_id": "EXT02", "text": "Evaluación de los docentes."},
]
UNITS = [{"unit_id": "EXT02-art43", "document_id": "EXT02", "kind": "articulo", "label": "Art. 43",
          "title": "Prácticas", "path": "", "chunk_ids": ["EXT02:00001", "EXT02:00002"], "first_chunk_index": 1}]
CATALOG = {"EXT02": CatalogEntry("EXT02", "EXT-RRA", "Reglamento de Régimen Académico", "CES")}
SPEC = {
    "collection_name": "v2",
    "source_collection": "lb1",
    "vectors": [{"name": "e5", "source": "copy"}, {"name": "e5_ctx", "source": "header_text"}],
    "text_fields": [{"name": "text", "source": "text", "normalization": "none"},
                    {"name": "text_fold", "source": "text", "normalization": "fold"},
                    {"name": "text_ctx_fold", "source": "header_text", "normalization": "fold"}],
}


class FakeEmbedder:
    dimension = 3

    def __init__(self) -> None:
        self.calls: list[list[str]] = []

    def encode(self, passages):
        self.calls.append(list(passages))
        return [[1.0, 0.0, float(len(p) % 7) / 7] for p in passages]


class SpecTests(unittest.TestCase):
    def test_protects_source_collection(self) -> None:
        with self.assertRaises(ValueError):
            spec_from_dict({**SPEC, "collection_name": "lb1"})

    def test_copy_requires_source(self) -> None:
        with self.assertRaises(ValueError):
            spec_from_dict({**SPEC, "source_collection": None})

    def test_original_text_field_must_be_untouched(self) -> None:
        bad = {**SPEC, "text_fields": [{"name": "text", "source": "text", "normalization": "fold"}]}
        with self.assertRaises(ValueError):
            spec_from_dict(bad)

    def test_unknown_keys_and_normalizations(self) -> None:
        with self.assertRaises(ValueError):
            spec_from_dict({**SPEC, "top_k": 5})
        with self.assertRaises(ValueError):
            spec_from_dict({**SPEC, "text_fields": [{"name": "t", "source": "text", "normalization": "lemma"}]})

    def test_sha256_is_stable(self) -> None:
        self.assertEqual(spec_from_dict(SPEC).sha256(), spec_from_dict(dict(SPEC)).sha256())


class BuilderTests(unittest.TestCase):
    def setUp(self) -> None:
        self.client = QdrantClient(":memory:")
        self.client.create_collection("lb1", vectors_config=models.VectorParams(size=3, distance=models.Distance.COSINE))
        self.source_vectors = {c["chunk_id"]: [0.0, 1.0, 0.1 * (i + 1)] for i, c in enumerate(CHUNKS)}
        self.client.upsert("lb1", [models.PointStruct(
            id=stable_point_id(c["chunk_id"]), vector=self.source_vectors[c["chunk_id"]],
            payload={**c, "_index_metadata": {"embedding_model": "e5"}}) for c in CHUNKS])
        self.embedder = FakeEmbedder()
        self.builder = CollectionBuilder(self.client, spec_from_dict(SPEC), embedder_factory=lambda: self.embedder,
                                         batch_size=1, log=lambda _: None)

    def test_build_copies_control_vector_and_adds_fields(self) -> None:
        report = self.builder.build(CHUNKS, UNITS, CATALOG)
        self.assertTrue(report.verification["passed"])
        self.assertEqual(report.points, 2)
        self.assertEqual(report.copied_vectors, {"e5": 2})
        self.assertEqual(report.computed_vectors, {"e5_ctx": 2})
        point = self.client.retrieve("v2", ids=[stable_point_id("EXT02:00002")], with_vectors=True)[0]
        self.assertEqual(point.payload["text"], "Evaluación de los docentes.")  # original, para el LLM
        self.assertEqual(point.payload["text_fold"], "evaluacion de los docentes.")
        self.assertTrue(point.payload["text_ctx_fold"].startswith("[ext-rra] reglamento de regimen academico"))
        self.assertIn("[EXT-RRA]", point.payload["context_header"])
        self.assertEqual(point.payload["_source_index_metadata"], {"embedding_model": "e5"})
        # El vector del encabezado se calcula sobre encabezado + fragmento.
        self.assertTrue(self.embedder.calls[0][0].startswith("[EXT-RRA] Reglamento de Régimen Académico (RRA)"))

    def test_text_query_on_normalized_field(self) -> None:
        self.builder.build(CHUNKS, UNITS, CATALOG)
        hits = self.client.query_points("v2", query=models.TextQuery(text="evaluacion"), using="text_fold").points
        self.assertEqual([h.payload["chunk_id"] for h in hits], ["EXT02:00002"])

    def test_lb2_spec_builds_without_source_collection(self) -> None:
        spec = load_spec(Path(__file__).resolve().parents[1] / "config/collections/istae_chunks_e5_v2.json")
        client = QdrantClient(":memory:")
        builder = CollectionBuilder(client, spec, embedder_factory=lambda: self.embedder, batch_size=1, log=lambda _: None)
        report = builder.build(CHUNKS, UNITS, CATALOG)
        self.assertTrue(report.verification["passed"])
        self.assertEqual(report.computed_vectors, {"e5_ctx": 2})
        # Los campos que usa la consulta en LB-2 (rag-istae-query, query.baseline.LB2_REPRESENTATION).
        hits = client.query_points(spec.collection_name, query=models.TextQuery(text="evaluacion"), using="text_ctx_fold").points
        self.assertEqual([h.payload["text"] for h in hits], ["Evaluación de los docentes."])

    def test_refuses_existing_collection_without_recreate(self) -> None:
        self.builder.build(CHUNKS, UNITS, CATALOG)
        with self.assertRaises(RuntimeError):
            self.builder.build(CHUNKS, UNITS, CATALOG)
        self.assertTrue(self.builder.build(CHUNKS, UNITS, CATALOG, recreate=True).verification["passed"])

    def test_source_must_match_chunks(self) -> None:
        with self.assertRaises(RuntimeError):
            self.builder.build(CHUNKS + [{"chunk_id": "EXT02:00003", "document_id": "EXT02", "text": "x"}], UNITS, CATALOG)

    def test_source_collection_is_not_modified(self) -> None:
        self.builder.build(CHUNKS, UNITS, CATALOG)
        stored = self.client.retrieve("lb1", ids=[stable_point_id("EXT02:00001")], with_vectors=True)[0]
        self.assertNotIn("text_fold", stored.payload)
        self.assertEqual(self.client.count("lb1").count, 2)


if __name__ == "__main__":
    unittest.main()
