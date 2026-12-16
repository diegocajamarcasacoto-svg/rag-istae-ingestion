"""Encabezado de contexto de los fragmentos (indexing/headers.py).

    python -m unittest tests.test_context_headers -v
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ingestion.catalog import CatalogEntry  # noqa: E402
from ingestion.indexing.headers import ContextHeaderBuilder, HeaderOptions, structural_path  # noqa: E402

CATALOG = {
    "EXT02": CatalogEntry("EXT02", "EXT-RRA", "Reglamento de Régimen Académico", "CES"),
    "EXT01": CatalogEntry("EXT01", "EXT-LOES", "Ley Orgánica de Educación Superior (LOES)", "Asamblea Nacional"),
    "EXT09": CatalogEntry("EXT09", "EXT-MEE24", "Modelo de Evaluación Externa 2024", "CACES"),
}


def unit(uid, kind, label, title, path, chunks, first):
    return {"unit_id": uid, "document_id": uid.split("-")[0], "kind": kind, "label": label, "title": title,
            "path": path, "chunk_ids": chunks, "first_chunk_index": first}


UNITS = [
    unit("EXT02-art43", "articulo", "Art. 43", "Prácticas preprofesionales", "CAPÍTULO I VINCULACIÓN", ["EXT02:00100"], 100),
    unit("EXT01-preambulo", "preambulo", "Preámbulo", "", "", ["EXT01:00001"], 1),
    unit("EXT09-sec10", "seccion", "Sección 10", "4.1.8. INDICADOR ACOMPAÑAMIENTO PEDAGÓGICO", "Y en la Disposición transitoria", ["EXT09:00010"], 10),
    unit("EXT09-sec11", "seccion", "Sección 11", "Evidencias", "", ["EXT09:00011"], 11),
    unit("EXT09-sec12", "seccion", "Sección 12", "5. GLOSARIO", "", ["EXT09:00012"], 12),
    unit("EXT09-sec13", "seccion", "Sección 13", "Definiciones", "", ["EXT09:00013"], 13),
]


class HeaderTests(unittest.TestCase):
    def setUp(self) -> None:
        self.builder = ContextHeaderBuilder(UNITS, CATALOG)

    def test_article(self) -> None:
        self.assertEqual(self.builder.header_for("EXT02:00100"),
                         "[EXT-RRA] Reglamento de Régimen Académico (RRA) · CES · CAPÍTULO I VINCULACIÓN · "
                         "Art. 43. Prácticas preprofesionales")

    def test_acronym_not_repeated_and_preamble_has_no_unit_part(self) -> None:
        self.assertEqual(self.builder.header_for("EXT01:00001"),
                         "[EXT-LOES] Ley Orgánica de Educación Superior (LOES) · Asamblea Nacional")

    def test_indicator_is_inherited_and_noise_path_dropped(self) -> None:
        indicator = "Indicador 4.1.8 ACOMPAÑAMIENTO PEDAGÓGICO"
        self.assertEqual(self.builder.header_for("EXT09:00010"),
                         f"[EXT-MEE24] Modelo de Evaluación Externa 2024 (MEE24) · CACES · {indicator}")
        self.assertEqual(self.builder.header_for("EXT09:00011"),
                         f"[EXT-MEE24] Modelo de Evaluación Externa 2024 (MEE24) · CACES · {indicator} · Evidencias")

    def test_indicator_context_resets_at_top_level_title(self) -> None:
        self.assertNotIn("Indicador", self.builder.header_for("EXT09:00013"))

    def test_options(self) -> None:
        plain = ContextHeaderBuilder(UNITS, CATALOG, HeaderOptions(include_issuer=False, include_path=False))
        self.assertEqual(plain.header_for("EXT02:00100"),
                         "[EXT-RRA] Reglamento de Régimen Académico (RRA) · Art. 43. Prácticas preprofesionales")
        with self.assertRaises(ValueError):
            HeaderOptions.from_dict({"include_rank": True})

    def test_unknown_chunk_gets_document_only(self) -> None:
        self.assertEqual(self.builder.header_for("EXT02:99999"), "[EXT-RRA] Reglamento de Régimen Académico (RRA)")

    def test_structural_path(self) -> None:
        self.assertEqual(structural_path("TITULO XI DE LAS FALTAS › DISPOSICIONES GENERALES"),
                         "TITULO XI DE LAS FALTAS › DISPOSICIONES GENERALES")
        self.assertEqual(structural_path("Y en la Disposición transitoria Décima Octava. -"), "")


if __name__ == "__main__":
    unittest.main()
