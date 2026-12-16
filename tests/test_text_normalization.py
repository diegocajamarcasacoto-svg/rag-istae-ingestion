"""Normalización léxica compartida con rag-istae-query (mismos NORMALIZATION_CASES).

    python -m unittest tests.test_text_normalization -v
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ingestion.text_normalization import NORMALIZATION_CASES, fold, normalize  # noqa: E402


class NormalizationTests(unittest.TestCase):
    def test_shared_cases(self) -> None:
        for mode, text, expected in NORMALIZATION_CASES:
            with self.subTest(mode=mode, text=text):
                self.assertEqual(normalize(text, mode), expected)

    def test_fold_keeps_enye_and_drops_other_marks(self) -> None:
        self.assertEqual(fold("Ñandú PINGÜINO Acción"), "ñandu pinguino accion")

    def test_unknown_mode(self) -> None:
        with self.assertRaises(ValueError):
            normalize("texto", "lematizar")


if __name__ == "__main__":
    unittest.main()
