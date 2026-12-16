"""Vectores E5 de pasajes (``passage:``), con el modelo local de ``storage/models``. Nunca descarga pesos."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

PASSAGE_PREFIX = "passage: "


class PassageEmbedder:
    """Envuelve SentenceTransformer con los mismos ajustes que ``scripts/lb1_index_vectors.py`` (LB-1)."""

    def __init__(self, model_path: Path, *, max_seq_length: int = 512, batch_size: int = 8,
                 normalize: bool = True) -> None:
        model_path = Path(model_path)
        if not model_path.is_dir() or not any(model_path.iterdir()):
            raise FileNotFoundError(f"No existe el modelo E5 local: {model_path}")
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(str(model_path), device="cpu")
        self.model.max_seq_length = max_seq_length
        self.batch_size = batch_size
        self.normalize = normalize
        self.model_path = model_path

    @property
    def dimension(self) -> int:
        return int(self.model.get_sentence_embedding_dimension())

    def encode(self, passages: Sequence[str]) -> list[list[float]]:
        vectors = self.model.encode(
            [PASSAGE_PREFIX + p.strip() for p in passages], batch_size=self.batch_size,
            show_progress_bar=False, convert_to_numpy=True, normalize_embeddings=self.normalize,
        )
        return vectors.tolist()
