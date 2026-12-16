"""Construcción reproducible de colecciones Qdrant a partir de una especificación JSON.

- ``spec``: qué vectores y campos de texto tiene una colección (``config/collections/*.json``).
- ``headers``: encabezado de contexto de cada fragmento (norma, ubicación, artículo o indicador).
- ``embedder``: vectores E5 de pasajes.
- ``builder``: arma la colección, sus índices de texto y un manifiesto de trazabilidad.

El punto de entrada es ``scripts/lb2_build_collection.py``.
"""
