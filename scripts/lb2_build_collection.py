"""LB-2: construye su colección Qdrant a partir de una especificación (``config/collections/istae_chunks_e5_v2.json``).

La especificación dice qué vectores y campos de texto lleva; ``rag_config.json`` dice dónde están los
fragmentos, el modelo y Qdrant en esta máquina. La colección de LB-1 se construye con ``lb1_index_*.py``.

    python .\\scripts\\lb2_build_collection.py --config .\\config\\rag_config.json --dry-run
    python .\\scripts\\lb2_build_collection.py --config .\\config\\rag_config.json

- ``--dry-run``: solo calcula los encabezados y escribe el manifiesto previo; no abre Qdrant ni carga el modelo.
- No sobrescribe una colección existente sin ``--recreate`` y nunca escribe en la colección origen.
- Qdrant local es de un solo proceso: no ejecutar con el servicio /retrieve ni con scripts de consulta abiertos.

Salidas en ``<outputs>/collections/``: ``<colección>.headers.jsonl`` (encabezado de cada fragmento) y
``<colección>.manifest.json`` (especificación, sha256 de las entradas, versiones y verificación).
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from ingestion.catalog import load_catalog_entries  # noqa: E402
from ingestion.indexing.builder import CollectionBuilder  # noqa: E402
from ingestion.indexing.headers import ContextHeaderBuilder  # noqa: E402
from ingestion.indexing.spec import load_spec  # noqa: E402
from ingestion.utils import read_jsonl, sha256_file, write_jsonl  # noqa: E402


def load_rag_config(path: Path) -> dict:
    """Rutas de ``rag_config.json`` (relativas a la raíz del repo si no son absolutas)."""
    cfg = json.loads(path.read_text(encoding="utf-8"))
    root = path.resolve().parent.parent
    for key in ("chunks_path", "model_local_path", "qdrant_path", "units_path", "catalog_path"):
        if cfg.get(key):
            p = Path(cfg[key])
            cfg[key] = p if p.is_absolute() else (root / p).resolve()
    outputs = cfg["chunks_path"].parent
    cfg.setdefault("units_path", outputs / "units.jsonl")
    cfg.setdefault("catalog_path", outputs.parent / "catalog" / "catalogo_normativo.json")
    return cfg


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "config" / "rag_config.json")
    parser.add_argument("--spec", type=Path, default=PROJECT_ROOT / "config" / "collections" / "istae_chunks_e5_v2.json",
                        help="Especificación de la colección (por defecto, la de LB-2).")
    parser.add_argument("--recreate", action="store_true", help="Borra y reconstruye la colección destino si existe.")
    parser.add_argument("--dry-run", action="store_true", help="Solo encabezados y manifiesto previo.")
    parser.add_argument("--batch-size", type=int, help="Fragmentos por lote (por defecto, batch_size de rag_config).")
    args = parser.parse_args(argv)

    cfg = load_rag_config(args.config.resolve())
    spec = load_spec(args.spec)
    out_dir = cfg["chunks_path"].parent / "collections"
    print(f"Especificación: {args.spec} (sha256 {spec.sha256()[:12]}) → colección {spec.collection_name}")

    chunks = read_jsonl(cfg["chunks_path"])
    units = read_jsonl(cfg["units_path"])
    catalog = load_catalog_entries(cfg["catalog_path"])
    inputs = {
        "chunks_path": str(cfg["chunks_path"]), "chunks_sha256": sha256_file(cfg["chunks_path"]),
        "units_path": str(cfg["units_path"]), "units_sha256": sha256_file(cfg["units_path"]),
        "catalog_path": str(cfg["catalog_path"]), "catalog_sha256": sha256_file(cfg["catalog_path"]),
        "model_name": cfg.get("model_name"), "model_local_path": str(cfg["model_local_path"]),
        "max_seq_length": cfg.get("max_seq_length", 512), "normalize_embeddings": cfg.get("normalize_embeddings", True),
    }
    print(f"Fragmentos: {len(chunks):,} · unidades: {len(units):,} · normas en el catálogo: {len(catalog)}")

    if spec.uses_header:
        header_builder = ContextHeaderBuilder(units, catalog, spec.header)
        rows = [{"chunk_id": c["chunk_id"], "unit_id": (header_builder.unit_for(c["chunk_id"]) or {}).get("unit_id"),
                 "header": header_builder.header_for(c["chunk_id"], c.get("document_id"))} for c in chunks]
        write_jsonl(out_dir / f"{spec.collection_name}.headers.jsonl", rows)
        print(f"Encabezados: {out_dir / (spec.collection_name + '.headers.jsonl')}")

    manifest = {"collection": spec.collection_name, "spec": spec.to_dict(), "spec_sha256": spec.sha256(),
                "inputs": inputs, "created_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "dry_run": args.dry_run}
    manifest_path = out_dir / f"{spec.collection_name}.manifest.json"
    if args.dry_run:
        out_dir.mkdir(parents=True, exist_ok=True)
        manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"Dry-run: manifiesto previo en {manifest_path}. No se abrió Qdrant.")
        return 0

    from qdrant_client import QdrantClient

    from ingestion.indexing.embedder import PassageEmbedder

    def embedder_factory():
        return PassageEmbedder(cfg["model_local_path"], max_seq_length=int(cfg.get("max_seq_length", 512)),
                               batch_size=int(args.batch_size or cfg.get("batch_size", 8)),
                               normalize=bool(cfg.get("normalize_embeddings", True)))

    client = QdrantClient(path=str(cfg["qdrant_path"]))
    try:
        builder = CollectionBuilder(client, spec, embedder_factory=embedder_factory,
                                    batch_size=int(args.batch_size or 32))
        report = builder.build(chunks, units, catalog, recreate=args.recreate,
                               source_metadata={"chunks_sha256": inputs["chunks_sha256"],
                                                "units_sha256": inputs["units_sha256"],
                                                "catalog_sha256": inputs["catalog_sha256"]})
    finally:
        client.close()
    manifest["report"] = asdict(report)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Manifiesto: {manifest_path} · {report.points:,} puntos en {report.seconds:.0f} s")
    return 0 if report.verification.get("passed") else 3


if __name__ == "__main__":
    raise SystemExit(main())
