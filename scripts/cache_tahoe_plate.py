from __future__ import annotations

import argparse
import os
from pathlib import Path


DEFAULT_CACHE_ROOT = Path(os.environ.get("LAMIN_CACHE_DIR", "smolpert_data/cache/tahoe"))
DEFAULT_OUTPUT_DIR = Path("outputs/tahoe_cache")
TAHOE_DB = "laminlabs/arc-virtual-cell-atlas"
TAHOE_COLLECTION_KEY = "tahoe100"


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Cache a Tahoe-100M plate artifact into the local Lamin cache."
    )
    parser.add_argument(
        "--plate-number",
        type=int,
        default=1,
        help="Tahoe plate number to cache. Defaults to 1, which targets plate1.",
    )
    parser.add_argument(
        "--cache-root",
        type=Path,
        default=DEFAULT_CACHE_ROOT,
        help=f"Directory to use as LAMIN_CACHE_DIR. Defaults to {DEFAULT_CACHE_ROOT}.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"Directory for writing the cached path record. Defaults to {DEFAULT_OUTPUT_DIR}.",
    )
    parser.add_argument(
        "--skip-read-check",
        action="store_true",
        help="Skip opening the cached h5ad in backed mode after caching.",
    )
    return parser.parse_args()


def _select_plate_artifact(artifacts: list[object], plate_id: str) -> object:
    matches = []
    for artifact in artifacts:
        metadata = artifact.features.get_values()
        if metadata.get("plate") == plate_id:
            matches.append(artifact)

    if not matches:
        raise ValueError(f"Could not find Tahoe artifact for {plate_id}")
    if len(matches) > 1:
        raise ValueError(f"Found {len(matches)} Tahoe artifacts for {plate_id}; expected exactly one.")
    return matches[0]


def _verify_readable_h5ad(cached_path: Path) -> None:
    import scanpy

    adata = scanpy.read_h5ad(cached_path, backed="r")
    try:
        print(f"Backed AnnData shape: {adata.shape}")
        print(f"Observation columns: {list(adata.obs.columns[:10])}")
    finally:
        adata.file.close()


def main() -> None:
    args = _parse_args()
    if args.plate_number < 1:
        raise ValueError("--plate-number must be a positive integer")

    plate_id = f"plate{args.plate_number}"
    os.environ["LAMIN_CACHE_DIR"] = str(args.cache_root)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    path_record = args.output_dir / f"{plate_id}_cached_path.txt"

    print(f"LAMIN_CACHE_DIR={os.environ['LAMIN_CACHE_DIR']}")
    print(f"Target Tahoe plate: {plate_id}")

    import lamindb as ln

    db = ln.DB(TAHOE_DB)
    collection_tahoe = db.Collection.get(key=TAHOE_COLLECTION_KEY)
    artifacts = list(collection_tahoe.artifacts.all())
    print(f"Loaded {len(artifacts)} artifacts from Tahoe collection.")

    plate_artifact = _select_plate_artifact(artifacts, plate_id)
    plate_metadata = plate_artifact.features.get_values()
    print(f"Selected artifact UID: {plate_artifact.uid}")
    print(f"Selected artifact key: {plate_artifact.key}")
    print(f"Selected metadata plate: {plate_metadata.get('plate')}")
    print(f"Selected metadata organism: {plate_metadata.get('organism')}")

    cached_path = Path(plate_artifact.cache())
    if not cached_path.exists():
        raise FileNotFoundError(f"Lamin returned a missing cached path: {cached_path}")

    path_record.write_text(str(cached_path) + "\n", encoding="utf-8")
    print(f"Cached local path: {cached_path}")
    print(f"Recorded cached path in: {path_record}")

    if args.skip_read_check:
        print("Skipped backed h5ad read check.")
    else:
        _verify_readable_h5ad(cached_path)


if __name__ == "__main__":
    main()
