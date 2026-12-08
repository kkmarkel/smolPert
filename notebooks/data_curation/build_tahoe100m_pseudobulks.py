#!/usr/bin/env python3
"""Build Tahoe-100M pseudobulks without modifying Tahoe source files.

The input directory may contain a mixture of ``.h5ad`` and whole-file
``.h5ad.gz`` files.  Compressed inputs are expanded one at a time into a
temporary directory on a *different filesystem* and are removed immediately
after that plate has been processed.
"""

from __future__ import annotations

import argparse
import ast
import gzip
import json
import os
import re
import shutil
import sys
import tempfile
import unicodedata
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Iterator

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse


PLATES = tuple(range(1, 15))
REQUIRED_OBS = {
    "plate", "sample", "cell_name", "cell_line", "drug", "drugname_drugconc", "pass_filter"
}
GROUP_COLUMNS = ("batch", "sample", "cell_name", "perturbation", "dose", "dose_unit")


def _norm(value: object) -> str:
    return unicodedata.normalize("NFKC", str(value)).strip().casefold()


def locate_plate_files(source_dir: Path) -> list[tuple[int, Path]]:
    """Return exactly one source file for every expected plate."""
    found: list[tuple[int, Path]] = []
    for plate in PLATES:
        matches = sorted(source_dir.glob(f"plate{plate}_*.h5ad"))
        matches += sorted(source_dir.glob(f"plate{plate}_*.h5ad.gz"))
        if len(matches) != 1:
            raise RuntimeError(
                f"Expected exactly one file for plate{plate} in {source_dir}; found: {matches}"
            )
        found.append((plate, matches[0]))
    return found


def choose_work_dir(source_dir: Path, requested: Path | None, required_bytes: int) -> Path:
    """Choose a writable temporary filesystem that is not the source filesystem."""
    candidates = [requested] if requested else [Path(tempfile.gettempdir()) / "tahoe100m_work"]
    source_device = source_dir.stat().st_dev
    reasons = []
    for candidate in candidates:
        if candidate is None:
            continue
        try:
            candidate.mkdir(parents=True, exist_ok=True)
            free = shutil.disk_usage(candidate).free
            if candidate.stat().st_dev == source_device:
                reasons.append(f"{candidate}: same filesystem as source")
            elif free < required_bytes:
                reasons.append(f"{candidate}: only {free / 2**30:.1f} GiB free")
            else:
                return candidate
        except OSError as exc:
            reasons.append(f"{candidate}: {exc}")
    raise RuntimeError(
        "No safe work directory found. Need a different filesystem with at least "
        f"{required_bytes / 2**30:.1f} GiB free. " + "; ".join(reasons)
    )


@contextmanager
def materialized_h5ad(source: Path, work_dir: Path) -> Iterator[Path]:
    """Yield an H5AD path; never unpack a gzip archive next to its source."""
    if source.suffix != ".gz":
        yield source
        return
    target = work_dir / f"{source.stem}.{os.getpid()}.h5ad"
    if target.exists():
        raise FileExistsError(f"Refusing to overwrite temporary file {target}")
    try:
        with gzip.open(source, "rb") as reader, target.open("xb") as writer:
            shutil.copyfileobj(reader, writer, length=16 * 1024 * 1024)
        yield target
    finally:
        target.unlink(missing_ok=True)


def parse_drug_dose(value: object) -> tuple[str, float, str]:
    """Parse e.g. ``[('Infigratinib', 0.05, 'uM')]`` without executing input."""
    try:
        parsed = ast.literal_eval(str(value))
    except (SyntaxError, ValueError) as exc:
        raise ValueError(f"Invalid drugname_drugconc: {value!r}") from exc
    if not isinstance(parsed, (list, tuple)) or len(parsed) != 1:
        raise ValueError(f"Expected one drug/dose tuple, got {value!r}")
    item = parsed[0]
    if not isinstance(item, (list, tuple)) or len(item) != 3:
        raise ValueError(f"Expected (drug, dose, unit), got {value!r}")
    drug, dose, unit = item
    return str(drug).strip(), float(dose), str(unit).strip()


def build_drug_map(raw_drugs: set[str], metadata_path: Path) -> tuple[dict[str, str], pd.DataFrame]:
    """Resolve exact/case-insensitive names and semicolon-delimited aliases."""
    metadata = pd.read_csv(metadata_path, sep="\t")
    if not {"name", "aliases"} <= set(metadata.columns):
        raise ValueError(f"{metadata_path} must contain name and aliases columns")
    candidates: dict[str, set[str]] = {}
    for name, aliases in metadata[["name", "aliases"]].itertuples(index=False, name=None):
        canonical = str(name).strip()
        labels = [canonical]
        if pd.notna(aliases):
            labels.extend(a.strip() for a in str(aliases).split(";") if a.strip())
        for label in labels:
            candidates.setdefault(_norm(label), set()).add(canonical)

    # DMSO_TF is intentionally handled only after the exact control predicate.
    if "DMSO" not in set(metadata["name"].astype(str)):
        raise ValueError("The common drug metadata has no canonical DMSO record")
    mapping: dict[str, str] = {}
    report_rows = []
    for raw in sorted(raw_drugs):
        control = raw == "DMSO_TF"
        hits = {"DMSO"} if control else candidates.get(_norm(raw), set())
        # Tahoe occasionally contains a valid source drug name that has not yet
        # been indexed in the shared metadata. Keep that exact source name rather
        # than editing project metadata as part of a data-preparation run.
        status = "control_exact" if control else (
            "matched" if len(hits) == 1 else "source_name_fallback" if not hits else "ambiguous"
        )
        canonical = next(iter(hits)) if len(hits) == 1 else raw if not hits else pd.NA
        report_rows.append({
            "raw_drug": raw, "perturbation": canonical, "status": status,
            "candidate_names": "; ".join(sorted(hits)), "is_control": control,
        })
        if len(hits) <= 1:
            mapping[raw] = str(canonical)
    report = pd.DataFrame(report_rows)
    return mapping, report


def read_plate_obs(source: Path, work_dir: Path) -> tuple[pd.DataFrame, pd.Index]:
    with materialized_h5ad(source, work_dir) as local_path:
        backed = ad.read_h5ad(local_path, backed="r")
        try:
            missing = REQUIRED_OBS - set(backed.obs.columns)
            if missing:
                raise ValueError(f"{source.name} is missing obs columns: {sorted(missing)}")
            return backed.obs.copy(), backed.var_names.copy()
        finally:
            backed.file.close()


def make_group_obs(obs: pd.DataFrame, drug_map: dict[str, str]) -> pd.DataFrame:
    # Tahoe stores this field as pandas Categorical. Mapping a function that
    # returns tuples directly on a Categorical triggers a pandas MultiIndex
    # conversion path, so materialize ordinary Python objects first.
    parsed = obs["drugname_drugconc"].astype(object).map(parse_drug_dose)
    values = pd.DataFrame(parsed.tolist(), index=obs.index, columns=["dose_drug", "dose", "dose_unit"])
    out = pd.DataFrame(index=obs.index)
    out["batch"] = obs["plate"].astype(str)
    out["sample"] = obs["sample"].astype(str)
    out["cell_name"] = obs["cell_name"].astype(str)
    out["cell_line"] = obs["cell_line"].astype(str)
    # Match the normalized source labels used when the project-wide mapping was
    # built; some Tahoe categorical labels carry trailing whitespace.
    out["raw_drug"] = obs["drug"].astype(str).str.strip()
    out["perturbation"] = out["raw_drug"].map(drug_map)
    out["control"] = out["raw_drug"].eq("DMSO_TF")  # exact predicate by design
    out["dose"] = values["dose"].astype(float)
    out["dose_unit"] = values["dose_unit"].astype(str)
    out["pass_filter"] = obs["pass_filter"].astype(str)
    if out["perturbation"].isna().any():
        raise ValueError("Encountered a drug that was not resolved before aggregation")
    return out


def aggregate_plate(source: Path, work_dir: Path, drug_map: dict[str, str], expected_var_names: pd.Index) -> ad.AnnData:
    """Sum ``.X`` within plate × sample × cell_name × perturbation × dose × unit."""
    obs, var_names = read_plate_obs(source, work_dir)
    if not var_names.equals(expected_var_names):
        raise ValueError(f"Gene order differs in {source.name}; cannot safely concatenate plates")
    group_obs = make_group_obs(obs, drug_map)
    group_index = pd.MultiIndex.from_frame(group_obs.loc[:, GROUP_COLUMNS])
    codes, unique_groups = pd.factorize(group_index, sort=True)
    n_groups = len(unique_groups)
    sums: sparse.csr_matrix | None = None
    counts = np.bincount(codes, minlength=n_groups).astype(np.int64)

    with materialized_h5ad(source, work_dir) as local_path:
        backed = ad.read_h5ad(local_path, backed="r")
        try:
            for block, start, stop in backed.chunked_X(50_000):
                block = sparse.csr_matrix(block, dtype=np.float64)
                local_codes = codes[start:stop]
                selector = sparse.csr_matrix(
                    (np.ones(stop - start), (local_codes, np.arange(stop - start))),
                    shape=(n_groups, stop - start),
                )
                partial = (selector @ block).tocsr()
                sums = partial if sums is None else sums + partial
        finally:
            backed.file.close()
    assert sums is not None
    # pandas.factorize(MultiIndex) may return an Index of tuples instead of a
    # MultiIndex (depending on pandas version). Build named columns explicitly.
    group_frame = pd.DataFrame(unique_groups.tolist(), columns=GROUP_COLUMNS)
    group_frame["psbulk_n_cells"] = counts
    group_frame["aggregation"] = "sum_of_source_X"
    # Cell-level fields must be constant inside a requested stratum before being
    # retained for traceability.  A changed Cellosaurus ID is a source-data error,
    # not something to silently collapse with ``first()``.
    check = group_obs.groupby(list(GROUP_COLUMNS), observed=True)[["cell_line", "control"]].nunique()
    if (check > 1).any().any():
        raise ValueError(f"Non-constant cell_line or control flag within a pseudobulk stratum in {source.name}")
    extra = group_obs.groupby(list(GROUP_COLUMNS), observed=True)[["cell_line", "control"]].first().reset_index()
    group_frame = group_frame.merge(extra, on=list(GROUP_COLUMNS), how="left", validate="one_to_one")
    qc_counts = (
        group_obs.groupby([*GROUP_COLUMNS, "pass_filter"], observed=True)
        .size().unstack("pass_filter", fill_value=0).reset_index()
        .rename(columns=lambda value: f"psbulk_n_cells_{value}" if value in {"full", "minimal"} else value)
    )
    group_frame = group_frame.merge(qc_counts, on=list(GROUP_COLUMNS), how="left", validate="one_to_one")
    return ad.AnnData(X=sums, obs=group_frame, var=pd.DataFrame(index=expected_var_names))


def main(args: argparse.Namespace) -> Path:
    source_dir = args.source_dir.resolve()
    if not source_dir.is_dir():
        raise FileNotFoundError(f"Tahoe source directory is unavailable: {source_dir}")
    sources = locate_plate_files(source_dir)
    largest_source = max(path.stat().st_size for _, path in sources)
    # A gzip-compressed H5AD can expand substantially. This conservative threshold is
    # checked before any source is opened, while only one plate is materialized at once.
    required_work_bytes = max(128 * 2**30, 3 * largest_source)
    work_dir = choose_work_dir(source_dir, args.work_dir, required_work_bytes)

    run_id = args.run_id or datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    output_dir = args.output_root.resolve() / f"tahoe100m_pseudobulk_{run_id}"
    if output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite existing result directory: {output_dir}")
    output_dir.mkdir(parents=True)

    manifest = pd.DataFrame([
        {"plate_file_number": plate, "source_path": str(path), "source_filename": path.name,
         "source_size_bytes": path.stat().st_size, "source_format": "h5ad.gz" if path.suffix == ".gz" else "h5ad"}
        for plate, path in sources
    ])
    manifest.to_csv(output_dir / "source_manifest.tsv", sep="\t", index=False)

    all_raw_drugs: set[str] = set()
    var_names: pd.Index | None = None
    total_cells = 0
    for plate, source in sources:
        obs, plate_var_names = read_plate_obs(source, work_dir)
        total_cells += len(obs)
        all_raw_drugs.update(obs["drug"].dropna().astype(str).str.strip())
        if var_names is None:
            var_names = plate_var_names
        elif not var_names.equals(plate_var_names):
            raise ValueError(f"Gene order differs in {source.name}")
        print(f"validated metadata: plate{plate} ({len(obs):,} cells)")
    assert var_names is not None

    drug_map, mapping_report = build_drug_map(all_raw_drugs, args.drug_metadata.resolve())
    mapping_report.to_csv(output_dir / "drug_mapping_report.tsv", sep="\t", index=False)
    bad = mapping_report[~mapping_report["status"].isin(["matched", "control_exact", "source_name_fallback"])]
    if not bad.empty:
        raise RuntimeError(
            "Drug mapping is incomplete or ambiguous; report was written to "
            f"{output_dir / 'drug_mapping_report.tsv'}\n{bad.to_string(index=False)}"
        )

    plate_outputs = []
    for plate, source in sources:
        print(f"aggregating plate{plate}: {source.name}")
        pseudobulk = aggregate_plate(source, work_dir, drug_map, var_names)
        plate_path = output_dir / f"plate{plate}_pseudobulk.h5ad"
        pseudobulk.write_h5ad(plate_path, compression="gzip")
        plate_outputs.append(pseudobulk)
        print(f"  wrote {plate_path.name}: {pseudobulk.n_obs:,} pseudobulks")

    # Gene identity and order were checked above for every source plate; use
    # ``inner`` for compatibility with anndata versions that do not implement
    # an ``exact`` join mode.
    combined = ad.concat(plate_outputs, axis=0, join="inner", merge="same", index_unique=None)
    combined.obs_names = [f"tahoe_pb_{i:08d}" for i in range(combined.n_obs)]
    combined.uns["provenance"] = {
        "source_directory": str(source_dir), "work_directory": str(work_dir),
        "drug_metadata": str(args.drug_metadata.resolve()), "groupby": list(GROUP_COLUMNS),
        "control_rule": 'drug == "DMSO_TF"', "matrix_aggregation": "sum_of_source_X",
        "run_id": run_id,
    }
    final_path = output_dir / "tahoe100m_pseudobulk.h5ad"
    combined.write_h5ad(final_path, compression="gzip")
    summary = {
        "run_id": run_id, "work_dir": str(work_dir), "n_source_files": len(sources),
        "n_cells": total_cells,
        "n_pseudobulks": int(combined.n_obs), "n_genes": int(combined.n_vars),
        "final_h5ad": str(final_path),
    }
    (output_dir / "run_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"Done: {final_path}")
    return output_dir


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, default=Path(os.environ.get("SMOLPERT_TAHOE_SOURCE_DIR", "smolpert_data/raw/tahoe")))
    parser.add_argument("--work-dir", type=Path, default=None, help="Must be on a different filesystem from source")
    parser.add_argument("--output-root", type=Path, default=Path("smolpert_data"))
    parser.add_argument("--drug-metadata", type=Path, default=Path("src/smolpert/data/drug_metadata_2.0.tsv"))
    parser.add_argument("--run-id", default=None, help="UTC label; defaults to current timestamp and never overwrites")
    return parser.parse_args()


if __name__ == "__main__":
    try:
        main(parse_args())
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise
