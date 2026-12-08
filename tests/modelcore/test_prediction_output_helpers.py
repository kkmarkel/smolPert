from __future__ import annotations

import json
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import pytest

from smolpert.modelcore.prediction_output import build_prediction_adata, PredictionOutputWriter


def test_prediction_adata_is_float32_with_expected_var_names() -> None:
    obs = pd.DataFrame({"perturbation": ["drug-a"], "cell_type": ["A549"]}, index=["cell|drug-a|cell_type=A549"])

    adata = build_prediction_adata(
        np.array([[1.0, 2.0]], dtype=np.float64),
        obs,
        gene_names=["g1", "g2"],
        expected_var_names=["g1", "g2"],
    )

    assert adata.X.dtype == np.float32
    assert adata.var_names.tolist() == ["g1", "g2"]
    assert adata.obs.index.tolist() == ["cell|drug-a|cell_type=A549"]


def test_prediction_adata_rejects_var_name_mismatch() -> None:
    with pytest.raises(ValueError, match="var_names"):
        build_prediction_adata(
            np.ones((1, 2)),
            pd.DataFrame(index=["cell"]),
            gene_names=["g2", "g1"],
            expected_var_names=["g1", "g2"],
        )


def test_prediction_adata_rejects_width_mismatch() -> None:
    with pytest.raises(ValueError, match="width"):
        build_prediction_adata(
            np.ones((1, 2)),
            pd.DataFrame(index=["cell"]),
            gene_names=["g1"],
            expected_var_names=None,
        )


@pytest.mark.parametrize(
    ("output_format", "reader"),
    [("zarr", ad.read_zarr), ("h5ad", ad.read_h5ad)],
)
def test_writer_writes_one_requested_format_and_removes_temporary_chunks(
    tmp_path, output_format, reader
) -> None:
    writer = PredictionOutputWriter(
        tmp_path,
        chunked_output=False,
        output_format=output_format,
        combined_filename="predictions",
        config_flags={"use_all_cells": False},
    )
    writer.write_chunk(
        ad.AnnData(X=np.ones((2, 2), dtype=np.float32), obs=pd.DataFrame(index=["a", "b"])),
        3,
    )
    writer.write_chunk(
        ad.AnnData(X=np.full((1, 2), 2, dtype=np.float32), obs=pd.DataFrame(index=["c"])),
        4,
    )

    manifest_path = writer.finalize()

    assert not (tmp_path / ".prediction-chunks").exists()
    result = reader(tmp_path / f"predictions.{output_format}")
    assert result.shape == (3, 2)
    assert result.X.tolist() == [[1.0, 1.0], [1.0, 1.0], [2.0, 2.0]]
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["chunk_count"] == 2
    assert manifest["row_count"] == 3
    assert manifest["combined_output"] == {"status": "written", "path": str(tmp_path / f"predictions.{output_format}")}
    assert manifest["config_flags"] == {"use_all_cells": False}


def test_writer_writes_chunks_only_when_requested(tmp_path) -> None:
    writer = PredictionOutputWriter(
        tmp_path,
        chunked_output=True,
        output_format="h5ad",
        combined_filename="predictions",
        config_flags={},
    )
    adata = ad.AnnData(X=np.ones((2, 2), dtype=np.float32), obs=pd.DataFrame(index=["a", "b"]))

    chunk = writer.write_chunk(adata, 0)
    manifest_path = writer.finalize()

    assert chunk == tmp_path / ".prediction-chunks" / "prediction_chunk_0.h5ad"
    assert chunk.exists()
    assert not (tmp_path / "predictions.h5ad").exists()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["combined_output"]["status"] == "not_requested"


def test_writer_rejects_existing_targets(tmp_path) -> None:
    (tmp_path / "predictions.h5ad").write_text("exists", encoding="utf-8")

    with pytest.raises(ValueError, match="already exists"):
        PredictionOutputWriter(
            tmp_path,
            chunked_output=True,
            output_format="h5ad",
            combined_filename="predictions",
            config_flags={},
        )


@pytest.mark.parametrize("name", ["", "predictions.", "../predictions", "/predictions"])
def test_writer_rejects_unsafe_combined_filenames(tmp_path, name) -> None:
    with pytest.raises(ValueError, match="basename"):
        PredictionOutputWriter(
            tmp_path,
            chunked_output=False,
            output_format="h5ad",
            combined_filename=name,
            config_flags={},
        )


def test_writer_reuses_empty_staging_directory(tmp_path) -> None:
    (tmp_path / ".prediction-chunks").mkdir()

    writer = PredictionOutputWriter(
        tmp_path,
        chunked_output=False,
        output_format="h5ad",
        combined_filename="predictions",
        config_flags={},
    )

    assert writer.chunks_dir.exists()


def test_empty_writer_writes_manifest(tmp_path) -> None:
    writer = PredictionOutputWriter(
        tmp_path,
        chunked_output=False,
        output_format="zarr",
        combined_filename="predictions",
        config_flags={},
    )

    manifest = json.loads(writer.finalize().read_text(encoding="utf-8"))

    assert manifest["chunk_count"] == 0
    assert manifest["combined_output"] == {"status": "empty", "path": None}
    assert not writer.chunks_dir.exists()


def test_failed_merge_retains_chunks_and_does_not_publish_partial_output(tmp_path, monkeypatch) -> None:
    writer = PredictionOutputWriter(
        tmp_path,
        chunked_output=False,
        output_format="h5ad",
        combined_filename="predictions",
        config_flags={},
    )
    writer.write_chunk(ad.AnnData(X=np.ones((1, 1), dtype=np.float32)), 0)

    def fail_merge(*args, **kwargs):
        writer.temporary_combined_path.write_text("partial", encoding="utf-8")
        raise RuntimeError("merge failed")

    monkeypatch.setattr(ad.experimental, "concat_on_disk", fail_merge)

    with pytest.raises(RuntimeError, match="merge failed"):
        writer.finalize()

    assert writer.chunks_dir.exists()
    assert not writer.combined_path.exists()
    assert not writer.temporary_combined_path.exists()
    assert not writer.temporary_zarr_path.exists()
    assert not writer.manifest_path.exists()


def test_manifest_failure_removes_current_final_output_and_retains_chunks(tmp_path, monkeypatch) -> None:
    writer = PredictionOutputWriter(
        tmp_path,
        chunked_output=False,
        output_format="h5ad",
        combined_filename="predictions",
        config_flags={},
    )
    writer.write_chunk(ad.AnnData(X=np.ones((1, 1), dtype=np.float32)), 0)

    original_replace = Path.replace

    def fail_manifest_publish(path, target):
        if Path(target) == writer.manifest_path:
            raise OSError("manifest publish failed")
        return original_replace(path, target)

    monkeypatch.setattr(Path, "replace", fail_manifest_publish)

    with pytest.raises(OSError, match="manifest publish failed"):
        writer.finalize()

    assert writer.chunks_dir.exists()
    assert not writer.combined_path.exists()
    assert not writer.manifest_path.exists()
