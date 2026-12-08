from __future__ import annotations

from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
PREDICT_CONFIG = ROOT / "src/smolpert/configs/predict.yaml"
PREDICT_SOURCE = ROOT / "src/smolpert/modelcore/predict.py"


def _section_keys(path: Path, section: str) -> set[str]:
    """Return direct keys declared in one top-level YAML section.

    Parameters
    ----------
    path : pathlib.Path
        YAML file to inspect.
    section : str
        Name of the top-level section.

    Returns
    -------
    set[str]
        Direct, non-comment keys in ``section``.
    """
    keys: set[str] = set()
    in_section = False
    for line in path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if line == f"{section}:":
            in_section = True
            continue
        if in_section and not line[:1].isspace():
            break
        if in_section and line.startswith("  ") and not line.startswith("    "):
            keys.add(stripped.split(":", 1)[0])
    return keys


def test_predict_config_declares_phase3_metadata_and_output_knobs() -> None:
    """Assert that prediction config exposes the supported metadata and output controls."""
    text = PREDICT_CONFIG.read_text(encoding="utf-8")

    assert "predict_metadata:" in text
    assert "use_all_cells: false" in text
    assert "format: zarr" in text
    assert "combined_filename: predictions" in text
    assert "prediction_smiles_key" not in text
    assert "  - data: null" in text
    assert "  - model: null" in text


def test_predict_metadata_config_is_override_only() -> None:
    """Assert that prediction metadata contains only an explicit override."""
    assert _section_keys(PREDICT_CONFIG, "predict_metadata") == {"use_all_cells"}


def test_predict_source_uses_metadata_helpers_and_preserves_fallback() -> None:
    """Assert that prediction uses metadata helpers without hard-coded SciPlex3 values."""
    text = PREDICT_SOURCE.read_text(encoding="utf-8")

    assert "prepare_prediction_metadata(" in text
    assert "validate_prediction_smiles_map(" in text
    assert "cfg.predict_metadata.use_all_cells" in text
    assert "datamodule.test_dataset.reference_adata" in text
    assert "inference_adata.obs['perturbation'] = 'control'" not in text
    assert "inference_adata.obs['cell_type'] = 'MCF7'" not in text


def test_predict_source_preflights_outputs_and_uses_data_smiles_key() -> None:
    """Assert that prediction validates output targets and reads the data SMILES key."""
    text = PREDICT_SOURCE.read_text(encoding="utf-8")

    assert "cfg.output.format" in text
    assert "cfg.output.combined_filename" in text
    assert "cfg.data.get(\"smiles_key\")" in text or "cfg.data.smiles_key" in text
    assert "chunks" in text


def test_sciplex3_data_configs_use_alias_only_metadata_resolution() -> None:
    """SciPlex3 omits observation SMILES; aliases resolve through packaged metadata."""
    for name in (
        "sciplex3_10umol_24h.yaml",
        "sciplex3_10umol_24h_hvg.yaml",
        "sciplex3_10umol_24h_hvg_clean.yaml",
    ):
        text = (ROOT / "src/smolpert/configs/data" / name).read_text(encoding="utf-8")
        assert 'perturbation_combination_delimiter: "|"' in text
        assert "smiles_key: null" in text
        assert "metadata_dataset" not in text


def test_predict_uses_checkpoint_smiles_map_for_request_disambiguation() -> None:
    """Assert that request disambiguation uses the checkpoint transform SMILES map."""
    text = PREDICT_SOURCE.read_text(encoding="utf-8")

    assert 'trained_model.training_record["transform"]' in text
    assert "known_smiles_map=checkpoint_smiles_map" in text
