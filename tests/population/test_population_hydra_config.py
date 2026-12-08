import ast
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest
import yaml

from smolpert.modelcore.v3_io import _save, _validate_checkpoint


ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = ROOT / "src" / "smolpert" / "configs"


def _load(relative):
    return yaml.safe_load((CONFIG_DIR / relative).read_text())


def test_v3_experiments_use_global_package_overrides_and_symmetric_route():
    for name in (
        "scflowmatchvae_v3_sciplex3_10umol_24h.yaml",
        "fast_test/fast_test_scflowmatchvae_v3.yaml",
        "predict_scflowmatchvae_v3.yaml",
    ):
        text = (CONFIG_DIR / "experiment" / name).read_text()
        config = yaml.safe_load(text)
        assert text.startswith("# @package _global_")
        assert any(
            isinstance(item, dict) and item.get("override /model") == "scflowmatchvae_v3"
            for item in config["defaults"]
        )
        assert any(
            isinstance(item, dict)
            and item.get("override /data") == "sciplex3_10umol_24h_hvg_population"
            for item in config["defaults"]
        )


def test_v3_training_config_preserves_deniss_authoritative_invariants():
    experiment = _load("experiment/scflowmatchvae_v3_sciplex3_10umol_24h.yaml")
    model = _load("model/scflowmatchvae_v3.yaml")

    assert experiment["v3"]["patience"] == 20
    assert experiment["v3"]["device"] == "cuda:0"
    assert _load("experiment/fast_test/fast_test_scflowmatchvae_v3.yaml")["v3"]["device"] == "cpu"
    assert experiment["trainer"]["precision"] == "32-true"
    assert experiment["trainer"]["gradient_clip_val"] == 10.0
    assert model["target_sum"] == 10000.0


def test_generic_configs_default_to_legacy_lightning_route():
    assert "route" not in _load("train.yaml")
    assert "route" not in _load("predict.yaml")


def test_generic_routes_dispatch_on_explicit_symmetric_selector_before_recovery():
    train_tree = ast.parse(
        (ROOT / "src/smolpert/modelcore/train.py").read_text()
    )
    predict_tree = ast.parse(
        (ROOT / "src/smolpert/modelcore/predict.py").read_text()
    )
    train = next(node for node in train_tree.body if isinstance(node, ast.FunctionDef) and node.name == "train")
    predict = next(node for node in predict_tree.body if isinstance(node, ast.FunctionDef) and node.name == "predict")

    train_route = next(node for node in train.body if isinstance(node, ast.If))
    predict_route = next(node for node in predict.body if isinstance(node, ast.If))
    assert "_target_" in ast.unparse(train_route.test)
    assert "_target_" in ast.unparse(predict_route.test)
    recovery_index = next(
        index
        for index, node in enumerate(predict.body)
        if "_load_checkpoint_configuration" in ast.unparse(node)
    )
    family_index = next(
        index
        for index, node in enumerate(predict.body)
        if "validate_legacy_checkpoint_path" in ast.unparse(node)
    )
    assert predict.body.index(predict_route) < family_index < recovery_index


def test_checkpoint_envelope_has_family_marker_and_rejects_lightning_family():
    base = {
        "format_version": "0.5.1",
        "checkpoint_family": "smolpert.population.v3",
        "specification": {"n_genes": 1, "drug_dim": 1, "n_covariates": 1, "config": {}},
        "state_dict": {},
        "data_contract": {
            "genes": [],
            "cell_types": [],
            "expression_scale": "log1p_selected_gene_counts_per_10000",
            "counts_layer": "counts",
            "drug_encoding": {},
            "control_policy": "train_reference_half_by_cell_type_and_batch",
            "control_set_size": 32,
            "seed": 42,
            "data_fingerprint": "fingerprint",
        },
        "stage": "autoencoder",
    }
    _validate_checkpoint(base)
    with pytest.raises(ValueError, match="Lightning checkpoint"):
        _validate_checkpoint({"pytorch-lightning_version": "2.5", "state_dict": {}})
    with pytest.raises(ValueError, match="checkpoint family"):
        _validate_checkpoint(dict(base, checkpoint_family="other"))


def test_legacy_prediction_preflights_checkpoint_family():
    source = (ROOT / "src/smolpert/modelcore/predict.py").read_text()

    assert "validate_legacy_checkpoint_path(cfg.ckpt_path" in source


def test_native_checkpoint_save_writes_family_marker(tmp_path, monkeypatch):
    saved = {}
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(save=lambda checkpoint, path: saved.update(checkpoint)))
    temporary = tmp_path / "model.tmp"
    temporary.touch()
    model = type("Model", (), {"specification": lambda self: {}, "state_dict": lambda self: {}})()
    data = type("Data", (), {"contract": {}, "split_hash": "hash", "embedding_cache": {}})()

    _save(tmp_path / "model.pt", model, data, {}, "autoencoder", 1.0, 0)

    assert saved["checkpoint_family"] == "smolpert.population.v3"


def test_legacy_train_preflights_consumed_checkpoint_before_setup():
    source = (ROOT / "src/smolpert/modelcore/train.py").read_text()
    tree = ast.parse(source)
    train = next(
        node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "train"
    )
    preflight = next(
        node
        for node in train.body
        if "validate_legacy_checkpoint_path" in ast.unparse(node)
    )
    setup_index = next(
        index
        for index, node in enumerate(train.body)
        if "hydra.utils.instantiate" in ast.unparse(node)
    )

    condition = ast.unparse(preflight.test)
    assert "cfg.get('train')" in condition
    assert "cfg.get('test')" in condition
    assert "validation_response_evaluation" in condition
    assert train.body.index(preflight) < setup_index


def test_v3_train_lifecycle_supports_train_test_test_only_and_noop():
    source = (ROOT / "src/smolpert/modelcore/models/scflowmatchvaeV3.py").read_text()

    assert 'if bool(cfg.get("train", False)) and cfg.get("ckpt_path")' in source
    assert 'if cfg.get("train", False):' in source
    assert 'if cfg.get("test", False):' in source
    assert 'flow_checkpoint = str(cfg.get("ckpt_path"))' in source
    assert 'if not cfg.get("train", False) and not cfg.get("test", False)' in source


def test_v3_hydra_adapter_source_preserves_two_stage_selection_and_fixed_validation():
    source = (ROOT / "src/smolpert/modelcore/models/scflowmatchvaeV3.py").read_text()

    assert 'for stage in ("autoencoder", "flow")' in source
    assert "load_state_dict" in source
    assert "freeze_autoencoder" in source
    assert "EarlyStopping" in source
    assert "cfg.v3.patience" in source
    assert "patience=int(patience)" in source
    assert "reset_validation_rng" in source
    data_source = (ROOT / "src/smolpert/data/modules.py").read_text()
    assert "np.random.default_rng(self.seed + 1)" in data_source
    assert "self._validation_rng" in data_source
    assert "def _loader(self, split):" in data_source
    assert "best_model_epoch" not in source
    assert "torch.cuda.is_available" not in source
    assert "int(cfg.seed or 42)" not in source
    assert "import argparse" not in source
    assert "split_path" in source
    assert "perturbation_smiles_from_metadata" in (ROOT / "src/smolpert/data/datasets/scflowmatchvaeV3_data.py").read_text()
    assert "obs['split']" not in source
