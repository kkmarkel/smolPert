import ast
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
import tomllib

import pytest
import yaml


ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "src" / "smolpert"


def test_population_v3_entrypoint_config_and_existing_scripts_are_isolated():
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())
    scripts = project["project"]["scripts"]
    assert scripts == {
        "smolpert": "smolpert.cli:main",
        "train": "smolpert.modelcore.train:main",
        "predict": "smolpert.modelcore.predict:main",
        "smolpert-population-v3": "smolpert.modelcore.v3_io:main",
    }
    assert project["project"]["optional-dependencies"]["clamp"] == [
        "clamp @ git+https://github.com/ml-jku/clamp.git@61575cb76f4079ccdee13ac8513906af23baf047"
    ]
    assert "configs/**/*.yaml" in project["tool"]["setuptools"]["package-data"]["smolpert"]

    config = yaml.safe_load(
        (SOURCE / "configs" / "hpo" / "scflowmatchvae_v3_flow_val_loss_optuna.yaml").read_text()
    )
    assert config["defaults"][0]["override /model"] == "scflowmatchvae_v3"
    assert config["v3"]["stages"]["flow"]["max_epochs"] == 60
    assert config["hydra"]["sweeper"]["n_trials"] == 24


def _isolated_cli():
    path = SOURCE / "modelcore" / "v3_io.py"
    spec = importlib.util.spec_from_file_location("population_cli_isolated", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_population_package_import_does_not_import_optional_runtime_dependencies():
    script = """
import sys
import smolpert.modelcore.v3_io
for name in ('torch', 'anndata', 'scanpy', 'clamp'):
    assert name not in sys.modules, name
"""
    subprocess.run(
        [sys.executable, "-c", script],
        check=True,
        cwd=ROOT,
        env={"PYTHONPATH": str(ROOT / "src")},
    )


def test_v3_core_import_does_not_import_legacy_models():
    script = """
import sys
from smolpert.modelcore.models.scflowmatchvaeV3_core import FlowConfig
assert FlowConfig
for name in ('latent_additive', 'scdiffvaeV1', 'scdiffvaeV2', 'scflowmatchvae'):
    assert f'smolpert.modelcore.models.{name}' not in sys.modules, name
"""
    subprocess.run(
        [sys.executable, "-c", script],
        check=True,
        cwd=ROOT,
        env={"PYTHONPATH": str(ROOT / "src")},
    )


def test_cli_help_runs_without_torch_or_anndata():
    script = """
+import builtins
+blocked = {'torch', 'anndata'}
+original = builtins.__import__
+def guarded(name, *args, **kwargs):
+    if name.split('.')[0] in blocked:
+        raise AssertionError(f'unexpected import: {name}')
+    return original(name, *args, **kwargs)
+builtins.__import__ = guarded
+from smolpert.modelcore.v3_io import main
+main()
+""".replace("\n+", "\n")
    result = subprocess.run(
        [sys.executable, "-c", script, "--help"],
        cwd=ROOT,
        env={**os.environ, "PYTHONPATH": str(ROOT / "src")},
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    assert "{train,evaluate,predict}" in result.stdout


def test_cli_source_defers_anndata_and_population_runtime_imports():
    tree = ast.parse((SOURCE / "modelcore" / "v3_io.py").read_text())
    imports = [node for node in tree.body if isinstance(node, (ast.Import, ast.ImportFrom))]
    names = {
        alias.name.split(".")[0]
        for node in imports
        for alias in node.names
    }
    assert not {"anndata", "torch"} & names
    assert not any(
        isinstance(node, ast.ImportFrom) and node.module in {"data", "chemistry", "model"}
        for node in imports
    )


@pytest.mark.parametrize("command", ["train", "evaluate"])
def test_cli_requires_and_passes_split_path(command, monkeypatch, tmp_path):
    module = _isolated_cli()
    captured = []
    monkeypatch.setattr(module, command, captured.append)
    arguments = [command, "--data", "data.h5ad", "--output", str(tmp_path), "--split-path", "split.npz"]
    if command == "evaluate":
        arguments.extend(["--checkpoint", "model.pt"])
    monkeypatch.setattr(sys, "argv", ["v3_io", *arguments])

    module.main()

    assert captured[0].split_path == "split.npz"


def test_v3_training_weight_decay_compatibility_aliases(monkeypatch, tmp_path):
    module = _isolated_cli()
    captured = []
    monkeypatch.setattr(module, "train", captured.append)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "v3_io",
            "train",
            "--data",
            "data.h5ad",
            "--split-path",
            "split.npz",
            "--output",
            str(tmp_path),
            "--weight-decay",
            "0.25",
        ],
    )

    module.main()

    assert captured[0].wd == pytest.approx(0.25)
    assert not hasattr(captured[0], "weight_decay")

    training = {"weight_decay": 0.5}
    module._normalize_training(training)
    assert training == {"wd": 0.5}


def test_native_train_forwards_split_path_to_population_data():
    tree = ast.parse((SOURCE / "modelcore" / "v3_io.py").read_text())
    train = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "train")
    call = next(
        node
        for node in ast.walk(train)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "PopulationData"
    )
    split_path = next(keyword.value for keyword in call.keywords if keyword.arg == "split_path")
    assert isinstance(split_path, ast.Attribute)
    assert isinstance(split_path.value, ast.Name) and split_path.value.id == "args"
    assert split_path.attr == "split_path"


def test_shipped_v3_training_experiments_supply_split_path():
    experiments = [
        SOURCE / "configs" / "experiment" / "scflowmatchvae_v3_sciplex3_10umol_24h.yaml",
        SOURCE / "configs" / "experiment" / "fast_test" / "fast_test_scflowmatchvae_v3.yaml",
    ]
    for path in experiments:
        assert yaml.safe_load(path.read_text())["data"]["split_path"].endswith(
            "sciplex3_10umol_24h_hvg_clean_sciplex3_holdout_perturbation_disjoint_42.npz"
        )
    assert "split_path" not in yaml.safe_load(
        (SOURCE / "configs" / "data" / "sciplex3_10umol_24h_hvg_population.yaml").read_text()
    )


def test_checkpoint_envelope_rejects_cross_family_and_missing_fields():
    module = _isolated_cli()
    for checkpoint in ({}, {"format_version": "legacy"}, {"format_version": "0.4.0"}):
        with pytest.raises(ValueError, match="v0.5 population checkpoint"):
            module._validate_checkpoint(checkpoint)

    base = {
        "format_version": "0.5.1",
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
    for field in ("specification", "state_dict", "data_contract", "stage"):
        malformed = dict(base)
        malformed.pop(field)
        with pytest.raises(ValueError, match=f"missing required fields: {field}"):
            module._validate_checkpoint(malformed)
    malformed_contract = dict(base, data_contract={})
    with pytest.raises(ValueError, match="data_contract missing required fields"):
        module._validate_checkpoint(malformed_contract)
    valid = dict(
        base,
        data_contract={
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
    )
    module._validate_checkpoint(valid)
    module._validate_checkpoint(dict(valid, format_version="0.5.0"))
    with pytest.raises(ValueError, match="flow checkpoint"):
        module._validate_checkpoint(valid, require_flow=True)

    flow = dict(valid, stage="flow")
    with pytest.raises(ValueError, match="missing required fields: split_hash"):
        module._validate_checkpoint(flow, require_flow=True, require_evaluation=True)
    flow["split_hash"] = "hash"
    module._validate_checkpoint(flow, require_flow=True, require_evaluation=True)


def test_v3_contract_comparison_ignores_only_legacy_split_path():
    tree = ast.parse((SOURCE / "data" / "datasets" / "scflowmatchvaeV3_data.py").read_text())
    function = next(
        node for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "_contracts_match"
    )
    module = ast.Module(body=[function], type_ignores=[])
    namespace = {}
    exec(compile(module, "_contracts_match", "exec"), namespace)
    contracts_match = namespace["_contracts_match"]
    current = {"genes": ["g1"], "seed": 42}
    legacy = current | {"split_path": "/old/location/split.npz"}

    assert contracts_match(current, legacy)
    assert not contracts_match(current, current | {"seed": 43})
    assert not contracts_match(current, current | {"data_path": "/data/file.h5ad"})


def test_v3_data_contract_excludes_split_path_but_keeps_split_hash():
    tree = ast.parse((SOURCE / "data" / "datasets" / "scflowmatchvaeV3_data.py").read_text())
    assignment = next(
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Assign)
        and any(
            isinstance(target, ast.Attribute) and target.attr == "contract"
            for target in node.targets
        )
    )
    keys = {
        key.value
        for key in assignment.value.keys
        if isinstance(key, ast.Constant)
    }
    assert "split_path" not in keys
    assert any(
        isinstance(node, ast.Assign)
        and any(isinstance(target, ast.Attribute) and target.attr == "split_hash" for target in node.targets)
        for node in ast.walk(tree)
    )


def test_population_data_uses_counts_layer_reader():
    tree = ast.parse((SOURCE / "data" / "datasets" / "scflowmatchvaeV3_data.py").read_text())
    calls = [node for node in ast.walk(tree) if isinstance(node, ast.Call)]
    store_calls = [
        node
        for node in calls
        if isinstance(node.func, ast.Name) and node.func.id == "H5adMatrixStore"
    ]
    assert len(store_calls) == 1
    assert len(store_calls[0].args) == 1 and not store_calls[0].keywords
    assert any(
        isinstance(node.func, ast.Attribute)
        and node.func.attr == "fetch_layer_rows"
        and node.args
        and isinstance(node.args[0], ast.Constant)
        and node.args[0].value == "counts"
        for node in calls
    )
    assert any(
        isinstance(node.func, ast.Attribute)
        and node.func.attr == "matrix_shape"
        and node.args
        and isinstance(node.args[0], ast.Constant)
        and node.args[0].value == "layers/counts"
        for node in calls
    )


def test_v3_split_loader_and_curation_save_counts(tmp_path):
    np = pytest.importorskip("numpy")
    pytest.importorskip("h5py")
    from smolpert.data.datasets.scflowmatchvaeV3_data import _load_split_indices

    path = tmp_path / "split.npz"
    np.savez(path, train=np.array([0, 1]), val=np.array([2]), test=np.array([3]))
    splits = _load_split_indices(path, 4)
    assert {name: values.tolist() for name, values in splits.items()} == {
        "train": [0, 1], "val": [2], "test": [3]
    }
    notebook = json.loads((ROOT / "notebooks/data_curation/curate_sciplex3.ipynb").read_text())
    source = "\\n".join("".join(cell.get("source", [])) for cell in notebook["cells"])
    assert 'adata.layers["counts"] = adata.X.copy()' in source


def test_population_data_closes_store_on_late_initialization_failure():
    source = (SOURCE / "data" / "datasets" / "scflowmatchvaeV3_data.py").read_text()
    tree = ast.parse(source)
    init = next(
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef) and node.name == "__init__"
    )
    store_assignment = next(
        node
        for node in init.body
        if isinstance(node, ast.Assign)
        and any(isinstance(target, ast.Attribute) and target.attr == "store" for target in node.targets)
    )
    following = init.body[init.body.index(store_assignment) + 1]
    assert isinstance(following, ast.Try)
    assert any(
        handler.type is None
        or isinstance(handler.type, ast.Name) and handler.type.id == "BaseException"
        for handler in following.handlers
    )
    assert any(
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "close"
        for handler in following.handlers
        for node in ast.walk(handler)
    )
    assert any(
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "molecular_features"
        for node in ast.walk(following)
    )


def test_load_checkpoint_closes_data_when_model_restore_fails():
    tree = ast.parse((SOURCE / "modelcore" / "v3_io.py").read_text())
    load = next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "load_checkpoint"
    )
    population_assignment = next(
        node
        for node in load.body
        if isinstance(node, ast.Assign)
        and any(isinstance(target, ast.Name) and target.id == "data" for target in node.targets)
    )
    following = load.body[load.body.index(population_assignment) + 1]
    assert isinstance(following, ast.Try)
    assert any(
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "load_state_dict"
        and any(keyword.arg == "strict" and isinstance(keyword.value, ast.Constant) and keyword.value.value is True for keyword in node.keywords)
        for node in ast.walk(following)
    )
    assert any(
        handler.type is None
        or isinstance(handler.type, ast.Name) and handler.type.id == "BaseException"
        for handler in following.handlers
    )
    assert any(
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "close"
        for handler in following.handlers
        for node in ast.walk(handler)
    )


def test_flow_config_model_contracts():
    torch = pytest.importorskip("torch")
    from smolpert.modelcore.models.scflowmatchvaeV3_core import FlowConfig, nb_nll, scFlowMatchVAE

    with pytest.raises(ValueError, match="positive"):
        FlowConfig(latent_dim=0)
    with pytest.raises(ValueError, match="divisible"):
        FlowConfig(hidden_dim=7, attention_heads=2)

    counts = torch.tensor([[0.0, 1.0, 10.0]])
    mean = torch.tensor([[1.0, 2.0, 3.0]], requires_grad=True)
    dispersion = torch.tensor([2.0, 3.0, 4.0])
    expected = -torch.distributions.NegativeBinomial(
        dispersion, logits=(mean / dispersion).log()
    ).log_prob(counts).mean()
    torch.testing.assert_close(nb_nll(counts, mean, dispersion), expected)

    model = scFlowMatchVAE(
        8,
        4,
        1,
        {"latent_dim": 4, "hidden_dim": 8, "attention_heads": 2, "num_flow_steps": 2},
    )
    controls, covariates = torch.rand(1, 5, 8), torch.ones(1, 1)
    first = model.context(controls, covariates)
    second = model.context(controls.flip(1), covariates)
    args = (torch.rand(1, 4), torch.rand(1, 1), torch.rand(1, 4), covariates)
    torch.testing.assert_close(model.velocity(*args, first), model.velocity(*args, second))
    model.freeze_autoencoder()
    assert not any(parameter.requires_grad for parameter in model.encoder.parameters())
    assert not any(parameter.requires_grad for parameter in model.decoder.parameters())
