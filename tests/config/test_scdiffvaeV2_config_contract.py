from __future__ import annotations

import ast
from inspect import signature
from pathlib import Path

from hydra import compose, initialize_config_dir

from smolpert.modelcore.models.scdiffvaeV2 import scDiffVAEV2


ROOT = Path(__file__).resolve().parents[2]
SCDIFFVAE_SOURCE = ROOT / "src/smolpert/modelcore/models/scdiffvaeV2.py"
BASE_MODEL_CONFIG = ROOT / "src/smolpert/configs/model/scdiffvaeV2.yaml"
EXPERIMENT_CONFIGS = [
    ROOT / "src/smolpert/configs/experiment/fast_test/fast_test_scdiffvaeV2.yaml",
    ROOT / "src/smolpert/configs/experiment/scdiffvaeV2_sciplex3_10umol_24h_hvg.yaml",
]

CANONICAL_TARGET = "smolpert.modelcore.models.scDiffVAEV2"
REQUIRED_PHASE2_MODEL_KEYS = {
    "reconstruction_loss",
    "encoder",
    "use_attention",
    "latent_combination",
    "diffusion_enabled",
    "diffusion_loss",
    "diffusion_model",
    "lambda_kl",
    "lambda_diff",
    "library_size_mode",
}
REQUIRED_PHASE2_MODEL_DEFAULTS = {
    "reconstruction_loss": "gaussian",
    "encoder": "VAE",
    "diffusion_enabled": "true",
    "diffusion_loss": "v",
    "diffusion_model": "mlp",
    "lambda_kl": "1.0",
    "lambda_diff": "1.0",
}
STALE_MODEL_KEYS = {
    "adv_weight",
    "beta_kl",
    "drug_sparsity_weight",
    "dropout",
    "encoder_width",
    "kl_weight",
    "n_layers",
    "penalty_weight",
    "recon_loss",
    "use_adversary",
    "variational",
}


def _top_level_scalar(path: Path, key: str) -> str:
    prefix = f"{key}:"
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith(prefix):
            return line.removeprefix(prefix).strip()

    raise AssertionError(f"{path} does not define top-level key {key!r}")


def _top_level_keys(path: Path) -> set[str]:
    keys: set[str] = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or line[:1].isspace():
            continue
        if ":" in stripped:
            keys.add(stripped.split(":", 1)[0])
    return keys


def _scdiffvaeV2_constructor_kwargs() -> set[str]:
    module = ast.parse(SCDIFFVAE_SOURCE.read_text(encoding="utf-8"))
    for node in module.body:
        if isinstance(node, ast.ClassDef) and node.name == "scDiffVAEV2":
            init = next(
                item
                for item in node.body
                if isinstance(item, ast.FunctionDef) and item.name == "__init__"
            )
            return {arg.arg for arg in init.args.args if arg.arg != "self"}

    raise AssertionError("Could not locate scDiffVAEV2.__init__ in source file")


def _model_section(path: Path) -> dict:
    in_model = False
    keys: dict[str, None] = {}

    for line in path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if line == "model:":
            in_model = True
            continue
        if in_model and not line[:1].isspace():
            break
        if in_model and line.startswith("  ") and not line.startswith("    "):
            key = stripped.split(":", 1)[0]
            keys[key] = None

    return keys


def test_base_model_target_and_keys() -> None:
    constructor_kwargs = _scdiffvaeV2_constructor_kwargs()

    assert _top_level_scalar(BASE_MODEL_CONFIG, "_target_") == CANONICAL_TARGET

    model_keys = _top_level_keys(BASE_MODEL_CONFIG) - {"_target_"}
    assert model_keys <= constructor_kwargs
    assert STALE_MODEL_KEYS.isdisjoint(model_keys)


def test_base_model_config_declares_phase2_spec_controls() -> None:
    model_keys = _top_level_keys(BASE_MODEL_CONFIG) - {"_target_"}

    assert REQUIRED_PHASE2_MODEL_KEYS <= model_keys
    assert STALE_MODEL_KEYS.isdisjoint(model_keys)


def test_base_model_config_declares_phase2_runtime_defaults() -> None:
    for key, value in REQUIRED_PHASE2_MODEL_DEFAULTS.items():
        assert _top_level_scalar(BASE_MODEL_CONFIG, key) == value


def test_base_model_config_defaults_to_vae() -> None:
    assert _top_level_scalar(BASE_MODEL_CONFIG, "encoder") == "VAE"


def test_default_diffusion_steps_match_runtime_and_config() -> None:
    assert signature(scDiffVAEV2).parameters["num_diffusion_steps"].default == 100
    assert _top_level_scalar(BASE_MODEL_CONFIG, "num_diffusion_steps") == "100"


def test_experiment_model_overrides_match_constructor_contract() -> None:
    constructor_kwargs = _scdiffvaeV2_constructor_kwargs()

    for path in EXPERIMENT_CONFIGS:
        model = _model_section(path)
        model_keys = set(model)

        assert model_keys <= constructor_kwargs, (
            f"{path} contains non-scDiffVAEV2 constructor keys: "
            f"{sorted(model_keys - constructor_kwargs)}"
        )


def test_experiment_configs_reject_stale_model_keys() -> None:
    for path in EXPERIMENT_CONFIGS:
        model = _model_section(path)
        stale_keys = STALE_MODEL_KEYS & set(model)

        assert not stale_keys, f"{path} contains stale model keys: {sorted(stale_keys)}"


def test_scdiffvaeV2_experiments_request_paired_controls() -> None:
    add_controls = {
        path.name: ast.literal_eval(
            next(
                line.split(":", 1)[1].strip()
                for line in path.read_text(encoding="utf-8").splitlines()
                if line.startswith("  add_controls:")
            )
        )
        for path in EXPERIMENT_CONFIGS
    }

    assert add_controls == {
        "fast_test_scdiffvaeV2.yaml": True,
        "scdiffvaeV2_sciplex3_10umol_24h_hvg.yaml": True,
    }


def test_scdiffvaeV2_experiments_retain_cell_type_covariates() -> None:
    covariate_keys = {}
    config_dir = str(ROOT / "src/smolpert/configs")
    for path in EXPERIMENT_CONFIGS:
        with initialize_config_dir(config_dir=config_dir, version_base="1.3"):
            config = compose(
                config_name="train",
                overrides=[
                    "experiment="
                    + path.relative_to(ROOT / "src/smolpert/configs/experiment")
                    .with_suffix("")
                    .as_posix()
                ],
            )
        covariate_keys[path.name] = list(config.data.covariate_keys)

    assert covariate_keys == {
        "fast_test_scdiffvaeV2.yaml": ["cell_type"],
        "scdiffvaeV2_sciplex3_10umol_24h_hvg.yaml": ["cell_type"],
    }


def test_molformer_random_stratified_experiment_is_self_contained() -> None:
    config_dir = str(ROOT / "src/smolpert/configs")
    with initialize_config_dir(config_dir=config_dir, version_base="1.3"):
        config = compose(
            config_name="train",
            overrides=[
                "experiment=sciplex3_interpolation_bench1/scdiffvaeV2/"
                "scdiffvaeV2_response_v1_winner"
            ],
        )

    assert config.data.transform.conf.perturbation_encoding == "molformer"
    assert config.data.transform.conf.pert_emb_dim == 768
    assert config.data.splitter.task == "random_stratified"
    assert config.data.splitter.splitter_seed == 42
    assert list(config.data.splitter.covariate_keys) == ["cell_type", "perturbation"]
