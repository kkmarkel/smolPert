from __future__ import annotations

import ast
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
SCFLOWMATCHVAE_SOURCE = ROOT / "src/smolpert/modelcore/models/scflowmatchvae.py"
BASE_MODEL_CONFIG = ROOT / "src/smolpert/configs/model/scflowmatchvae.yaml"
EXPERIMENT_CONFIGS = [
    ROOT / "src/smolpert/configs/experiment/fast_test/fast_test_scflowmatchvae.yaml",
    ROOT / "src/smolpert/configs/experiment/scflowmatchvae_sciplex3_10umol_24h.yaml",
]

CANONICAL_TARGET = "smolpert.modelcore.models.scFlowMatchVAE"
REQUIRED_MODEL_KEYS = {
    "reconstruction_loss",
    "encoder",
    "lambda_kl",
    "lambda_flow",
    "library_size_mode",
    "flow_hidden_dims",
    "flow_time_embed_dim",
    "num_flow_steps",
    "flow_dropout",
    "flow_solver",
    "flow_start",
    "flow_noise_scale",
    "output_activation",
}
REQUIRED_MODEL_DEFAULTS = {
    "reconstruction_loss": "gaussian",
    "encoder": "VAE",
    "lambda_kl": "1.0",
    "lambda_flow": "1.0",
    "flow_solver": "heun",
    "flow_start": "gaussian",
    "flow_noise_scale": "1.0",
    "output_activation": "auto",
}
STALE_MODEL_KEYS = {
    "adv_weight",
    "beta_kl",
    "diffusion_enabled",
    "diffusion_loss",
    "diffusion_model",
    "dropout",
    "encoder_width",
    "kl_weight",
    "latent_combination",
    "n_layers",
    "penalty_weight",
    "recon_loss",
    "use_adversary",
    "use_attention",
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


def _constructor_kwargs() -> set[str]:
    module = ast.parse(SCFLOWMATCHVAE_SOURCE.read_text(encoding="utf-8"))
    for node in module.body:
        if isinstance(node, ast.ClassDef) and node.name == "scFlowMatchVAE":
            init = next(
                item
                for item in node.body
                if isinstance(item, ast.FunctionDef) and item.name == "__init__"
            )
            return {arg.arg for arg in init.args.args if arg.arg != "self"}
    raise AssertionError("Could not locate scFlowMatchVAE.__init__ in source file")


def _model_section(path: Path) -> dict[str, None]:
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
            keys[stripped.split(":", 1)[0]] = None
    return keys


def test_base_model_target_and_keys() -> None:
    constructor_kwargs = _constructor_kwargs()
    assert _top_level_scalar(BASE_MODEL_CONFIG, "_target_") == CANONICAL_TARGET
    model_keys = _top_level_keys(BASE_MODEL_CONFIG) - {"_target_"}
    assert model_keys <= constructor_kwargs
    assert STALE_MODEL_KEYS.isdisjoint(model_keys)


def test_base_model_config_declares_flow_matching_controls() -> None:
    model_keys = _top_level_keys(BASE_MODEL_CONFIG) - {"_target_"}
    assert REQUIRED_MODEL_KEYS <= model_keys
    assert STALE_MODEL_KEYS.isdisjoint(model_keys)


def test_base_model_config_declares_runtime_defaults() -> None:
    for key, value in REQUIRED_MODEL_DEFAULTS.items():
        assert _top_level_scalar(BASE_MODEL_CONFIG, key) == value


def test_experiment_model_overrides_match_constructor_contract() -> None:
    constructor_kwargs = _constructor_kwargs()
    for path in EXPERIMENT_CONFIGS:
        model_keys = set(_model_section(path))
        assert model_keys <= constructor_kwargs, (
            f"{path} contains non-scFlowMatchVAE constructor keys: "
            f"{sorted(model_keys - constructor_kwargs)}"
        )


def test_experiment_configs_reject_stale_model_keys() -> None:
    for path in EXPERIMENT_CONFIGS:
        stale_keys = STALE_MODEL_KEYS & set(_model_section(path))
        assert not stale_keys, f"{path} contains stale model keys: {sorted(stale_keys)}"
