from __future__ import annotations

from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
TRAIN_CONFIG = ROOT / "src/smolpert/configs/train.yaml"
HYDRA_CONFIG = ROOT / "src/smolpert/configs/hydra/default.yaml"
TRAIN_SOURCE = ROOT / "src/smolpert/modelcore/train.py"
PREDICT_CONFIG = ROOT / "src/smolpert/configs/predict.yaml"
PREDICT_SOURCE = ROOT / "src/smolpert/modelcore/predict.py"
HYDRA_RESOLVERS_SOURCE = ROOT / "src/smolpert/modelcore/hydra_resolvers.py"
LA_HVG_EXPERIMENT = (
    ROOT / "src/smolpert/configs/experiment/LA_sciplex3_10umol_24h_hvg.yaml"
)


def _top_level_scalar(path: Path, key: str) -> str:
    prefix = f"{key}:"
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith(prefix):
            return line.removeprefix(prefix).strip()

    raise AssertionError(f"{path} does not define top-level key {key!r}")


def test_train_and_predict_configs_declare_nullable_train_run_name() -> None:
    assert _top_level_scalar(TRAIN_CONFIG, "train_run_name") == "null"
    assert _top_level_scalar(PREDICT_CONFIG, "train_run_name") == "null"


def test_hydra_train_run_dir_appends_optional_run_suffix() -> None:
    text = HYDRA_CONFIG.read_text(encoding="utf-8")
    suffix = "${optional_run_suffix:${train_run_name}}"

    assert (
        "dir: ${paths.log_dir}/${task_name}/runs/"
        "${now:%Y-%m-%d}_${now:%H-%M-%S}"
        f"{suffix}"
    ) in text
    assert (
        "dir: ${paths.log_dir}/${task_name}/multiruns/"
        "${now:%Y-%m-%d}_${now:%H-%M-%S}"
        f"{suffix}"
    ) in text
    assert "_${optional_run_suffix" not in text


def test_sources_register_optional_run_suffix_before_hydra_main() -> None:
    resolver_text = HYDRA_RESOLVERS_SOURCE.read_text(encoding="utf-8")
    assert "OmegaConf.register_new_resolver" in resolver_text
    assert "optional_run_suffix" in resolver_text

    for path in (TRAIN_SOURCE, PREDICT_SOURCE):
        text = path.read_text(encoding="utf-8")
        resolver_index = text.index("register_hydra_resolvers()")
        hydra_main_index = text.index("@hydra.main")

        assert "register_hydra_resolvers" in text
        assert resolver_index < hydra_main_index


def test_la_hvg_experiment_declares_readable_train_run_name() -> None:
    assert _top_level_scalar(LA_HVG_EXPERIMENT, "train_run_name") == "LA_sciplex3_hvg"
