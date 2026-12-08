from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

from smolpert.modelcore.checkpoint_family import (
    validate_legacy_checkpoint,
    validate_legacy_checkpoint_path,
)


def _v3_checkpoint(marker=True):
    checkpoint = {
        "format_version": "0.5.1",
        "specification": {},
        "data_contract": {},
        "stage": "flow",
    }
    if marker:
        checkpoint["checkpoint_family"] = "smolpert.population.v3"
    return checkpoint


@pytest.mark.parametrize("checkpoint", [_v3_checkpoint(), _v3_checkpoint(False)])
def test_legacy_checkpoint_rejects_v3_envelopes(checkpoint):
    with pytest.raises(ValueError, match="V3-native checkpoint"):
        validate_legacy_checkpoint(checkpoint)


def test_legacy_checkpoint_accepts_lightning():
    validate_legacy_checkpoint({"pytorch-lightning_version": "2.5", "state_dict": {}})


def test_legacy_checkpoint_path_accepts_null():
    validate_legacy_checkpoint_path(None)


@pytest.mark.parametrize("alias", ["last", "hpc", "best"])
def test_legacy_checkpoint_path_accepts_lightning_aliases(alias):
    validate_legacy_checkpoint_path(alias, require_file=False)


@pytest.mark.parametrize("alias", ["last", "hpc", "best"])
def test_prediction_requires_concrete_checkpoint_file(alias):
    with pytest.raises(ValueError, match=alias):
        validate_legacy_checkpoint_path(alias, require_file=True)


def test_legacy_checkpoint_path_reports_missing_file(tmp_path):
    path = tmp_path / "missing.ckpt"

    with pytest.raises(ValueError, match=str(path)):
        validate_legacy_checkpoint_path(path, require_file=True)


@pytest.mark.parametrize("marker", [True, False])
def test_legacy_train_and_test_paths_reject_v3_files(tmp_path, monkeypatch, marker):
    path = tmp_path / "model.pt"
    path.touch()
    monkeypatch.setitem(
        sys.modules,
        "torch",
        SimpleNamespace(load=lambda *args, **kwargs: _v3_checkpoint(marker)),
    )

    with pytest.raises(ValueError, match="V3-native checkpoint"):
        validate_legacy_checkpoint_path(path, require_file=False)
