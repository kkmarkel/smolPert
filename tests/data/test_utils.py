from __future__ import annotations

import pandas as pd

from smolpert.data.utils import build_control_dict


def test_build_control_dict_empty_covariates_uses_shared_pool() -> None:
    controls = pd.DataFrame({"cell_type": ["A549", "K562", "MCF7"]})

    control_indexes = build_control_dict(controls, [])

    assert list(control_indexes[{}]) == [0, 1, 2]


def test_build_control_dict_accepts_single_frozenset_key() -> None:
    controls = pd.DataFrame(
        {"_parsed_perturbations": [frozenset({"drug-a"}), frozenset({"drug-b"})]}
    )

    control_indexes = build_control_dict(controls, ["_parsed_perturbations"])

    assert list(control_indexes[{"_parsed_perturbations": frozenset({"drug-a"})}]) == [0]
