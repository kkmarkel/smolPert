"""Physical concentration metadata, independent of categorical control matching."""

import json

import numpy as np
import pandas as pd


DOSE_CONDITION_KEY = "_dose_condition"
_UNIT_TO_NM = {"nM": 1.0, "uM": 1000.0, "µM": 1000.0, "μM": 1000.0, "mM": 1e6, "M": 1e9}


def dose_schema(dose_key, dose_unit, covariate_keys=()):
    """Validate an opt-in concentration column with an explicit physical unit."""
    if dose_key is None:
        if dose_unit is not None:
            raise ValueError("dose_unit requires dose_key")
        return {}
    if (
        not isinstance(dose_key, str)
        or not dose_key
        or dose_key in (covariate_keys or ())
    ):
        raise ValueError("dose_key must be a separate numeric field, not a covariate")
    if dose_unit not in _UNIT_TO_NM:
        raise ValueError("dose_unit must explicitly be one of nM, uM, µM, μM, mM, M")
    return {"dose_key": dose_key, "dose_unit": dose_unit}


def validate_dose_unit_columns(datapaths, dose_unit):
    """Check optional on-disk unit columns without materializing expression."""
    import h5py
    from anndata.io import read_elem

    for path in datapaths:
        with h5py.File(path, "r") as handle:
            if "dose_unit" in handle["obs"]:
                units = pd.Series(read_elem(handle["obs"]["dose_unit"]))
                if not units.eq(dose_unit).all():
                    raise ValueError(
                        f"Mixed or inconsistent dose_unit values in {path}"
                    )


def doses_from_obs(
    obs, *, dose_key, dose_unit, perturbation_key, control_value, delimiter="+"
):
    """Validate single-compound rows and convert their concentrations to nM."""
    if dose_key is None:
        return None
    dose_schema(dose_key, dose_unit)
    if dose_key not in obs:
        raise ValueError(f"Missing concentration column {dose_key!r}")
    if "dose_unit" in obs and not obs["dose_unit"].eq(dose_unit).all():
        raise ValueError(
            "Mixed or inconsistent dose_unit values; harmonize physical units before loading"
        )
    try:
        doses = (
            pd.to_numeric(obs[dose_key], errors="raise").to_numpy(dtype=np.float64)
            * _UNIT_TO_NM[dose_unit]
        )
    except (TypeError, ValueError) as exc:
        raise ValueError("Dose values must be numeric physical concentrations") from exc
    if (
        not np.isfinite(doses).all()
        or (doses < 0).any()
        or (doses > np.finfo(np.float32).max).any()
    ):
        raise ValueError("Dose values must be finite and nonnegative")
    labels = obs[perturbation_key].astype(str)
    if delimiter and labels.str.contains(delimiter, regex=False).any():
        raise ValueError("Dose conditioning currently supports single compounds only")
    if (doses[labels.eq(control_value).to_numpy()] != 0).any():
        raise ValueError("Vehicle controls must have zero compound concentration")
    return doses


def _dose_condition_label(compound, dose):
    """Use one serialization for exact evaluation and golden-reference keys."""
    return json.dumps([str(compound), float(dose)], separators=(",", ":"))


def validate_dose_golden(golden, control_value):
    """Reject dose-blind or noncanonical signatures before exact group matching."""
    if "group" not in golden:
        raise ValueError("A dose-specific golden reference requires treatment groups")
    for group in golden["group"].drop_duplicates():
        if group == control_value:
            continue
        try:
            identity = json.loads(group)
            valid = (
                isinstance(identity, list)
                and len(identity) == 2
                and isinstance(identity[0], str)
                and bool(identity[0])
                and not isinstance(identity[1], bool)
                and isinstance(identity[1], (int, float))
                and np.isfinite(identity[1])
                and identity[1] >= 0
                and group == _dose_condition_label(identity[0], identity[1])
            )
        except (TypeError, ValueError):
            valid = False
        if not valid:
            raise ValueError(
                "Expected canonical dose-specific JSON [compound, concentration_nm] golden groups; regenerate with dose_evaluation_adata"
            )


def dose_evaluation_adata(adata, context):
    """Expose compound–dose treatment identities while preserving control pools."""
    result = adata.copy()
    doses = doses_from_obs(
        result.obs,
        dose_key=context["dose_key"],
        dose_unit=context["dose_unit"],
        perturbation_key=context["perturbation_key"],
        control_value=context["perturbation_control_value"],
        delimiter=context.get("perturbation_combination_delimiter"),
    )
    control = context["perturbation_control_value"]
    result.obs[DOSE_CONDITION_KEY] = pd.Categorical(
        [
            control if str(drug) == control else _dose_condition_label(drug, dose)
            for drug, dose in zip(result.obs[context["perturbation_key"]], doses)
        ]
    )
    return result
