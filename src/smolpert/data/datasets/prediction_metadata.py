from __future__ import annotations

from collections import Counter
from typing import Sequence

import anndata as ad
import pandas as pd


def prepare_prediction_metadata(
    inference_adata: ad.AnnData,
    prediction_dataframe: pd.DataFrame,
    *,
    perturbation_key: str,
    perturbation_control_value: str,
    covariate_keys: Sequence[str],
    use_all_cells: bool,
    inference_dataset_path: str | None,
) -> tuple[ad.AnnData, pd.DataFrame]:
    """Validate/fill prediction metadata before Counterfactual construction."""
    if perturbation_key not in inference_adata.obs:
        raise ValueError(f"Inference AnnData is missing perturbation column {perturbation_key!r}")
    if perturbation_key not in prediction_dataframe:
        raise ValueError(f"Prediction dataframe is missing perturbation column {perturbation_key!r}")

    control_adata = inference_adata.copy() if use_all_cells else inference_adata[
        inference_adata.obs[perturbation_key] == perturbation_control_value
    ].copy()
    if control_adata.n_obs == 0:
        raise ValueError(
            f"No eligible inference rows where {perturbation_key!r} equals "
            f"{perturbation_control_value!r} in {inference_dataset_path!r}"
        )

    pred_df = prediction_dataframe.copy()
    omitted_covariate_keys = []
    for covariate_key in covariate_keys:
        if covariate_key not in pred_df and covariate_key not in control_adata.obs:
            raise ValueError(
                f"Covariate {covariate_key!r} is absent from both prediction dataframe "
                "and inference AnnData obs"
            )
        if covariate_key not in pred_df:
            omitted_covariate_keys.append(covariate_key)
            continue
        if covariate_key not in control_adata.obs:
            values = pred_df[covariate_key].dropna().unique().tolist()
            if len(values) != 1:
                raise ValueError(
                    f"Inference AnnData is missing covariate {covariate_key!r} and "
                    f"prediction values are ambiguous: {values!r}"
                )
            control_adata.obs[covariate_key] = values[0]

    expanded_requests = []
    for _, request in pred_df.iterrows():
        matching = control_adata.obs
        parts = []
        for covariate_key in covariate_keys:
            if covariate_key not in request:
                continue
            value = request[covariate_key]
            parts.append(f"{covariate_key}={value}")
            matching = matching[matching[covariate_key] == value]
        if matching.empty:
            raise ValueError(
                "No eligible controls for requested covariate combination "
                + ", ".join(parts)
            )
        if omitted_covariate_keys:
            for _, values in matching[list(omitted_covariate_keys)].drop_duplicates().iterrows():
                expanded_request = request.to_dict()
                for covariate_key in omitted_covariate_keys:
                    expanded_request[covariate_key] = values[covariate_key]
                expanded_requests.append(expanded_request)
        else:
            expanded_requests.append(request.to_dict())

    if expanded_requests:
        pred_df = pd.DataFrame(expanded_requests)

    return control_adata, pred_df


def build_prediction_obs(
    source_obs: pd.DataFrame,
    prediction_dataframe: pd.DataFrame,
    *,
    perturbation_key: str,
    covariate_keys: Sequence[str],
    dose_key: str | None = None,
    dose_unit: str | None = None,
) -> pd.DataFrame:
    """Build traceable output obs rows from source cells and prediction requests."""
    def covariate_value(source_row: pd.Series, request: pd.Series, covariate_key: str):
        if covariate_key in request:
            return request[covariate_key]
        if covariate_key in source_row:
            return source_row[covariate_key]
        raise ValueError(
            f"Covariate {covariate_key!r} is absent from both prediction request "
            "and source obs"
        )

    if len(source_obs) != len(prediction_dataframe):
        rows = []
        for _, request in prediction_dataframe.iterrows():
            matching = source_obs
            for covariate_key in covariate_keys:
                if covariate_key in request:
                    matching = matching[matching[covariate_key] == request[covariate_key]]
                elif covariate_key not in matching:
                    raise ValueError(
                        f"Covariate {covariate_key!r} is absent from both prediction request "
                        "and source obs"
                    )
            if matching.empty:
                values = ", ".join(
                    f"{covariate_key}={request[covariate_key]}"
                    for covariate_key in covariate_keys
                    if covariate_key in request
                )
                raise ValueError(f"No eligible controls for requested covariate combination {values}")
            for _, source_row in matching.iterrows():
                rows.append((source_row, request))
    else:
        rows = list(zip((row for _, row in source_obs.iterrows()), (row for _, row in prediction_dataframe.iterrows())))

    output_rows: list[dict] = []
    index_values: list[str] = []
    seen: Counter[str] = Counter()
    for source_row, request in rows:
        row = source_row.to_dict()
        for covariate_key in covariate_keys:
            target_value = covariate_value(source_row, request, covariate_key)
            if covariate_key in request and covariate_key in row and row[covariate_key] != target_value:
                row[f"source_{covariate_key}"] = row[covariate_key]
            row[covariate_key] = target_value
        row[perturbation_key] = request[perturbation_key]
        if "requested_perturbation" in request:
            row["requested_perturbation"] = request["requested_perturbation"]
        if dose_key is not None:
            if dose_key not in request:
                raise ValueError(
                    f"Prediction request is missing concentration {dose_key!r}"
                )
            if dose_key in row:
                row[f"source_{dose_key}"] = row[dose_key]
            row[dose_key] = request[dose_key]
            row["dose_unit"] = dose_unit
        output_rows.append(row)

        source_id = str(source_row.name)
        parts = [source_id, str(request[perturbation_key])]
        parts.extend(
            f"{covariate_key}={covariate_value(source_row, request, covariate_key)}"
            for covariate_key in covariate_keys
        )
        if dose_key is not None:
            parts.append(f"{dose_key}={request[dose_key]}{dose_unit}")
        base_index = "|".join(parts)
        suffix = seen[base_index]
        seen[base_index] += 1
        index_values.append(base_index if suffix == 0 else f"{base_index}__{suffix}")

    obs = pd.DataFrame(output_rows, index=index_values)
    obs.index.name = source_obs.index.name
    return obs


def validate_prediction_smiles_map(
    prediction_dataframe: pd.DataFrame,
    *,
    perturbation_key: str,
    smiles_key: str | None,
    perturbation_control_value: str,
    delimiter: str,
    known_smiles_map: dict[str, str] | None = None,
) -> dict[str, str] | None:
    """Return a SMILES map, star-suffixing labels that conflict with known mappings."""
    if smiles_key is None or smiles_key not in prediction_dataframe:
        return None

    smiles_map: dict[str, str] = {}
    occupied_smiles = dict(known_smiles_map or {})
    names_by_smiles: dict[tuple[str, str], str] = {}
    for index, row in prediction_dataframe.iterrows():
        perturbation_label = str(row[perturbation_key])
        perturbations = perturbation_label.split(delimiter)
        raw_smiles = row[smiles_key]
        if pd.isna(raw_smiles):
            smiles_values = [None] * len(perturbations)
        elif delimiter in perturbation_label:
            smiles_values = str(raw_smiles).split(delimiter)
        else:
            smiles_values = [str(raw_smiles)]
        if len(smiles_values) != len(perturbations):
            raise ValueError(
                f"SMILES column {smiles_key!r} does not match perturbation combination "
                f"{row[perturbation_key]!r}"
            )

        resolved = []
        for perturbation, smiles in zip(perturbations, smiles_values):
            if perturbation == perturbation_control_value or smiles is None:
                resolved.append(perturbation)
                continue
            key = (perturbation, smiles)
            if key not in names_by_smiles:
                resolved_name = perturbation
                while resolved_name in occupied_smiles and occupied_smiles[resolved_name] != smiles:
                    resolved_name += "*"
                names_by_smiles[key] = resolved_name
                if resolved_name not in occupied_smiles:
                    smiles_map[resolved_name] = smiles
                    occupied_smiles[resolved_name] = smiles
            resolved.append(names_by_smiles[key])
        prediction_dataframe.at[index, perturbation_key] = delimiter.join(resolved)

    return smiles_map
