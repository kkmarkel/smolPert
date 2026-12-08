from __future__ import annotations
from typing import Any, Callable, Sequence
from dataclasses import dataclass, InitVar, field
import random
import anndata as ad
import pandas as pd
import torch
from torch.utils.data import Dataset
from scipy.sparse import vstack
import numpy as np

from smolpert.data.dose import dose_schema, doses_from_obs
from smolpert.data.transforms.base import Compose
from smolpert.data.types import SparseMatrix, Example, FrozenDictKeyMap, Batch
from smolpert.data.utils import (
    get_covariates,
    unique_perturbations,
    parse_perturbation_combinations,
    build_control_dict,
    restore_perturbation_combinations,
)
from .prediction_metadata import build_prediction_obs


def unique_perturbation_dataframe(
    dataset: ad.AnnData,
    perturbation_key: str,
    smiles_key: str | None,
    covariate_keys: list[str] = [],
    dose_key: str | None = None,
):
    """Get a dataframe of unique perturbation/covariate values."""
    columns = [perturbation_key, *covariate_keys]
    if dose_key is not None:
        columns.append(dose_key)
    if smiles_key is not None:
        columns.insert(1, smiles_key)
    unique_df = dataset.obs.loc[:, columns].copy()
    unique_df = unique_df.drop_duplicates()
    unique_df = unique_df.reset_index(drop=True)
    return unique_df


@dataclass
class Counterfactual(Dataset):
    """Counterfactual Dataset.

    This dataset is for generating counterfactual perturbation predictions.
    Each item in this dataset corresponds to a single perturbation applied to a
    unique set of covariates. Iterating over this dataset returns a tuple
    consisting of 1) a Batch with the gene expression set to the control expression
    of the corresponding covariates and the perturbations set to the desired
    counterfactual perturbations and 2) a DataFrame with the perturbation and
    covariate metadata.

    Attributes:
        perturbations: a numpy array of size (n_cells, ) where each element is a
          list of perturbations applied to the cell
        covariates: a dictionary of covariates, where each covariate is a numpy
          array of size (n_cells, )
        control_expression: a gene expression matrix of control cells
        control_indexes: a dictionary that maps from each covariate condition to
          a list of control cell indexes
        gene_names: a list of gene names of length n_genes
        transform: a function that transforms a SingleCellExpressionExample
        info: a dictionary of metadata about the dataset
    """
    control_expression: SparseMatrix
    perturbations: Sequence[list[str]]
    covariates: dict[str, Sequence[str]]
    control_indexes: FrozenDictKeyMap
    gene_names: Sequence[str] | None = None
    transforms: InitVar[Callable | Sequence[Callable] | None] = field(default=None)
    info: dict[str, Any] | None = None
    control_embeddings: np.ndarray | None = None
    source_obs: pd.DataFrame | None = None
    prediction_dataframe: pd.DataFrame | None = None
    doses_nm: np.ndarray | None = None

    def __post_init__(self, transforms: Callable | Sequence[Callable] | None):
        try:
            # Input is a list of callables
            if len(transforms) > 1:
                transform = Compose(transforms)
            # Input is a list of a single callable
            else:
                transform = transforms[0]
        # Input is a callable or None
        except TypeError:
            transform = transforms

        self._transform = transform

    @property
    # pylint: disable-next=missing-function-docstring
    def transform(self) -> Callable | None:
        return self._transform

    @transform.setter
    def transform(self, transform: Callable | None):
        # If transform is not None, make sure it is a valid example transform
        if transform is not None:
            self._transform = (
                None  # Set to None to avoid infinite recursion in __getitem__
            )
            try:
                batch, _ = self._get_counterfactual(range(0, min(3, len(self))))
                transform(batch)

            except Exception as e:
                raise ValueError(
                    f"transform ({transform}) must be a function that "
                    f"transforms a Batch"
                ) from e
        self._transform = transform

    def __len__(self):
        return len(self.perturbations)

    def _get_counterfactual(self, idx_list):
        expression_list = []
        covariates = {cov: [] for cov in self.covariates.keys()}
        perturbations = []
        embedding_list = []
        source_obs_list = []
        prediction_row_list = []
        expanded_doses = []

        for idx in idx_list:
            covariates_idx = {cov: value[idx] for cov, value in self.covariates.items()}

            cells_idx = self.control_indexes[covariates_idx]
            expression_list.append(self.control_expression[cells_idx])
            if self.control_embeddings is not None:
                embedding_list.append(self.control_embeddings[cells_idx])
            if self.source_obs is not None and self.prediction_dataframe is not None:
                source_obs_list.append(self.source_obs.iloc[cells_idx])
                prediction_row = self.prediction_dataframe.iloc[[idx]]
                prediction_row_list.append(
                    pd.concat([prediction_row] * len(cells_idx), ignore_index=True)
                )

            for cov in covariates_idx:
                covariates[cov].extend([covariates_idx[cov]] * len(cells_idx))
            perturbations.extend([self.perturbations[idx]] * len(cells_idx))
            if self.doses_nm is not None:
                expanded_doses.extend([self.doses_nm[idx]] * len(cells_idx))

        counterfactual_batch = Batch(
            gene_expression=torch.Tensor(vstack(expression_list).todense()),
            perturbations=perturbations,
            covariates=covariates,
            id=None,
            gene_names=self.gene_names,
            doses_nm=torch.tensor(expanded_doses, dtype=torch.float32)
            if self.doses_nm is not None
            else None,
            embeddings=(
                torch.Tensor(np.concatenate(embedding_list))
                if len(embedding_list) > 0
                else None
            ),
        )
        if source_obs_list and prediction_row_list:
            counterfactual_obs = build_prediction_obs(
                pd.concat(source_obs_list),
                pd.concat(prediction_row_list, ignore_index=True),
                perturbation_key=self.info["perturbation_key"],
                covariate_keys=self.info["covariate_keys"],
                dose_key=self.info.get("dose_key"),
                dose_unit=self.info.get("dose_unit"),
            )
        else:
            counterfactual_obs = pd.DataFrame(covariates)
            counterfactual_obs[self.info["perturbation_key"]] = (
                restore_perturbation_combinations(
                    perturbations,
                    self.info["perturbation_combination_delimiter"],
                    self.info["perturbation_control_value"],
                )
            )

        return (counterfactual_batch, counterfactual_obs)

    def __getitem__(self, idx):
        if isinstance(idx, int):
            idx = [idx]
        counterfactual_batch, counterfactual_obs = self._get_counterfactual(idx)
        if self.transform is not None:
            counterfactual_batch = self.transform(counterfactual_batch)
        return counterfactual_batch, counterfactual_obs

    @staticmethod
    def from_anndata(
        control_adata: ad.AnnData,
        prediction_dataframe: pd.DataFrame,
        perturbation_key: str,
        perturbation_combination_delimiter: str | None = "+",
        covariate_keys: list[str] | None = None,
        perturbation_control_value: str | None = None,
        seed: int = 0,
        max_control_cells_per_covariate: int = 1000,
        smiles_key: str | None = None,
        embedding_key: str | None = None,
        dose_key: str | None = None,
        dose_unit: str | None = None,
    ) -> tuple[Counterfactual, dict[str, Any]]:
        """Create a Counterfactual dataset from a control AnnData object and a
            prediction_dataframe containing desired counterfactual predictions.

        Args:
            control_adata: an AnnData object with control cells
            prediction_dataframe: a dataframe containing the desired counterfactual
                predictions. Must contain columns for perturbations and covariates.
            perturbation_key: the key in adata.obs that contains the perturbations
            perturbation_combination_delimiter: the delimiter used to separate
                perturbations in the perturbation_key
            covariate_keys: a list of keys in adata.obs that contain the covariates
            perturbation_control_value: the value in adata.obs[perturbation_key]
                that corresponds to unperturbed control cells
            seed: a random seed for sampling control cells
            max_control_cells_per_covariate: the maximum number of control cells
                to sample for each unique covariate combination for generating
                counterfactual predictions
            embedding_key: the key in adata.obsm that contains the embeddings

        Returns:
            A tuple (dataset, info), where dataset is a Counterfactual
              dataset and info is a dictionary containing supplementary
              information about the dataset not contained in the dataset itself
              (e.g. perturbation and covariate unique values). This information
              can be used to setup data pipelines.
        """
        # Raise error if perturbation control value is unknown
        if perturbation_control_value is None:
            raise ValueError("Must specify perturbation_control_value")

        if covariate_keys is None:
            covariate_keys = ["dummy_covariate"]
            prediction_dataframe["dummy_covariate"] = "1"
            control_adata.obs["dummy_covariate"] = "1"

        prediction_dataframe[perturbation_key] = prediction_dataframe[
            perturbation_key
        ].astype("category")

        schema = dose_schema(dose_key, dose_unit, covariate_keys)
        doses_from_obs(
            control_adata.obs,
            dose_key=dose_key,
            dose_unit=dose_unit,
            perturbation_key=perturbation_key,
            control_value=perturbation_control_value,
            delimiter=perturbation_combination_delimiter,
        )
        doses_nm = doses_from_obs(
            prediction_dataframe,
            dose_key=dose_key,
            dose_unit=dose_unit,
            perturbation_key=perturbation_key,
            control_value=perturbation_control_value,
            delimiter=perturbation_combination_delimiter,
        )

        # Parse perturbations
        perturbations, perturbation_uniques = parse_perturbation_combinations(
            prediction_dataframe[perturbation_key],
            perturbation_combination_delimiter,
            perturbation_control_value,
        )
        # Get covariates
        covariates, covariate_uniques = get_covariates(
            prediction_dataframe, covariate_keys
        )

        pert_smiles_map = None
        # If SMILES are present in the anndata.obs, get unique smiles and build perturbation->SMILES map
        if smiles_key is not None:
            pert_smiles_map = {}
            for perturb, smiles in zip(prediction_dataframe[perturbation_key], prediction_dataframe[smiles_key]):
                perturb_list = perturb.split(perturbation_combination_delimiter)
                smiles_list = smiles.split(perturbation_combination_delimiter) if pd.notna(smiles) else [None]*len(perturb_list)

                for p, s in zip(perturb_list, smiles_list):
                    if p not in pert_smiles_map:
                        pert_smiles_map[p] = s
                    else:
                        # check for consistency
                        if pert_smiles_map[p] != s:
                            print(f"Warning: {p} has multiple SMILES: {pert_smiles_map[p]} vs {s}")
            # Now pert_smiles_map is a dictionary: {'DrugA': 'CCO', 'DrugB': 'CCN', ...}
            pert_smiles_map.pop(perturbation_control_value, None) # might think about this more, since control can have SMILES like DMSO


        info = dict(
            perturbation_uniques=perturbation_uniques,
            covariate_uniques=covariate_uniques,
            pert_smiles_map=pert_smiles_map,
            perturbation_key=perturbation_key,
            covariate_keys=covariate_keys,
            smiles_key=smiles_key,
            perturbation_combination_delimiter=perturbation_combination_delimiter,
            perturbation_control_value=perturbation_control_value,
        )

        info.update(schema)
        control_indexes = build_control_dict(control_adata.obs, covariate_keys)
        ## Sample control cells if above max_control_cells_per_covariate
        random.seed(seed)
        sampled_control_indexes = FrozenDictKeyMap()
        for covs in control_indexes:
            sampled_control_indexes[covs] = random.sample(
                list(control_indexes[covs]),
                k=min(max_control_cells_per_covariate, len(control_indexes[covs])),
            )

        ## Optionally extract embeddings
        if embedding_key is not None:
            control_embeddings = (
            control_adata.obsm[embedding_key])
        else:
            control_embeddings = None

        # Create perturbation dataset
        dataset = Counterfactual(
            control_expression=control_adata.X,
            perturbations=perturbations,
            covariates=covariates,
            control_indexes=sampled_control_indexes,
            gene_names=control_adata.var_names.to_list(),
            info=info,
            control_embeddings=control_embeddings,
            source_obs=control_adata.obs.copy(),
            prediction_dataframe=prediction_dataframe.copy(),
            doses_nm=doses_nm,
        )

        return (
            dataset,
            info,
        )


@dataclass
class CounterfactualWithReference(Counterfactual):
    """Counterfactual Dataset with matched Reference Data.

    This dataset inherits from Counterfactual Dataset and also contains the
    observed reference data as an AnnData object. Iterating over this dataset
    will return a tuple of 1) the counterfactual Batch for generating
    predictions, 2) the counterfactual metadata, and 3) the reference data for
    the corresponding perturbations and covariates.

    Attributes:
        reference_indexes: a dictionary that maps from each covariate/perturbation
            condition to a list of cell indexes in the reference_adata
        reference_adata: a anndata object with the observed reference data
    """

    reference_indexes: dict[str, FrozenDictKeyMap] | None = None
    reference_adata: ad.AnnData | None = None

    def _get_reference(self, idx_list):
        adata_list = []
        controls_idx = set()
        for idx in idx_list:
            key_dict = {cov: value[idx] for cov, value in self.covariates.items()}
            key_dict["_parsed_perturbations"] = frozenset(self.perturbations[idx])
            if self.doses_nm is not None:
                key_dict["_dose_nm"] = self.doses_nm[idx]
            adata_list.append(self.reference_adata[self.reference_indexes[key_dict]])

            key_dict["_parsed_perturbations"] = frozenset()
            if self.doses_nm is not None:
                key_dict["_dose_nm"] = 0.0
            controls_idx.update(self.reference_indexes[key_dict])

        reference_adata_idx = ad.concat(adata_list)
        reference_adata_idx = reference_adata_idx[
            reference_adata_idx.obs[self.info["perturbation_key"]]
            != self.info["perturbation_control_value"]
        ]
        controls_idx = list(controls_idx)
        reference_adata_idx = ad.concat(
            [reference_adata_idx, self.reference_adata[controls_idx, :]]
        )
        return reference_adata_idx

    def __getitem__(self, idx):
        if isinstance(idx, int):
            idx = [idx]
        counterfactual_batch, counterfactual_obs = super(
            CounterfactualWithReference, self
        ).__getitem__(idx)
        reference_adata = self._get_reference(idx)
        return counterfactual_batch, counterfactual_obs, reference_adata

    @staticmethod
    def from_anndata(
        adata: ad.AnnData,
        perturbation_key: str,
        perturbation_combination_delimiter: str | None = "+",
        perturbation_control_value: str | None = None,
        covariate_keys: list[str] | None = None,
        smiles_key: str | None = None,
        seed: int = 0,
        max_control_cells_per_covariate: int = 1000,
        embedding_key: str | None = None,
        dose_key: str | None = None,
        dose_unit: str | None = None,
    ) -> tuple[CounterfactualWithReference, dict[str, Any]]:
        """Create a CounterfactualWithReference dataset from an AnnData object.

        Args:
            adata: the AnnData object to evaluate (i.e. the AnnData that
                corresponds to the test split)
            perturbation_key: the key in adata.obs that contains the perturbations
            perturbation_combination_delimiter: the delimiter used to separate
                perturbations in the perturbation_key
            covariate_keys: a list of keys in adata.obs that contain the covariates
            perturbation_control_value: the value in adata.obs[perturbation_key]
                that corresponds to unperturbed control cells
            seed: a random seed for sampling control cells
            max_control_cells_per_covariate: the maximum number of control cells
                to sample for each unique covariate combination for generating
                counterfactual predictions

        Returns:
            A tuple (dataset, info), where dataset is a CounterfactualWithReference
                dataset and info is a dictionary containing supplementary
                information about the dataset not contained in the dataset itself
                (e.g. perturbation and covariate unique values). This information
                can be used to setup data pipelines.
        """
        adata = adata.copy() # make explicit copy since later we modify obs
        if covariate_keys is None:
            covariate_keys = ["dummy_covariate"]
            adata.obs["dummy_covariate"] = "1"

        if perturbation_control_value is None:
            raise ValueError("Must specify perturbation_control_value")

        if perturbation_control_value not in adata.obs[perturbation_key].unique():
            raise ValueError(
                f"perturbation_control_value {perturbation_control_value} not in "
                f"{perturbation_key} column of adata"
            )

        prediction_dataframe = unique_perturbation_dataframe(
            adata,
            perturbation_key,
            smiles_key=smiles_key,
            covariate_keys=covariate_keys,
            dose_key=dose_key,
        )

        control_adata = adata[adata.obs[perturbation_key] == perturbation_control_value]
        counterfactual_dataset, info = Counterfactual.from_anndata(
            control_adata=control_adata,
            prediction_dataframe=prediction_dataframe,
            perturbation_key=perturbation_key,
            perturbation_combination_delimiter=perturbation_combination_delimiter,
            covariate_keys=covariate_keys,
            perturbation_control_value=perturbation_control_value,
            seed=seed,
            max_control_cells_per_covariate=max_control_cells_per_covariate,
            smiles_key=smiles_key,
            embedding_key=embedding_key,
            dose_key=dose_key,
            dose_unit=dose_unit,
        )

        parsed_adata_perturbations = parse_perturbation_combinations(
            adata.obs[perturbation_key],
            perturbation_combination_delimiter,
            perturbation_control_value,
        )[0]
        adata.obs["_parsed_perturbations"] = [
            frozenset(x) for x in parsed_adata_perturbations
        ]
        reference_keys = ["_parsed_perturbations"] + covariate_keys
        if dose_key is not None:
            adata.obs["_dose_nm"] = doses_from_obs(
                adata.obs,
                dose_key=dose_key,
                dose_unit=dose_unit,
                perturbation_key=perturbation_key,
                control_value=perturbation_control_value,
                delimiter=perturbation_combination_delimiter,
            )
            reference_keys.append("_dose_nm")
        reference_indexes = build_control_dict(adata.obs, reference_keys)

        # Create perturbation dataset
        dataset = CounterfactualWithReference(
            perturbations=counterfactual_dataset.perturbations,
            covariates=counterfactual_dataset.covariates,
            control_expression=counterfactual_dataset.control_expression,
            control_indexes=counterfactual_dataset.control_indexes,
            gene_names=counterfactual_dataset.gene_names,
            info=info,
            reference_adata=adata,
            reference_indexes=reference_indexes,
            control_embeddings=counterfactual_dataset.control_embeddings,
            source_obs=counterfactual_dataset.source_obs,
            prediction_dataframe=counterfactual_dataset.prediction_dataframe,
            doses_nm=counterfactual_dataset.doses_nm,
        )

        return (
            dataset,
            info,
        )
