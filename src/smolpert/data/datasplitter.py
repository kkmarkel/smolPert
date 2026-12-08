from sklearn.model_selection import train_test_split
from collections import defaultdict
import numpy as np
import random
from omegaconf import DictConfig
import os

from smolpert.data.perturbation_structure import PerturbationStructure


class PerturbationDataSplitter:
    """
    Class to split data into train/val/test using precomputed PerturbationStructure.
    """

    def __init__(
        self,
        perturbation_structure: PerturbationStructure,
        covariate_codes_merged: np.ndarray,
        unique_covariates: np.ndarray,
        covariate_keys: list[str],
        perturbation_combination_delimiter: str = "+",
        metadata=None,
    ):
        """Initialize PerturbationDataSplitter object."""
        self.ps = perturbation_structure
        self.covariate_codes_merged = covariate_codes_merged
        self.unique_covariates = unique_covariates
        self.covariate_keys = covariate_keys
        self.delimiter = perturbation_combination_delimiter
        self.metadata = metadata

        self.n_cells = self.ps.n_cells
        self.n_unique_perts = self.ps.n_unique_perts

        # Control mask
        self.control_mask = np.zeros(self.n_cells, dtype=bool)
        self.control_mask[self.ps.control_indices] = True
        self.non_control_mask = ~self.control_mask

        # Precompute covariate index -> perturbation indices
        self.cov_to_pert_idxs = self._build_cov_pert_map()

        self.split_params = {}
        self.summary_dataframes = {}
        self.split_arrays = {}

    def _build_cov_pert_map(self) -> dict[int, np.ndarray]:
        """Build mapping: covariate idx -> perturbation indices present in that covariate."""
        cov_to_pert = {}
        for cov_idx in range(len(self.unique_covariates)):
            cov_mask = self.covariate_codes_merged == cov_idx
            pert_idxs = np.unique(self.ps.cell_to_idx[cov_mask])
            cov_to_pert[cov_idx] = pert_idxs
        return cov_to_pert

    @staticmethod
    def split_dataset(
        splitter_config: DictConfig,
        perturbation_structure: PerturbationStructure,
        covariate_codes_merged: np.ndarray,
        unique_covariates: np.ndarray,
        covariate_keys: list[str],
        perturbation_combination_delimiter: str,
        metadata=None,
    ):
        """Create train, validation, and test indices from a splitter configuration.

        Parameters
        ----------
        splitter_config
            Hydra configuration selecting a supported split task and its parameters.
        perturbation_structure
            Precomputed perturbation identities and control-cell indices.
        covariate_codes_merged
            Integer covariate code for each cell.
        unique_covariates
            Unique covariate combinations indexed by ``covariate_codes_merged``.
        covariate_keys
            Names of covariates represented by ``unique_covariates``.
        perturbation_combination_delimiter
            Delimiter used in multi-perturbation labels.
        metadata
            Optional categorical metadata used for readable summaries.

        Returns
        -------
        dict[str, np.ndarray]
            Cell indices keyed by ``"train"``, ``"val"``, and ``"test"``.

        Raises
        ------
        NotImplementedError
            If the configuration requests loading a split from ``split_path``.
        ValueError
            If ``splitter_config.task`` is unsupported.
        """
        if "split_path" in splitter_config:
            raise NotImplementedError("split_path loading not yet implemented")
        else:
            perturbation_datasplitter = PerturbationDataSplitter(
                perturbation_structure=perturbation_structure,
                covariate_codes_merged=covariate_codes_merged,
                unique_covariates=unique_covariates,
                covariate_keys=covariate_keys,
                perturbation_combination_delimiter=perturbation_combination_delimiter,
                metadata=metadata,
            )
            
            if splitter_config.task in ("transfer", "holdout_cell_types_partial"):
                split = perturbation_datasplitter.split_covariates(
                    seed=splitter_config.splitter_seed,
                    min_train_covariates=splitter_config.min_train_covariates,
                    max_heldout_covariates=splitter_config.max_heldout_covariates,
                    max_heldout_fraction_per_covariate=splitter_config.max_heldout_fraction_per_covariate,
                    train_control_fraction=splitter_config.train_control_fraction,
                    downsample_fraction=splitter_config.downsample_fraction,
                )
            elif splitter_config.task in ("combine", "holdout_combination_perturbations"):
                split = perturbation_datasplitter.split_combinations(
                    seed=splitter_config.splitter_seed,
                    max_heldout_fraction_per_covariate=splitter_config.max_heldout_fraction_per_covariate,
                    train_control_fraction=splitter_config.train_control_fraction,
                    downsample_fraction=splitter_config.downsample_fraction,
                )
            elif splitter_config.task in ("combine_inverse", "holdout_single_perturbations"):
                split = perturbation_datasplitter.split_combinations_inverse(
                    seed=splitter_config.splitter_seed,
                    max_heldout_fraction_per_covariate=splitter_config.max_heldout_fraction_per_covariate,
                    train_control_fraction=splitter_config.train_control_fraction,
                    downsample_fraction=splitter_config.downsample_fraction,
                )
            elif splitter_config.task in ("holdout_perturbations", "holdout_specific_perturbations"):
                split = perturbation_datasplitter.split_holdout_perturbations(
                    heldout_perturbations=list(splitter_config.heldout_perturbations),
                    seed=splitter_config.splitter_seed,
                    val_fraction=splitter_config.val_fraction,
                    train_control_fraction=splitter_config.train_control_fraction,
                    control_test_fraction=splitter_config.get("control_test_fraction"),
                    stratify_controls_by_covariate=bool(
                        splitter_config.get("stratify_controls_by_covariate", False)
                    ),
                )
            elif splitter_config.task in ("holdout_cell_types", "holdout_specific_cell_types"):
                split = perturbation_datasplitter.split_holdout_cell_types(
                    heldout_cell_types=list(splitter_config.heldout_cell_types),
                    seed=splitter_config.splitter_seed,
                    val_fraction=splitter_config.val_fraction,
                    train_control_fraction=splitter_config.train_control_fraction,
                )
            elif splitter_config.task == "random_stratified":
                split = perturbation_datasplitter.split_random_stratified(
                    seed=splitter_config.splitter_seed,
                    train_fraction=splitter_config.train_fraction,
                    val_fraction=splitter_config.val_fraction,
                    train_control_fraction=splitter_config.train_control_fraction,
                )
            elif splitter_config.task == "sciplex3_holdout_perturbation_disjoint":
                split = perturbation_datasplitter.split_sciplex3_holdout_perturbation_disjoint(
                    outer_test_perturbations=list(splitter_config.outer_test_perturbations),
                    inner_validation_perturbations=list(splitter_config.inner_validation_perturbations),
                    seed=splitter_config.splitter_seed,
                    train_control_fraction=splitter_config.train_control_fraction,
                    control_test_fraction=splitter_config.get("control_test_fraction"),
                    stratify_controls_by_covariate=bool(
                        splitter_config.get("stratify_controls_by_covariate", False)
                    ),
                )
            elif splitter_config.task == "sciplex3_partial_cell_type_holdout":
                split = perturbation_datasplitter.split_sciplex3_partial_cell_type_holdout(
                    target_cell_type=str(splitter_config.target_cell_type),
                    seed=splitter_config.splitter_seed,
                    target_test_fraction=splitter_config.target_test_fraction,
                    target_val_fraction=splitter_config.target_val_fraction,
                    other_train_fraction=splitter_config.other_train_fraction,
                    other_val_fraction=splitter_config.other_val_fraction,
                    train_control_fraction=splitter_config.train_control_fraction,
                )
            else:
                raise ValueError(
                    'splitter_config.task must be "holdout_cell_types_partial", "holdout_combination_perturbations", "holdout_single_perturbations", "holdout_specific_perturbations", "holdout_specific_cell_types", "random_stratified", "sciplex3_holdout_perturbation_disjoint", or "sciplex3_partial_cell_type_holdout"'
                )

        split_dict = {
            split_val: np.where(split == split_val)[0]
            for split_val in ["train", "val", "test"]
        }
        return split_dict

    def _assign_split(
        self,
        seed: int,
        train_perturbation_covariates: list[tuple[int, int]],
        heldout_perturbation_covariates: list[tuple[int, int]],
        split_key: str,
        test_fraction: float = 0.5,
    ):
        """Assign perturbation--covariate pairs to train, validation, or test.

        Held-out pairs occurring in only one covariate are retained in training.
        Remaining held-out pairs are stratified by covariate and divided between
        validation and test.

        Parameters
        ----------
        seed
            Random seed for the validation/test division.
        train_perturbation_covariates
            Perturbation and covariate-index pairs assigned to training.
        heldout_perturbation_covariates
            Candidate perturbation and covariate-index pairs for validation/test.
        split_key
            Key under which to store the created split.
        test_fraction
            Fraction of eligible held-out pairs assigned to test.

        Returns
        -------
        None
            Stores the resulting cell labels in ``self.split_arrays``.
        """
        covariate_counts = defaultdict(int)
        for _, covariates in heldout_perturbation_covariates:
            covariate_counts[covariates] += 1
        heldout_perturbation_covariates = [
            (perturbation, covariates)
            for perturbation, covariates in heldout_perturbation_covariates
            if covariate_counts[covariates] > 1
        ]
        
        if len(heldout_perturbation_covariates) > 0:
            validation_perturbation_covariates, test_perturbation_covariates = (
                train_test_split(
                    heldout_perturbation_covariates,
                    stratify=[
                        str(covariates) for _, covariates in heldout_perturbation_covariates
                    ],
                    test_size=test_fraction,
                    random_state=seed,
                )
            )
        else:
            validation_perturbation_covariates = []
            test_perturbation_covariates = []

        train_perturbation_covariates = set(train_perturbation_covariates)
        validation_perturbation_covariates = set(validation_perturbation_covariates)
        test_perturbation_covariates = set(test_perturbation_covariates)

        split_array = np.full(self.n_cells, "train", dtype=object)
        
        for cov_idx in range(len(self.unique_covariates)):
            cov_mask = self.covariate_codes_merged == cov_idx
            pert_indices = np.unique(self.ps.cell_to_idx[cov_mask])
            
            for pert_idx in pert_indices:
                if (pert_idx, cov_idx) in train_perturbation_covariates:
                    mask = cov_mask & (self.ps.cell_to_idx == pert_idx)
                    split_array[mask] = "train"
                elif (pert_idx, cov_idx) in validation_perturbation_covariates:
                    mask = cov_mask & (self.ps.cell_to_idx == pert_idx)
                    split_array[mask] = "val"
                elif (pert_idx, cov_idx) in test_perturbation_covariates:
                    mask = cov_mask & (self.ps.cell_to_idx == pert_idx)
                    split_array[mask] = "test"

        self.split_arrays[split_key] = split_array

    def _split_controls(
        self,
        seed: int,
        split_key: str,
        train_control_fraction: float,
        control_test_fraction: float | None = None,
        stratify_controls_by_covariate: bool = False,
    ):
        """Assign control cells to an existing split.

        Parameters
        ----------
        seed
            Random seed used to shuffle controls.
        split_key
            Key of an existing split in ``self.split_arrays`` to update.
        train_control_fraction
            Fraction of controls assigned to training.
        control_test_fraction
            Fraction of all controls assigned to test. If ``None``, the remaining
            controls are split equally between validation and test.
        stratify_controls_by_covariate
            If ``True``, apply the fractions separately within each covariate.

        Returns
        -------
        None
            Updates control-cell labels in ``self.split_arrays[split_key]``.

        Raises
        ------
        ValueError
            If fractions are outside ``[0, 1]`` or exceed one in total.
        """
        # None preserves the legacy equal split of non-training controls.
        if control_test_fraction is None:
            control_test_fraction = (1 - train_control_fraction) / 2
        if not 0 <= train_control_fraction <= 1 or not 0 <= control_test_fraction <= 1:
            raise ValueError("Control split fractions must be between 0 and 1.")
        if train_control_fraction + control_test_fraction > 1:
            raise ValueError("Control train and test fractions cannot exceed 1.")

        if stratify_controls_by_covariate:
            control_groups = [
                np.where(self.control_mask & (self.covariate_codes_merged == cov_idx))[0]
                for cov_idx in range(len(self.unique_covariates))
            ]
        else:
            control_groups = [np.copy(self.ps.control_indices)]

        rng = np.random.RandomState(seed)
        for ctrl_indices in control_groups:
            ctrl_indices = ctrl_indices[rng.permutation(len(ctrl_indices))]
            n_ctrl = len(ctrl_indices)
            # TODO: Warn or fail when fractions cannot allocate one control to each required split in a stratum.
            n_train = int(train_control_fraction * n_ctrl)
            n_test = int(control_test_fraction * n_ctrl)
            n_val = n_ctrl - n_train - n_test

            self.split_arrays[split_key][ctrl_indices[:n_train]] = "train"
            self.split_arrays[split_key][ctrl_indices[n_train:n_train + n_val]] = "val"
            self.split_arrays[split_key][ctrl_indices[n_train + n_val:]] = "test"

    def _summarize_split(self, split_key: str, use_names: bool = False) -> dict:
        """Count train, validation, and test cells within each covariate.

        Parameters
        ----------
        split_key
            Key of the split to summarize.
        use_names
            If ``True`` and metadata is available, use covariate labels instead
            of integer covariate codes as dictionary keys.

        Returns
        -------
        dict
            Per-covariate dictionaries containing ``train``, ``val``, and
            ``test`` cell counts.
        """
        split_array = self.split_arrays[split_key]
        summary = {}
        
        for cov_idx in range(len(self.unique_covariates)):
            cov_mask = self.covariate_codes_merged == cov_idx
            cov_split = split_array[cov_mask]
            
            train_count = int(np.sum(cov_split == "train"))
            val_count = int(np.sum(cov_split == "val"))
            test_count = int(np.sum(cov_split == "test"))
            
            if use_names and self.metadata is not None and len(self.covariate_keys) > 0:
                cov_code = self.unique_covariates[cov_idx]
                if len(self.covariate_keys) == 1:
                    cov_key = self.covariate_keys[0]
                    categories = self.metadata.categorical_categories[cov_key]
                    cov_code_scalar = int(cov_code[0]) if hasattr(cov_code, '__getitem__') else int(cov_code)
                    key = str(categories[cov_code_scalar])
                else:
                    parts = []
                    for i, cov_key in enumerate(self.covariate_keys):
                        categories = self.metadata.categorical_categories[cov_key]
                        cov_code_scalar = int(cov_code[i]) if hasattr(cov_code, '__getitem__') else int(cov_code)
                        parts.append(str(categories[cov_code_scalar]))
                    key = self.delimiter.join(parts)
            else:
                key = cov_idx
            
            summary[key] = {"train": train_count, "val": val_count, "test": test_count}
        
        return summary

    def split_covariates(
        self,
        print_split: bool = True,
        seed: int = 42,
        min_train_covariates: int = 1,
        max_heldout_covariates: int = 2,
        max_heldout_fraction_per_covariate: float = 0.3,
        max_heldout_perturbations_per_covariate: int = 200,
        train_control_fraction: float = 0.5,
        test_fraction: float = 0.5,
        downsample_fraction: float = 1.0,
    ):
        """Hold out perturbation--covariate pairs for transfer evaluation.

        Parameters
        ----------
        print_split
            Whether to print the per-covariate split summary.
        seed
            Random seed for perturbation selection and control assignment.
        min_train_covariates
            Minimum covariates in which each perturbation remains in training.
        max_heldout_covariates
            Maximum covariates eligible to be held out per perturbation.
        max_heldout_fraction_per_covariate
            Upper bound on the held-out perturbation fraction in each covariate.
        max_heldout_perturbations_per_covariate
            Absolute cap on held-out perturbations in each covariate.
        train_control_fraction
            Fraction of controls assigned to training.
        test_fraction
            Fraction of eligible held-out pairs assigned to test.
        downsample_fraction
            Optional fraction of perturbations considered during split creation.

        Returns
        -------
        np.ndarray
            One ``train``, ``val``, or ``test`` label per cell.
        """
        split_key = f"transfer_split_seed{seed}"
        self.split_params[split_key] = {
            "min_train_covariates": min_train_covariates,
            "max_heldout_covariates": max_heldout_covariates,
            "max_heldout_fraction_per_cov": max_heldout_fraction_per_covariate,
            "train_control_fraction": train_control_fraction,
        }

        max_heldout_dict = {}
        for cov_idx in range(len(self.unique_covariates)):
            pert_idxs = self.cov_to_pert_idxs[cov_idx]
            non_control_idxs = [p for p in pert_idxs if p != self.ps.control_idx]
            n_non_control = len(non_control_idxs)
            max_heldout_dict[cov_idx] = min(
                max_heldout_fraction_per_covariate * n_non_control,
                max_heldout_perturbations_per_covariate,
            )

        perturbation_covariates_dict = {}
        for pert_idx in range(self.n_unique_perts):
            if pert_idx == self.ps.control_idx:
                continue
            pert_covs = []
            for cov_idx in range(len(self.unique_covariates)):
                if pert_idx in self.cov_to_pert_idxs[cov_idx]:
                    pert_covs.append(cov_idx)
            perturbation_covariates_dict[pert_idx] = pert_covs

        perturbation_covariates_dict = dict(
            sorted(
                perturbation_covariates_dict.items(),
                key=lambda item: len(item[1]),
                reverse=True,
            )
        )

        if downsample_fraction < 1.0:
            random.seed(seed)
            perts_to_sample = list(perturbation_covariates_dict.keys())
            n_sample = max(1, int(downsample_fraction * len(perts_to_sample)))
            perturbations_keep = random.sample(perts_to_sample, n_sample)
            perturbation_covariates_dict = {
                k: v for k, v in perturbation_covariates_dict.items() if k in perturbations_keep
            }

        rng = np.random.RandomState(seed)
        seed_list = [rng.randint(100000) for i in range(len(perturbation_covariates_dict))]

        num_heldout_dict = defaultdict(int)

        train_perturbation_covariates = []
        heldout_perturbation_covariates = []
        
        for i, (pert_idx, covariate_list) in enumerate(perturbation_covariates_dict.items()):
            num_covariates = len(covariate_list)
            sampled_covariates = []
            
            if num_covariates > min_train_covariates:
                covariate_pool = [
                    cov for cov in covariate_list
                    if num_heldout_dict[cov] < max_heldout_dict[cov]
                ]

                if len(covariate_pool) > 0:
                    random.seed(seed_list[i])
                    num_sample_range = (
                        1,
                        max(1, len(covariate_pool) - len(self.unique_covariates) + max_heldout_covariates),
                    )
                    num_sample = random.randint(num_sample_range[0], min(num_sample_range[1], len(covariate_pool)))
                    sampled_covariates = random.sample(covariate_pool, num_sample)

                    for cov in sampled_covariates:
                        num_heldout_dict[cov] += 1

                    heldout_perturbation_covariates.extend(
                        [(pert_idx, cov) for cov in sampled_covariates]
                    )

            train_perturbation_covariates.extend(
                [(pert_idx, cov) for cov in covariate_list if cov not in sampled_covariates]
            )

        self._assign_split(
            seed,
            train_perturbation_covariates,
            heldout_perturbation_covariates,
            split_key,
            test_fraction=test_fraction,
        )

        self._split_controls(seed, split_key, train_control_fraction)

        split_summary = self._summarize_split(split_key, use_names=True)
        self.summary_dataframes[split_key] = split_summary
        if print_split:
            print("Split summary:")
            items = list(split_summary.items())
            max_display = 3
            for i, (key, counts) in enumerate(items):
                if i < max_display:
                    print(f"  {key}: train={counts['train']}, val={counts['val']}, test={counts['test']}")
                elif i == max_display:
                    print(f"  ... ({len(items) - max_display} more)")
                    break

        return self.split_arrays[split_key]

    def split_combinations(
        self,
        print_split: bool = True,
        seed: int = 54,
        max_heldout_fraction_per_covariate: float = 0.3,
        max_heldout_perturbations_per_covariate: int = 200,
        train_control_fraction: float = 0.5,
        test_fraction: float = 0.5,
        downsample_fraction: float = 1.0,
    ):
        """Hold out perturbation combinations while retaining single perturbations.

        Parameters
        ----------
        print_split
            Whether to print the split summary.
        seed
            Random seed for sampling and control assignment.
        max_heldout_fraction_per_covariate
            Maximum fraction of combinations held out within each covariate.
        max_heldout_perturbations_per_covariate
            Absolute cap on held-out combinations per covariate.
        train_control_fraction
            Fraction of controls assigned to training.
        test_fraction
            Fraction of eligible held-out pairs assigned to test.
        downsample_fraction
            Optional fraction of combinations considered during split creation.

        Returns
        -------
        np.ndarray
            One ``train``, ``val``, or ``test`` label per cell.
        """
        split_key = f"combo_split_seed{seed}"
        self.split_params[split_key] = {
            "max_heldout_fraction_per_cov": max_heldout_fraction_per_covariate,
            "train_control_fraction": train_control_fraction,
        }

        sampled_perturbations = None
        if downsample_fraction < 1.0:
            unique_combos = np.where(self.ps.is_combination)[0]
            n_sample = max(1, int(downsample_fraction * len(unique_combos)))
            random.seed(seed)
            sampled_perturbations = set(random.sample(list(unique_combos), n_sample))

        train_perturbation_covariates = []
        heldout_perturbation_covariates = []
        
        for cov_idx in range(len(self.unique_covariates)):
            pert_idxs = self.cov_to_pert_idxs[cov_idx]
            
            if sampled_perturbations is not None:
                cov_perturbations = [p for p in pert_idxs if p in sampled_perturbations]
            else:
                cov_perturbations = list(pert_idxs)

            random.seed(seed)
            combo_perturbations = [p for p in cov_perturbations if self.ps.is_combination[p]]
            
            n_heldout = min(
                int(max_heldout_fraction_per_covariate * len(combo_perturbations)),
                max_heldout_perturbations_per_covariate,
            )
            
            if len(combo_perturbations) > 0 and n_heldout > 0:
                heldout_combos = random.sample(
                    combo_perturbations, min(n_heldout, len(combo_perturbations))
                )
            else:
                heldout_combos = []

            heldout_perturbation_covariates.extend(
                [(p, cov_idx) for p in heldout_combos]
            )
            train_perturbation_covariates.extend(
                [(p, cov_idx) for p in cov_perturbations if p not in heldout_combos]
            )

        self._assign_split(
            seed,
            train_perturbation_covariates,
            heldout_perturbation_covariates,
            split_key,
            test_fraction=test_fraction,
        )
        self._split_controls(seed, split_key, train_control_fraction)

        split_summary = self._summarize_split(split_key)
        self.summary_dataframes[split_key] = split_summary
        if print_split:
            print(split_summary)

        return self.split_arrays[split_key]

    def split_combinations_inverse(
        self,
        print_split: bool = True,
        seed: int = 54,
        max_heldout_fraction_per_covariate: float = 0.3,
        max_heldout_perturbations_per_covariate: int = 200,
        train_control_fraction: float = 0.5,
        test_fraction: float = 0.5,
        downsample_fraction: float = 1.0,
    ):
        """Hold out single perturbations without separating their combinations.

        Parameters
        ----------
        print_split
            Whether to print the split summary.
        seed
            Random seed for sampling and control assignment.
        max_heldout_fraction_per_covariate
            Maximum fraction of single perturbations held out per covariate.
        max_heldout_perturbations_per_covariate
            Absolute cap on held-out single perturbations per covariate.
        train_control_fraction
            Fraction of controls assigned to training.
        test_fraction
            Fraction of eligible held-out pairs assigned to test.
        downsample_fraction
            Optional fraction of perturbations considered during split creation.

        Returns
        -------
        np.ndarray
            One ``train``, ``val``, or ``test`` label per cell.
        """
        split_key = f"inverse_combo_split_seed{seed}"
        self.split_params[split_key] = {
            "max_heldout_fraction_per_cov": max_heldout_fraction_per_covariate,
            "train_control_fraction": train_control_fraction,
        }

        sampled_perturbations = None
        if downsample_fraction < 1.0:
            non_combos = np.where(~self.ps.is_combination)[0]
            n_sample = max(1, int(downsample_fraction * len(non_combos)))
            random.seed(seed)
            sampled_perturbations = set(random.sample(list(non_combos), n_sample))

        train_perturbation_covariates = []
        heldout_perturbation_covariates = []
        
        for cov_idx in range(len(self.unique_covariates)):
            pert_idxs = self.cov_to_pert_idxs[cov_idx]
            
            if sampled_perturbations is not None:
                cov_perturbations = [p for p in pert_idxs if p in sampled_perturbations]
            else:
                cov_perturbations = list(pert_idxs)

            combo_to_single = {}
            single_to_combo = defaultdict(list)
            
            for p in cov_perturbations:
                if self.ps.is_combination[p]:
                    components = self.ps.component_matrix[p, :self.ps.n_components_per_pert[p]]
                    combo_to_single[p] = components
                    for comp in components:
                        single_to_combo[comp].append(p)

            single_perturbations = [p for p in cov_perturbations if not self.ps.is_combination[p]]
            
            if len(single_perturbations) > 0:
                random.seed(seed)
                single_pool = list(single_perturbations)
                random.shuffle(single_pool)
            else:
                single_pool = []

            n_heldout = min(
                int(max_heldout_fraction_per_covariate * len(single_perturbations)),
                max_heldout_perturbations_per_covariate,
            )
            
            heldout = []
            while len(heldout) < n_heldout and len(single_pool) > 0:
                p = single_pool.pop()
                heldout.append(p)
                
                for combo in single_to_combo.get(p, []):
                    if combo in combo_to_single:
                        for comp in combo_to_single[combo]:
                            single_pool = [s for s in single_pool if s != comp]

            heldout_perturbation_covariates.extend(
                [(p, cov_idx) for p in heldout]
            )
            train_perturbation_covariates.extend(
                [(p, cov_idx) for p in cov_perturbations if p not in heldout]
            )

        self._assign_split(
            seed,
            train_perturbation_covariates,
            heldout_perturbation_covariates,
            split_key,
            test_fraction=test_fraction,
        )
        self._split_controls(seed, split_key, train_control_fraction)

        split_summary = self._summarize_split(split_key)
        self.summary_dataframes[split_key] = split_summary
        if print_split:
            print(split_summary)

        return self.split_arrays[split_key]

    def split_holdout_perturbations(
        self,
        heldout_perturbations: list[str],
        print_split: bool = True,
        seed: int = 42,
        val_fraction: float = 0.1,
        train_control_fraction: float = 0.8,
        control_test_fraction: float | None = None,
        stratify_controls_by_covariate: bool = False,
    ):
        """Split selected perturbations into test and remaining cells into train/validation.

        Parameters
        ----------
        heldout_perturbations
            Perturbations assigned to the test split.
        print_split
            Whether to print the split summary.
        seed
            Random seed used for validation and control-cell assignment.
        val_fraction
            Fraction of eligible non-control cells assigned to validation.
        train_control_fraction
            Fraction of control cells assigned to training.
        control_test_fraction
            Optional fraction of all control cells assigned to test.
        stratify_controls_by_covariate
            Whether to split controls independently by covariate.

        Returns
        -------
        np.ndarray
            Split label for every cell.
        """
        split_key = f"heldout_perts_seed{seed}"
        self.split_params[split_key] = {
            "heldout_perturbations": heldout_perturbations,
            "val_fraction": val_fraction,
            "train_control_fraction": train_control_fraction
        }

        split_array = np.full(self.n_cells, "train", dtype=object)
        
        name_to_idx = {name: idx for idx, name in enumerate(self.ps.idx_to_category)}
        heldout_idxs = set()
        for name in heldout_perturbations:
            if name in name_to_idx:
                heldout_idxs.add(name_to_idx[name])

        is_heldout = np.isin(self.ps.cell_to_idx, list(heldout_idxs))
        split_array[is_heldout & self.non_control_mask] = "test"

        candidate_mask = (~is_heldout) & self.non_control_mask
        candidate_idx = np.where(candidate_mask)[0]

        if len(candidate_idx) > 0 and val_fraction > 0:
            # Keep sparse treated conditions train-only instead of dropping every
            # stratum to an unstratified fallback.
            strata = np.column_stack(
                (
                    self.covariate_codes_merged[candidate_mask],
                    self.ps.cell_to_idx[candidate_mask],
                )
            )
            _, strata = np.unique(strata, axis=0, return_inverse=True)
            rng = np.random.default_rng(seed)
            for stratum in np.unique(strata):
                stratum_idx = candidate_idx[strata == stratum]
                if len(stratum_idx) < 10:
                    continue
                n_val = max(1, int(round(len(stratum_idx) * val_fraction)))
                n_val = min(n_val, len(stratum_idx) - 1)
                val_idx = rng.permutation(stratum_idx)[:n_val]
                split_array[val_idx] = "val"

        self.split_arrays[split_key] = split_array
        self._split_controls(
            seed,
            split_key,
            train_control_fraction,
            control_test_fraction=control_test_fraction,
            stratify_controls_by_covariate=stratify_controls_by_covariate,
        )

        split_summary = self._summarize_split(split_key)
        self.summary_dataframes[split_key] = split_summary
        if print_split:
            print("Split summary:")
            print(split_summary)

        return split_array

    def split_sciplex3_holdout_perturbation_disjoint(
        self,
        outer_test_perturbations: list[str],
        inner_validation_perturbations: list[str],
        print_split: bool = True,
        seed: int = 42,
        train_control_fraction: float = 0.8,
        control_test_fraction: float = 0.0,
        stratify_controls_by_covariate: bool = True,
    ):
        """Split SciPlex3 perturbations into disjoint train, validation, and test sets.

        Parameters
        ----------
        outer_test_perturbations
            Perturbations assigned to the test split.
        inner_validation_perturbations
            Perturbations assigned to the validation split.
        print_split
            Whether to print the split summary.
        seed
            Random seed used for control-cell assignment.
        train_control_fraction
            Fraction of control cells assigned to training.
        control_test_fraction
            Fraction of all control cells assigned to test.
        stratify_controls_by_covariate
            Whether to split controls independently by covariate.

        Returns
        -------
        np.ndarray
            Split label for every cell.

        Raises
        ------
        ValueError
            If a requested perturbation is unknown or appears in both holdout sets.
        """
        split_key = f"sciplex3_holdout_perturbation_disjoint_seed{seed}"
        name_to_idx = {name: idx for idx, name in enumerate(self.ps.idx_to_category)}
        unknown_outer = set(outer_test_perturbations) - name_to_idx.keys()
        unknown_inner = set(inner_validation_perturbations) - name_to_idx.keys()
        if unknown_outer:
            raise ValueError(
                f"Unknown outer test perturbations: {', '.join(sorted(unknown_outer))}"
            )
        if unknown_inner:
            raise ValueError(
                f"Unknown inner validation perturbations: {', '.join(sorted(unknown_inner))}"
            )
        overlap = set(outer_test_perturbations) & set(inner_validation_perturbations)
        if overlap:
            raise ValueError(
                f"Outer test and inner validation perturbations overlap: {', '.join(sorted(overlap))}"
            )

        split_array = np.full(self.n_cells, "train", dtype=object)
        split_array[np.isin(self.ps.cell_to_idx, [name_to_idx[name] for name in outer_test_perturbations]) & self.non_control_mask] = "test"
        split_array[np.isin(self.ps.cell_to_idx, [name_to_idx[name] for name in inner_validation_perturbations]) & self.non_control_mask] = "val"
        self.split_arrays[split_key] = split_array
        self._split_controls(
            seed,
            split_key,
            train_control_fraction,
            control_test_fraction=control_test_fraction,
            stratify_controls_by_covariate=stratify_controls_by_covariate,
        )
        self.summary_dataframes[split_key] = self._summarize_split(split_key)
        if print_split:
            print("Split summary:")
            print(self.summary_dataframes[split_key])
        return split_array

    def split_sciplex3_partial_cell_type_holdout(
        self,
        target_cell_type: str = "A549",
        print_split: bool = True,
        seed: int = 42,
        target_test_fraction: float = 0.1,
        target_val_fraction: float = 1 / 9,
        other_train_fraction: float = 0.8,
        other_val_fraction: float = 0.1,
        train_control_fraction: float = 0.8,
    ):
        """Create the SciPlex3 partial cellular-context-transfer benchmark.

        Perturbed cells from ``target_cell_type`` are randomly divided into a
        held-out test fraction and train/validation cells.  Perturbed cells from
        every other cell type are split stratified by their
        ``cell_type × perturbation`` profile.  Controls are allocated separately.

        ``target_val_fraction`` is relative to the target cells left after the
        target test split.  The default of ``1 / 9`` therefore yields overall
        target proportions of 80% train, 10% validation, and 10% test.
        """
        if "cell_type" not in self.covariate_keys:
            raise ValueError(
                "sciplex3_partial_cell_type_holdout requires a 'cell_type' covariate."
            )
        if self.metadata is None or "cell_type" not in self.metadata.categorical_categories:
            raise ValueError(
                "sciplex3_partial_cell_type_holdout requires metadata categories for 'cell_type'."
            )
        if not 0 < target_test_fraction < 1:
            raise ValueError("target_test_fraction must be between 0 and 1.")
        if not 0 <= target_val_fraction < 1:
            raise ValueError("target_val_fraction must be in [0, 1).")
        other_test_fraction = 1.0 - other_train_fraction - other_val_fraction
        if min(other_train_fraction, other_val_fraction, other_test_fraction) < 0:
            raise ValueError("Other-cell-type split fractions must be non-negative and sum to at most 1.")
        if other_test_fraction <= 0:
            raise ValueError("Other-cell-type test fraction must be positive.")

        cell_type_position = self.covariate_keys.index("cell_type")
        cell_type_categories = self.metadata.categorical_categories["cell_type"]
        matching_codes = np.flatnonzero(
            np.asarray([str(category) for category in cell_type_categories]) == target_cell_type
        )
        if len(matching_codes) == 0:
            available = ", ".join(map(str, cell_type_categories))
            raise ValueError(
                f"Unknown target cell type '{target_cell_type}'. Available cell types: {available}"
            )

        target_covariate_codes = np.flatnonzero(
            self.unique_covariates[:, cell_type_position] == matching_codes[0]
        )
        target_mask = np.isin(self.covariate_codes_merged, target_covariate_codes)
        target_perturbed_idx = np.where(target_mask & self.non_control_mask)[0]
        other_perturbed_idx = np.where(~target_mask & self.non_control_mask)[0]
        if len(target_perturbed_idx) < 2:
            raise ValueError(
                f"Target cell type '{target_cell_type}' must contain at least two perturbed cells."
            )

        split_key = f"sciplex3_partial_cell_type_holdout_{target_cell_type}_seed{seed}"
        self.split_params[split_key] = {
            "target_cell_type": target_cell_type,
            "target_test_fraction": target_test_fraction,
            "target_val_fraction": target_val_fraction,
            "other_train_fraction": other_train_fraction,
            "other_val_fraction": other_val_fraction,
            "train_control_fraction": train_control_fraction,
        }
        split_array = np.full(self.n_cells, "train", dtype=object)

        target_remaining_idx, target_test_idx = train_test_split(
            target_perturbed_idx,
            test_size=target_test_fraction,
            random_state=seed,
            shuffle=True,
        )
        if target_val_fraction > 0 and len(target_remaining_idx) >= 2:
            _, target_val_idx = train_test_split(
                target_remaining_idx,
                test_size=target_val_fraction,
                random_state=seed,
                shuffle=True,
            )
            split_array[target_val_idx] = "val"
        split_array[target_test_idx] = "test"

        if len(other_perturbed_idx) > 0:
            other_strata = np.column_stack(
                (
                    self.covariate_codes_merged[other_perturbed_idx],
                    self.ps.cell_to_idx[other_perturbed_idx],
                )
            )
            _, other_strata = np.unique(other_strata, axis=0, return_inverse=True)
            other_remaining_idx, other_test_idx, other_remaining_strata, _ = train_test_split(
                other_perturbed_idx,
                other_strata,
                test_size=other_test_fraction,
                random_state=seed,
                stratify=other_strata,
            )
            relative_val_fraction = other_val_fraction / (other_train_fraction + other_val_fraction)
            _, other_val_idx, _, _ = train_test_split(
                other_remaining_idx,
                other_remaining_strata,
                test_size=relative_val_fraction,
                random_state=seed,
                stratify=other_remaining_strata,
            )
            split_array[other_val_idx] = "val"
            split_array[other_test_idx] = "test"

        self.split_arrays[split_key] = split_array
        self._split_controls(seed, split_key, train_control_fraction)
        self.summary_dataframes[split_key] = self._summarize_split(split_key, use_names=True)
        if print_split:
            print("Split summary:")
            print(self.summary_dataframes[split_key])
        return split_array

    def split_holdout_cell_types(
        self,
        heldout_cell_types: list[str],
        print_split: bool = True,
        seed: int = 42,
        val_fraction: float = 0.1,
        train_control_fraction: float = 0.8,
    ):
        """Split selected cell types into test and remaining cells into train/validation.

        Parameters
        ----------
        heldout_cell_types
            Cell types assigned to the test split.
        print_split
            Whether to print the split summary.
        seed
            Random seed used for validation and control-cell assignment.
        val_fraction
            Fraction of eligible cells assigned to validation.
        train_control_fraction
            Fraction of control cells assigned to training.

        Returns
        -------
        np.ndarray
            Split label for every cell.

        Raises
        ------
        AssertionError
            If more than one covariate key is configured.
        """
        assert len(self.covariate_keys) == 1, (
            "split_holdout_cell_types assumes exactly one covariate key (cell_type)"
        )

        cell_type_key = self.covariate_keys[0]

        split_key = f"heldout_cell_types_seed{seed}"
        self.split_params[split_key] = {
            "heldout_cell_types": heldout_cell_types,
            "val_fraction": val_fraction,
            "train_control_fraction": train_control_fraction,
        }

        split_array = np.full(self.n_cells, "train", dtype=object)
        
        if cell_type_key in self.ps.idx_to_category.dtype.names:
            cell_type_categories = self.ps.idx_to_category[cell_type_key]
        else:
            cell_type_categories = None
            
        if cell_type_categories is not None:
            name_to_idx = {str(name): idx for idx, name in enumerate(cell_type_categories)}
            heldout_idxs = set()
            for name in heldout_cell_types:
                if name in name_to_idx:
                    heldout_idxs.add(name_to_idx[name])
            
            is_heldout = np.isin(self.covariate_codes_merged, list(heldout_idxs))
        else:
            is_heldout = np.zeros(self.n_cells, dtype=bool)
        
        split_array[is_heldout] = "test"

        candidate_mask = ~is_heldout
        candidate_idx = np.where(candidate_mask)[0]

        if len(candidate_idx) > 0 and val_fraction > 0:
            strat = self.covariate_codes_merged[candidate_mask]
            try:
                train_idx, val_idx = train_test_split(
                    candidate_idx,
                    test_size=val_fraction,
                    random_state=seed,
                    stratify=strat,
                )
            except ValueError:
                train_idx, val_idx = train_test_split(
                    candidate_idx,
                    test_size=val_fraction,
                    random_state=seed,
                    stratify=None,
                )

            split_array[val_idx] = "val"
            split_array[train_idx] = "train"

        self._split_controls(seed, split_key, train_control_fraction)

        split_summary = self._summarize_split(split_key)
        self.summary_dataframes[split_key] = split_summary

        if print_split:
            print("Split summary:")
            print(split_summary)

        self.split_arrays[split_key] = split_array
        return split_array

    def split_random_stratified(
        self,
        print_split: bool = True,
        seed: int = 42,
        train_fraction: float = 0.8,
        val_fraction: float = 0.1,
        train_control_fraction: float = 0.8,
    ):
        """Randomly split non-control cells by covariate strata.

        Parameters
        ----------
        print_split
            Whether to print the split summary.
        seed
            Random seed used for splitting.
        train_fraction
            Fraction of non-control cells assigned to training.
        val_fraction
            Fraction of non-control cells assigned to validation.
        train_control_fraction
            Fraction of control cells assigned to training.

        Returns
        -------
        np.ndarray
            Split label for every cell.

        Raises
        ------
        AssertionError
            If the implied test fraction is not positive.
        """
        test_fraction = 1.0 - train_fraction - val_fraction
        assert test_fraction > 0, "test_fraction must be positive"

        split_key = f"random_stratified_seed{seed}"
        self.split_params[split_key] = {
            "train_fraction": train_fraction,
            "val_fraction": val_fraction,
            "train_control_fraction": train_control_fraction,
        }

        split_array = np.full(self.n_cells, "train", dtype=object)

        non_control_idx = np.where(self.non_control_mask)[0]

        if len(non_control_idx) > 0:
            strat = self.covariate_codes_merged[self.non_control_mask]
            
            remaining_idx, test_idx, remaining_strat, _ = train_test_split(
                non_control_idx,
                strat,
                test_size=test_fraction,
                random_state=seed,
                stratify=strat,
            )

            relative_val_fraction = val_fraction / (train_fraction + val_fraction)

            if len(remaining_idx) > 0 and relative_val_fraction > 0:
                train_idx, val_idx, _, _ = train_test_split(
                    remaining_idx,
                    remaining_strat,
                    test_size=relative_val_fraction,
                    random_state=seed,
                    stratify=remaining_strat,
                )
            else:
                train_idx = remaining_idx
                val_idx = np.array([], dtype=int)

            split_array[val_idx] = "val"
            split_array[test_idx] = "test"
        else:
            pass
        
        self.split_arrays[split_key] = split_array
        self._split_controls(seed, split_key, train_control_fraction)

        split_summary = self._summarize_split(split_key, use_names=True)
        self.summary_dataframes[split_key] = split_summary

        if print_split:
            print("Split summary:")
            items = list(split_summary.items())
            max_display = 3
            for i, (key, counts) in enumerate(items):
                if i < max_display:
                    print(f"  {key}: train={counts['train']}, val={counts['val']}, test={counts['test']}")
                elif i == max_display:
                    print(f"  ... ({len(items) - max_display} more)")
                    break

        self.split_arrays[split_key] = split_array
        return split_array
