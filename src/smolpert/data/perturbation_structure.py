"""Precomputed perturbation structure for efficient data splitting."""

from dataclasses import dataclass
import numpy as np


@dataclass
class PerturbationStructure:
    """Precomputed numpy-based perturbation structure.

    A comprehensive data structure containing all perturbation-related
    information precomputed from AnnData metadata for efficient splitting
    operations. All arrays are indexed by perturbation index (0 to n_unique_perts-1),
    not by raw perturbation codes.

    Attributes
    ----------
    pert_codes : np.ndarray
        `(n_cells,)` array of raw perturbation codes per cell.
    cell_to_idx : np.ndarray
        `(n_cells,)` array mapping each cell to a perturbation index.
    unique_codes : np.ndarray
        `(n_unique_perts,)` sorted array of unique raw codes.
    pert_code_to_idx : dict[int, int]
        Mapping from raw perturbation code to perturbation index.
    idx_to_category : np.ndarray
        `(n_unique_perts,)` perturbation name strings.
    perts_to_cells : dict[int, np.ndarray]
        Mapping from perturbation index to cell indices.
    is_combination : np.ndarray
        `(n_unique_perts,)` boolean array indicating which perturbations
        are combinations of multiple components.
    component_matrix : np.ndarray
        `(n_unique_perts, max_components)` component indices for each
        perturbation. Non-combination perturbations have only the first
        column filled.
    n_components_per_pert : np.ndarray
        `(n_unique_perts,)` number of components per perturbation.
    control_idx : int
        Index of control perturbation in the unique perturbation set.
    control_indices : np.ndarray
        `(n_controls,)` cell indices for control perturbation.
    perts_to_n_cells : np.ndarray
        `(n_unique_perts,)` cell count per perturbation.
    n_cells : int
        Total number of cells.
    n_unique_perts : int
        Number of unique perturbations.

    Notes
    -----
    The index scheme uses:
    - ``idx``: index into unique_codes (0 to n_unique_perts-1)
    - ``code``: raw perturbation code from AnnData (may be non-contiguous)

    All internal arrays are indexed by idx, NOT by raw code.
    """

    # Core data
    pert_codes: np.ndarray  # (n_cells,) int32 - raw perturbation code per cell
    cell_to_idx: np.ndarray  # (n_cells,) int32 - perturbation idx per cell

    # Index mappings
    unique_codes: np.ndarray  # (n_unique_perts,) int32 - sorted unique raw codes
    pert_code_to_idx: dict[int, int]  # raw code -> idx mapping
    idx_to_category: np.ndarray  # (n_unique_perts,) str - perturbation names

    # Cell groupings - key is idx!
    perts_to_cells: dict[int, np.ndarray]  # pert_idx -> cell indices

    # Combination data
    is_combination: np.ndarray  # (n_unique_perts,) bool
    component_matrix: np.ndarray  # (n_unique_perts, max_components) idx
    n_components_per_pert: np.ndarray  # (n_unique_perts,) int32

    # Control
    control_idx: int  # idx of control perturbation
    control_indices: np.ndarray  # (n_controls,) cell indices

    # Counts
    perts_to_n_cells: np.ndarray  # (n_unique_perts,) int32

    n_cells: int
    n_unique_perts: int


def build_perturbation_structure(
    metadata,
    perturbation_key: str,
    control_value: str,
    combination_delimiter: str = "+"
) -> PerturbationStructure:
    """Build precomputed perturbation structure from AnnData metadata.

    Extracts all perturbation-related information from cached metadata
    and precomputes structures for efficient splitting operations.
    Validates input data and ensures consistency of all mappings.

    Parameters
    ----------
    metadata : AnnDataMetadata
        Cached metadata from AnnData object.
    perturbation_key : str
        Column name containing perturbation identities.
    control_value : str
        Category value representing control perturbation.
    combination_delimiter : str, default="+"
        Delimiter separating perturbation components in combination
        perturbations (e.g., "A+B" for combination of A and B).

    Returns
    -------
    PerturbationStructure
        Precomputed structure containing all perturbation data.

    Raises
    ------
    KeyError
        If perturbation_key not found in metadata categorical columns.
    ValueError
        If negative perturbation codes found (indicating missing categories)
        or if control_value not found in perturbation categories.
    """
    from smolpert.data.cache import AnnDataMetadata

    # Validation: perturbation_key exists
    if perturbation_key not in metadata.categorical_codes:
        raise KeyError(
            f"'{perturbation_key}' not in cache. Available: {list(metadata.categorical_codes.keys())}"
        )

    pert_codes = metadata.categorical_codes[perturbation_key]
    pert_categories = metadata.categorical_categories[perturbation_key]
    n_cats = len(pert_categories)

    # Validation: no -1 codes
    if np.any(pert_codes < 0):
        raise ValueError("Found -1 codes in perturbation column (missing categories)")

    # Validation: codes within bounds
    if pert_codes.max() >= n_cats:
        raise ValueError(f"Max perturbation code {pert_codes.max()} exceeds category count {n_cats}")

    # Step 1: Unique codes (sorted)
    unique_codes = np.unique(pert_codes)
    n_unique = len(unique_codes)

    # Step 2: Build code -> idx mapping
    pert_code_to_idx = {int(code): i for i, code in enumerate(unique_codes)}

    # Step 3: Vectorized cell_to_idx construction
    mapping_array = np.full(n_cats, -1, dtype=np.int32)
    for code, idx in pert_code_to_idx.items():
        mapping_array[code] = idx
    cell_to_idx = mapping_array[pert_codes]

    # Validation: cell_to_idx mapping correctness
    assert cell_to_idx.min() >= 0, "cell_to_idx has negative values"
    assert cell_to_idx.max() < n_unique, "cell_to_idx exceeds n_unique"

    # Step 4: Category names for each unique perturbation
    idx_to_category = pert_categories[unique_codes]

    # Step 5: Validate control_value using category map
    category_to_code = {str(cat): i for i, cat in enumerate(pert_categories)}
    if control_value not in category_to_code:
        raise KeyError(f"'{control_value}' not in categories: {list(pert_categories)}")
    control_code = category_to_code[control_value]
    control_idx = pert_code_to_idx[int(control_code)]

    # Step 6: Build perts_to_cells efficiently using sorted boundaries
    sorter = np.argsort(cell_to_idx)
    sorted_idx = cell_to_idx[sorter]
    change_points = np.flatnonzero(np.diff(sorted_idx)) + 1
    groups = np.split(sorter, change_points)
    group_ids = sorted_idx[np.r_[0, change_points]]

    # CRITICAL: Initialize all keys, not just ones that appear
    perts_to_cells = {i: np.array([], dtype=np.int32) for i in range(n_unique)}
    for gid, grp in zip(group_ids, groups):
        perts_to_cells[int(gid)] = grp

    # Validation: ensure all keys exist
    assert len(perts_to_cells) == n_unique, "perts_to_cells missing keys"

    # Step 7: Precompute counts
    perts_to_n_cells = np.array(
        [len(perts_to_cells[i]) for i in range(n_unique)],
        dtype=np.int32
    )

    # Step 8: Precompute combinations
    max_components = 1
    for cat in pert_categories:
        if combination_delimiter in str(cat):
            n_combos = len(str(cat).split(combination_delimiter))
            max_components = max(max_components, n_combos)

    is_combination = np.zeros(n_unique, dtype=bool)
    component_matrix = np.full((n_unique, max_components), -1, dtype=np.int32)
    n_components_per_pert = np.ones(n_unique, dtype=np.int32)

    # Validation set for components
    unique_codes_set = set(unique_codes)

    for i, code in enumerate(unique_codes):
        cat = str(pert_categories[code])
        if combination_delimiter in cat:
            is_combination[i] = True
            components = cat.split(combination_delimiter)
            n_components_per_pert[i] = len(components)

            for j, comp in enumerate(components):
                if comp not in category_to_code:
                    raise ValueError(f"Component '{comp}' not in perturbation categories")
                comp_code = category_to_code[comp]
                if comp_code not in pert_code_to_idx:
                    raise ValueError(f"Component '{comp}' has code {comp_code} not in unique_codes")
                component_matrix[i, j] = pert_code_to_idx[comp_code]
        else:
            component_matrix[i, 0] = i
            n_components_per_pert[i] = 1

    # Validation: component matrix invariants
    assert np.all(
        (component_matrix == -1) |
        ((component_matrix >= 0) & (component_matrix < n_unique))
    ), "component_matrix contains invalid indices"

    # Step 9: Precompute control indices
    control_indices = perts_to_cells[control_idx]

    return PerturbationStructure(
        pert_codes=pert_codes,
        cell_to_idx=cell_to_idx,
        unique_codes=unique_codes,
        pert_code_to_idx=pert_code_to_idx,
        idx_to_category=idx_to_category,
        perts_to_cells=perts_to_cells,
        is_combination=is_combination,
        component_matrix=component_matrix,
        n_components_per_pert=n_components_per_pert,
        control_idx=control_idx,
        control_indices=control_indices,
        perts_to_n_cells=perts_to_n_cells,
        n_cells=len(pert_codes),
        n_unique_perts=n_unique,
    )
