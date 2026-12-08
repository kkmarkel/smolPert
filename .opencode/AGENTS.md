# AGENTS.md - smolPert Development Guide

This file provides guidelines for agents working with the smolPert codebase.

## Project Overview

smolPert is a framework for training, evaluating, and applying models that generate single-cell RNA-seq data in response to chemical perturbations. It uses PyTorch Lightning for training and Hydra for configuration management.

## Build/Install Commands

```bash
# Create conda environment
mamba env create -f smolpert.yml
mamba activate smolpert

# Install package in editable mode
pip3 install -e .

# Install SELFormer embeddings support (optional)
mamba install selfies
```

## Running Commands

```bash
# Training
train <config-options>
# Example: train experiment=train_biolord_sciplex3

# Prediction
predict <config-options>
# Example: predict experiment=predict_biolord_sciplex3
```

## Model Parameter Handling
All models should properly forward common parameters to the parent class:
```python
class MyModel(PerturbationModel):
    def __init__(
        self,
        # Model-specific params first
        latent_dim: int = 128,
        # Common params (already in PerturbationModel)
        lr: float = 1e-3,        # Forward to parent
        wd: float = 1e-5,        # Forward to parent
        output_space: Literal["genes", "embeddings"] = "genes",  # Forward to parent
        n_perts: int | None = None,  # Forward to parent
        datamodule: L.LightningDataModule | None = None,
    ):
        super().__init__(
            lr=lr,
            wd=wd,
            output_space=output_space,
            n_perts=n_perts,
            datamodule=datamodule,
        )
```
Common parameters (defined in PerturbationModel):
- lr, wd, lr_scheduler_*, output_space, n_perts
Best practices:
- Always add new model-specific params to the README parameter tables
- Mark params that are common to all models in the "Common Parameters" section
- Never hardcode values that should come from config (e.g., wd=0.0)

## Model Development Checklist
**Adding a New Model**
Use this checklist:
- [ ] Extend `PerturbationModel` base class
- [ ] Add common params (`lr`, `wd`, `output_space`, `n_perts`, `datamodule`) to signature
- [ ] Forward all common params to super().__init__()
- [ ] Add type annotations to ALL parameters
- [ ] Remove any dead parameters (defined but never used)
- [ ] Create config file in configs/model/
- [ ] Align config defaults with code defaults
- [ ] Update README.md with model-specific parameters table
- [ ] Move any truly common params to the README "Common Parameters" section

## Testing

**Note**: The project currently has no test directory. If tests are added:

### Local Hardware Constraint

This working copy may be used from a machine without an NVIDIA GPU or a usable local
PyTorch runtime. Agents must not run verification commands that import or execute
PyTorch/Lightning-dependent code on this machine. This includes `train`, `predict`,
model lifecycle tests, config tests that import `smolpert.modelcore.models`, and any
script/notebook that relies on CUDA, PyTorch, Lightning, or model training/prediction.

When such verification is needed, agents should:
- Commit the code and test/script changes first so they can be pulled elsewhere.
- Report the exact commands for the user to run on a GPU/PyTorch-capable machine.
- Wait for the user-provided output before marking the verification complete.

Safe local checks are limited to commands that do not import PyTorch/Lightning, such as
plain file inspection, Git commands, and syntax-only checks that do not import modules.

```bash
# Run all tests
pytest

# Run a single test
pytest tests/path/to/test_file.py::test_function_name

# Run tests matching a pattern
pytest -k "test_pattern"
```

The project has pytest configured in `pyproject.toml`:
```toml
[tool.pytest.ini_options]
addopts = ["--import-mode=importlib"]
```

## Code Style Guidelines

### Imports

- Use `from __future__ import annotations` for forward references
- Organize imports in three sections: stdlib, third-party, local
- Sort imports alphabetically within each section

```python
from __future__ import annotations

import logging
from typing import List, Dict, Any

import lightning as L
import torch
from omegaconf import DictConfig

from smolpert.data.types import Batch, Example
from smolpert.modelcore.models.base import PerturbationModel
```

### Type Hints

- Use Python 3.10+ union syntax: `str | None` instead of `Optional[str]`
- Use modern `dict[str, str]` instead of `Dict[str, str]`
- Use `Sequence` for generic sequences
- Use `NamedTuple` for simple data classes

```python
class Example(NamedTuple):
    gene_expression: SparseVector
    perturbations: Sequence[str]
    covariates: dict[str, str] | None = None
    id: str | None = None
```

### Naming Conventions

- **Functions/variables**: snake_case
- **Classes**: PascalCase
- **Constants**: SCREAMING_SNAKE_CASE
- **Private methods**: prefix with underscore

```python
class PerturbationModel(L.LightningModule):
    def __init__(self, lr: float | None = None):
        self.lr = 1e-3 if lr is None else lr
        
    def _private_helper(self):
        pass
```

### Formatting

- Maximum line length: 100 characters (preferred)
- Use 4 spaces for indentation
- Use f-strings for string formatting
- Use trailing commas for multi-line calls

```python
result = some_function(
    arg1="value1",
    arg2="value2",
)
```

### Docstrings

Use numpydoc style docstrings:

```python
def predict_step(
    self,
    data_tuple: tuple[Batch, pd.DataFrame],
    batch_idx: int,
) -> ad.AnnData | None:
    """Predict counterfactual perturbed expression.

    Parameters
    ----------
    data_tuple : tuple[Batch, pd.DataFrame]
        A tuple containing the counterfactual batch and
        pandas DataFrame containing metadata.
    batch_idx : int
        The index of the current batch.

    Returns
    -------
    ad.AnnData | None
        The predicted counterfactual perturbed expression.
    """
```

### Error Handling

- Use explicit exception types with descriptive messages
- Chain exceptions with `from exc` when re-raising
- Use logging instead of print statements

```python
try:
    _data = [(frozenset(key.items()), value) for key, value in data]
except AttributeError as exc:
    raise ValueError(
        "data must be a sequence of (key, value) pairs where key is a "
        "dictionary"
    ) from exc
```

### Logging

Use the module-level logger:

```python
import logging

log = logging.getLogger(__name__)

def train(runtime_context: dict):
    log.info("Instantiating datamodule <%s>", cfg.data._target_)
```

### Configuration (Hydra)

- Store configs in `src/smolpert/configs/`
- Use experiment configs for reproducible runs
- Default configs should not be modified directly

```bash
# Use experiment config
train experiment=biolord_sciplex3

# Override parameters
train model.latent_dim=256
```

### Project Structure

```
src/smolPert/
├── __init__.py
├── analysis/       # Evaluation and metrics
├── configs/        # Hydra configuration files
├── data/           # Data loading and transforms
│   ├── datasets/
│   ├── transforms/
│   └── ...
└── modelcore/      # Model training and architecture
    ├── models/
    ├── nn/
    └── ...
```

### Key Files

- `src/smolpert/data/datasplitter.py`: Core splitting logic (`_summarize_split`, `split_covariates`, etc.)
- `src/smolpert/data/modules.py`: Data module wiring - connects configs to data splitter
- `src/smolpert/data/cache.py`: Metadata caching (`AnnDataMetadata`, `categorical_codes`, `categorical_categories`)

### Key Dependencies

- **PyTorch**: 2.9.1
- **Lightning**: Training framework
- **Hydra**: Configuration management
- **scanpy/anndata/scvi-tools**: Single-cell data handling
- **omegaconf**: Configuration object handling

### Data Splitting

Available split tasks (defined in `datasplitter.py`):
- `holdout_cell_types_partial`: Hold out fraction of each cell type (for transfer learning)
- `holdout_combination_perturbations`: Hold out combination perturbations
- `holdout_single_perturbations`: Hold out single perturbations
- `holdout_specific_perturbations`: Hold out specific perturbations
- `holdout_specific_cell_types`: Hold out specific cell types
- `random_stratified`: Random stratified split

Split summary output comes from `_summarize_split()` method in `PerturbationDataSplitter`.

To add a new split task:
1. Add task name to `split_dataset` method dispatch
2. Implement new `split_*` method
3. Add config in `configs/data/splitter/`

### Jupyter Notebook Usage

```bash
python -m ipykernel install --user --name=smolpert
```

Then use the `smolpert` kernel in notebooks.

### Common Patterns

1. **Transforms**: Use the Transform, ExampleTransform, Map, Dispatch, Compose pattern in `data/transforms/base.py`

2. **Models**: Extend `PerturbationModel` (extends `L.LightningModule`) and implement `predict()`

3. **Data**: Use `Batch` NamedTuple for batched data, `Example` for single examples

4. **Type Aliases**: Define in `data/types.py`:
```python
SparseMatrix = csr_matrix
SparseVector = csr_array
ExampleMultiLabel = Sequence[str]
BatchMultiLabel = Sequence[ExampleMultiLabel]
```

## Debugging Patterns

### Finding Print Statement Sources
1. Search for the exact string in the codebase (e.g., "Split summary")
2. Check the method that contains the print
3. Trace the calling chain to understand execution flow

### Parameter Flow Example
When adding a parameter that flows through multiple layers:
1. Add to class `__init__` signature
2. Update static method that creates the class instance
3. Update the caller to pass the parameter

Example (adding `metadata` to `PerturbationDataSplitter`):
```python
# 1. Constructor
def __init__(self, ..., metadata=None):
    self.metadata = metadata

# 2. Static method  
def split_dataset(..., metadata=None):
    perturbation_datasplitter = PerturbationDataSplitter(..., metadata=metadata)

# 3. Caller
split_dict = datasplitter.PerturbationDataSplitter.split_dataset(
    ..., metadata=metadata_cache,
)
```

### Common Data Structure Issues
- `unique_covariates` is a `(n_covs, n_keys)` 2D array - extract scalars before indexing into category arrays
- `covariate_codes_merged` maps each cell to a covariate index (0, 1, 2, ...)
- Use `metadata.categorical_categories[key]` to look up string names from codes
- When accessing single-element arrays, use `arr[0]` or `int(arr)` to get scalar

## PR descriptions

Follow the repository-root [AGENTS.md](../AGENTS.md) PR-writing rules and
[PR template](../.github/pull_request_template.md), including the three-section
format and approximately 80% ASD-STE100-inspired English. These rules also apply
to `/pr-desc` and PR bodies supplied directly to GitHub CLI.
