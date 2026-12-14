# smolPert
The framework for training scRNA perturbation models.

<p align="center">
  <img src="src/smolpert/assets/smolpert.png" alt="smolPert logo" width="200">
</p>

## Table of contents
- [Installation](#installation)
- [Training](#training)
- [Prediction](#prediction)
- [Configuration](#configuration)
  - [Pass an overriding config](#pass-an-overriding-config)
  - [Available Splits](#available-splits)
  - [Existing parameters](#existing-parameters)
    - [Data parameters](#data-parameters)
    - [Trainer parameters](#trainer-parameters)
    - [GPU Selection](#gpu-selection)
    - [Model Parameters](docs/Model_parameters.md)
- [Use in jupyter notebooks](#use-in-jupyter-notebooks)
- [License](#license)

## Installation
```bash
cd [/path/to/smolPert/]
mamba env create -f smolpert.yml # create conda env
mamba activate smolpert

uv pip install -r pip_requirements.txt
uv pip install -e .

# if you plan to use SELFormer embeddings for SMILES encoding
mamba install selfies
```
## Training
To train a model, we'll need:
* A dataset (.h5ad) with perturbations and covariates
* A configuration file (.yaml) with the training parameters

Use this command to train a model:
```bash
train <config-options>
```
The configuration options are managed through the default config file located at `src/smolpert/configs/train.yaml`. It is better not to modify the `train.yaml` and instead to pass an overriding config or parameters (see more explanations in the Configuration section).

Example:
```bash
train experiment=train_biolord_sciplex3
```

### scFlowMatchVAE
Use `model=scflowmatchvae` for the colleague's flow-matching model. It trains on matched `control -> perturbed` pairs, so its configs require `data.add_controls=true`.

```bash
train experiment=fast_test_scflowmatchvae
train experiment=scflowmatchvae_sciplex3_10umol_24h
```
## Prediction
To generate predictions using a pre-trained model, we'll need:
* A trained model checkpoint
* A dataset (.h5ad) to use in the inference (to which the perturbations will be applied)
* A dataframe (.csv) with perturbations and covariates that are to be applied to cells

Use this command to generate predictions:
```bash
predict <config-options>
```
The configuration options are managed through the default config file located at `src/smolpert/configs/predict.yaml`. It is better not to modify the `predict.yaml` and instead to pass an overriding config or parameters (see more explanations in the Configuration section).

Example:
```bash
predict experiment=predict_biolord_sciplex3
```

## Configuration
This repo uses Hydra for configuration system management. A configuration setup and default settings are stored in `src/smolpert/configs`. These folders and the contained files should not be modified unless there are updates to the model codebase (such as adding new models, datasets, loggers, ...).

User can modify the default path to the data folder (`data_dir`) in the `src/smolpert/configs/paths/default.yaml` file.

### Pass an overriding config
You can create overriding (experiment) configs for train/predict scripts. These configs are useful for version control. 
Example of a config for `train`: `src/smolpert/configs/experiment/biolord_sciplex3.yaml`.
To start the training with this config run:
```bash
train experiment=biolord_sciplex3
```

### Available Splits

The frozen SciPlex3 splits from Supplementary Table S11 are in [splits/](splits/README.md).

The following data splitter configurations are available in `src/smolpert/configs/data/splitter/`:

| Config File | Task | Description |
|-------------|------|-------------|
| `random_stratified_split.yaml` | random_stratified | Random stratified split (80/10/10). Preserves cell-level label proportions. Condition pairs can appear in multiple splits - evaluates in-distribution performance. All perturbations seen in training. |
| `holdout_specific_cell_types.yaml` | holdout_specific_cell_types | Holds out specific named cell types (e.g., A549, K562) to test transfer to unseen cell types. |
| `holdout_partial_cell_types.yaml` | holdout_cell_types_partial | Holds out a fraction of cell types to test transfer to unseen cell types. |
| `holdout_partial_sources.yaml` | holdout_cell_types_partial | Holds out a fraction of sources to test transfer to unseen sources. |
| `holdout_partial_cell_types_and_perturbations.yaml` | holdout_cell_types_partial | Holds out a fraction of cell types AND perturbations to test transfer to unseen combinations. |
| `holdout_specific_perturbations.yaml` | holdout_specific_perturbations | Holds out specific named perturbations (e.g., Panobinostat, Belinostat) to test generalization to unseen compounds. |

#### Split Types Explained
- **Random Stratified**: All perturbations appear in all splits (randomly assigned). Stratification preserves cell-level label proportions. Tests in-distribution model performance.
- **Holdout Specific**: Specific items (cell types or perturbations) are held out entirely from training. Tests generalization to unseen items.
- **Holdout Partial**: A fraction of items are held out. Tests ability to transfer to partially unseen items.

#### Usage
To use a specific splitter in your experiment config:
```yaml
defaults:
  - /data/splitter: random_stratified_split  # use the random stratified split
  - override /data: sciplex3_10umol_24h
  - override /model: cpa
```

### Existing parameters
| Parameter | Description |
| --- | --- |
| seed | Seed for random number generators in pytorch, numpy and python.random. Default: 42|

#### Data parameters
| Parameter | Description |
| --- | --- |
| smiles_key | A name of an obs column from the data anndata object which has SMILES of perturbation compounds. Default: None|
| splitter: split_path | Path to the split. The index should contain cell IDs. The first column should contain the split value (train, val, test).|
| transform: conf: perturbation_encoding | What perturbation encoding to use. Available: one_hot, molformer, selformer. Default: one_hot. If you use 'molformer' or 'selformer', you need to provide a mapping of perturbations to SMILES in the `pert_smiles_map` parameter. Also, if you use 'selformer' you will need to install the `selfies` package.|

#### Trainer parameters
| Parameter | Description |
| --- | --- |
| min_epochs | Minimum number of epochs to train. Default: 1|
| max_epochs | Maximum number of epochs to train. Default: 10|
| accelerator | Accelerator to use for training. Default: gpu|
| devices | Devices to use for training. Default: 1|
| precision | Precision to use for training. Default: 16-mixed|
| check_val_every_n_epoch | Check validation every N epochs. Default: 1|
| deterministic | Whether to use deterministic training. Default: False|
| log_every_n_steps | Log every N steps. Default: 100|

#### GPU Selection

In your experiment config, override GPU settings via the `trainer:` block:

```yaml
trainer:
  accelerator: gpu
  devices: [1]        # Use GPU 1
  # devices: [0, 2]   # Use GPUs 0 and 2
  # accelerator: cpu
  # devices: 1
```

Alternatively, override via CLI:

```bash
train experiment=my_experiment trainer.devices=[1]   # Use GPU 1
train experiment=my_experiment trainer.devices=[0,2] # Use GPUs 0 and 2
train experiment=my_experiment trainer.accelerator=cpu trainer.devices=1  # Use CPU
```

Or set the `CUDA_VISIBLE_DEVICES` environment variable (affects all PyTorch code):

```bash
CUDA_VISIBLE_DEVICES=1 train experiment=my_experiment
```

#### Model Parameters
See [Model Parameters](docs/Model_parameters.md) for a list of all model parameters.

## Use in jupyter notebooks
```bash
python -m ipykernel install --user --name=smolpert  # create jupyter kernel to use in notebooks
```

## License

The smolPert software pipeline as distributed in this repository is licensed
under the GNU General Public License, version 3 or (at your option) any later
version (`GPL-3.0-or-later`). See [LICENSE](LICENSE).

smolPert includes a modified [LatentAdditive implementation](src/smolpert/modelcore/models/latent_additive.py)
from [PerturBench](https://github.com/altoslabs/perturbench/blob/4dd6a03c54ef348f6be6e46e21ea7f80eb2daaa2/src/perturbench/modelcore/models/latent_additive.py).
The smolPert modifications include changes to the model configuration and
perturbation embeddings. The original license notice is retained.
The [biolord](src/smolpert/modelcore/models/biolord.py) and
[CPA](src/smolpert/modelcore/models/cpa.py) files retain their BSD-3-Clause
copyright and license notices.

This software license does not grant rights to the bundled
[`drug_metadata_2.0.tsv`](src/smolpert/data/drug_metadata_2.0.tsv), external
datasets, or separately distributed model weights and checkpoints. Check their
own terms before reuse.
