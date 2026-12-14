# Run the SciPlex3 benchmarks

Use the [Hydra configurations](../configs/sciplex3-paper/) to launch five model families on four SciPlex3 benchmarks. The examples use MACCS fingerprints and training seed 42. The general compound holdout also includes separate training and test commands for the tuned scFMVAE models. These commands start new runs with the public code; they do not replay archived runs.

## Requirements

Use the latest commit on the `main` branch of this repository. Install smolPert from that checkout using the [installation instructions](../README.md#installation). Use a CUDA-capable device.

Use the same prepared SciPlex3 10 µM, 24-hour file (`sciplex3_10umol_24h_hvg.h5ad`) for all four benchmarks. Each benchmark uses its own split. Keep the H5AD filename and verify the [observation and gene order](../splits/04_partial_context_holdout/provenance.json) before applying the [split files](../splits/README.md). Each runtime cache needs both the split arrays and a native JSON sidecar for the local dataset path and runtime. Use the corresponding differentially expressed gene (DEG) reference for jobs that calculate DEG metrics. The prepared H5AD, native caches, and DEG references are not included with these configurations.

Run the commands from the repository root. Replace the example paths with your local paths. Set `SCIPLEX3_H5AD` once and use it throughout.

```bash
CFG="$PWD/configs/sciplex3-paper"
export SCIPLEX3_DATA_ROOT="$HOME/data/sciplex3"
export SCIPLEX3_OUTPUT="$PWD/outputs/sciplex3"
export SCIPLEX3_H5AD="$SCIPLEX3_DATA_ROOT/sciplex3_10umol_24h_hvg.h5ad"
export SCIPLEX3_SPLIT_CACHE="$SCIPLEX3_DATA_ROOT/native-split-cache"
export SCIPLEX3_DEG_REFERENCE="$SCIPLEX3_DATA_ROOT/deg-reference.csv"
```

## General compound holdout (Figure 3)

Use the nine-compound split (`02_general_compound_holdout`). Run the command for the model you want to fit and evaluate.

```bash
smolpert train --config-path "$CFG" --config-name unseen_scfmvae
smolpert train --config-path "$CFG" --config-name unseen_scdiffvae '~model.output_activation'
smolpert train --config-path "$CFG" --config-name unseen_cpa
smolpert train --config-path "$CFG" --config-name unseen_biolord
smolpert train --config-path "$CFG" --config-name unseen_latent_additive
```

For tuned scFMVAE, train with the selected hyperparameters below. For test evaluation, set `SCIPLEX3_CHECKPOINT` to the checkpoint with the lowest validation loss from the corresponding fit.

```bash
smolpert train --config-path "$CFG" --config-name tuned_maccs_fit
SCIPLEX3_CHECKPOINT=/path/to/maccs-best.ckpt smolpert train --config-path "$CFG" --config-name tuned_maccs_test

smolpert train --config-path "$CFG" --config-name tuned_molformer_fit
SCIPLEX3_CHECKPOINT=/path/to/molformer-best.ckpt smolpert train --config-path "$CFG" --config-name tuned_molformer_test
```

## Six-HDAC-inhibitor holdout (Figure 4)

Use the published six-inhibitor split (`03_hdac_six_compound_holdout`) with its matching native cache sidecar. These commands fit the models and evaluate expression and log-fold change. The DEG panels in Figure 4 require separate scoring with the matched DESeq2 reference.

```bash
smolpert train --config-path "$CFG" --config-name hdac_scfmvae
smolpert train --config-path "$CFG" --config-name hdac_scdiffvae '~model.output_activation'
smolpert train --config-path "$CFG" --config-name hdac_cpa
smolpert train --config-path "$CFG" --config-name hdac_biolord
smolpert train --config-path "$CFG" --config-name hdac_latent_additive
```

## Seen-compound interpolation (Figure 5)

Use the random-stratified split (`01_seen_compound`).

```bash
smolpert train --config-path "$CFG" --config-name seen_scfmvae
smolpert train --config-path "$CFG" --config-name seen_scdiffvae '~model.output_activation'
smolpert train --config-path "$CFG" --config-name seen_cpa
smolpert train --config-path "$CFG" --config-name seen_biolord
smolpert train --config-path "$CFG" --config-name seen_latent_additive
```

## Partial-context holdout (Figure 6)

Use the A549 split (`04_partial_context_holdout`) and its matching DEG reference.

```bash
export SCIPLEX3_DEG_REFERENCE="$SCIPLEX3_DATA_ROOT/a549-deg-reference.csv"
smolpert train --config-path "$CFG" --config-name partial_scfmvae +model.output_activation=softplus
smolpert train --config-path "$CFG" --config-name partial_scdiffvae
smolpert train --config-path "$CFG" --config-name partial_cpa
smolpert train --config-path "$CFG" --config-name partial_biolord
smolpert train --config-path "$CFG" --config-name partial_latent_additive
```
