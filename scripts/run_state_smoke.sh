#!/usr/bin/env bash
# Prepare a smolPert split then launch the original STATE from a sibling clone.
set -euo pipefail

SMOLPERT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
STATE_DIR=${STATE_DIR:-"$SMOLPERT_DIR/../state"}
DATA=${DATA:?Path to the smolPert .h5ad is required}
OUT=${OUT:?Output directory is required}
SPLIT=${SPLIT:-}
SPLITTER_CONFIG=${SPLITTER_CONFIG:-"$SMOLPERT_DIR/src/smolpert/configs/data/splitter/random_stratified_split.yaml"}

if [[ -n "$SPLIT" ]]; then
  split_args=(--split-npz "$SPLIT")
else
  split_args=(--splitter-config "$SPLITTER_CONFIG")
fi

python "$SMOLPERT_DIR/scripts/prepare_state_splits.py" \
  --adata "$DATA" "${split_args[@]}" --output-dir "$OUT/dataset" \
  --pert-col perturbation --cell-type-col cell_type --batch-col batch --control-pert control

cd "$STATE_DIR"
uv run state tx train \
  data.kwargs.toml_config_path="$OUT/dataset/state_smolpert.toml" \
  data.kwargs.pert_col=perturbation \
  data.kwargs.cell_type_key=state_split_cell_type \
  data.kwargs.batch_col=batch \
  data.kwargs.control_pert=control \
  data.kwargs.embed_key=null data.kwargs.output_space=all data.kwargs.num_workers=0 \
  model=state_sm \
  model.kwargs.cell_set_len=4 model.kwargs.hidden_dim=32 \
  model.kwargs.n_encoder_layers=1 model.kwargs.n_decoder_layers=1 \
  model.kwargs.transformer_backbone_kwargs.hidden_size=32 \
  model.kwargs.transformer_backbone_kwargs.intermediate_size=64 \
  model.kwargs.transformer_backbone_kwargs.num_hidden_layers=1 \
  model.kwargs.transformer_backbone_kwargs.num_attention_heads=4 \
  model.kwargs.transformer_backbone_kwargs.num_key_value_heads=4 \
  model.kwargs.transformer_backbone_kwargs.head_dim=8 \
  model.kwargs.transformer_backbone_kwargs.max_position_embeddings=4 \
  training.max_steps=10 training.batch_size=2 training.val_freq=5 \
  output_dir="$OUT/runs" name=state_smoke overwrite=true use_wandb=false
