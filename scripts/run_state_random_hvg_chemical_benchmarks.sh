#!/usr/bin/env bash
# Train and benchmark STATE on the existing SciPlex3 random-stratified split
# using fixed chemical perturbation encodings instead of STATE's default
# one-hot perturbation map.

set -euo pipefail

# Default to the repository and a sibling STATE checkout; paths can be overridden.
REPO_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
SMOLPERT_DIR="${SMOLPERT_DIR:-$REPO_DIR}"
STATE_DIR="${STATE_DIR:-$SMOLPERT_DIR/../state}"
DATA_DIR="${SMOLPERT_DATA_DIR:-$SMOLPERT_DIR/smolpert_data}"
STATE_WORK_DIR="$SMOLPERT_DIR/../smolpert_state"
# Keep TOML optional here: historical runs used a relative value and its
# absolute expansion depends on the directory from which that command ran.
# If it is not supplied explicitly, resolve it or materialize the deterministic
# smolPert split in STATE's required TOML format.
TOML="${TOML:-}"
RUNS="${RUNS:-$STATE_WORK_DIR/runs}"
DATA="${DATA:-$DATA_DIR/sciplex3_10umol_24h_hvg/sciplex3_10umol_24h_hvg.h5ad}"
GOLD="${GOLD:-$DATA_DIR/deg/sciplex3_10umol_24h_hvg_golden_truth_deseq2.csv}"
FEATURES_DIR="${FEATURES_DIR:-$STATE_WORK_DIR/random_hvg/chemical_features}"
STATE_SPLIT_DIR="${STATE_SPLIT_DIR:-$STATE_WORK_DIR/random_hvg/state_random_stratified_v2}"
SPLITTER_CONFIG="${SPLITTER_CONFIG:-$SMOLPERT_DIR/src/smolpert/configs/data/splitter/random_stratified_split.yaml}"
MAX_STEPS="${MAX_STEPS:-40000}"
BATCH_SIZE="${BATCH_SIZE:-8}"
NUM_WORKERS="${NUM_WORKERS:-8}"

run_smolpert_python() {
    if command -v uv >/dev/null 2>&1; then
        # prepare_state_splits needs the population stack; SELFormer also
        # needs its optional SELFIES dependency.  Both encodings share this
        # runner, so resolve them once through uv.
        uv run --directory "$SMOLPERT_DIR" --extra population-v3 --extra selformer python "$@"
    else
        (cd "$SMOLPERT_DIR" && python "$@")
    fi
}

run_state() {
    if command -v uv >/dev/null 2>&1; then
        uv run --directory "$STATE_DIR" state "$@"
    elif [[ -x "$STATE_DIR/.venv/bin/state" ]]; then
        "$STATE_DIR/.venv/bin/state" "$@"
    elif command -v state >/dev/null 2>&1; then
        state "$@"
    else
        echo "STATE CLI is unavailable. Activate its environment or set STATE_DIR to a directory containing .venv/bin/state." >&2
        exit 1
    fi
}

run_state_python_with_adjusttext() {
    if command -v uv >/dev/null 2>&1; then
        uv run --directory "$STATE_DIR" --with adjustText python "$@"
    elif [[ -x "$STATE_DIR/.venv/bin/python" ]]; then
        "$STATE_DIR/.venv/bin/python" "$@"
    else
        python "$@"
    fi
}

if [[ -z "$TOML" ]]; then
    toml_candidates=(
        "$SMOLPERT_DIR/../smolpert_state/random_hvg/state_smolpert.toml"
        "$SMOLPERT_DIR/smolpert_state/random_hvg/state_smolpert.toml"
        "$STATE_DIR/../smolpert_state/random_hvg/state_smolpert.toml"
    )
    for candidate in "${toml_candidates[@]}"; do
        if [[ -f "$candidate" ]]; then
            TOML="$candidate"
            break
        fi
    done
fi

if [[ -z "$TOML" ]]; then
    for required in "$SMOLPERT_DIR" "$DATA" "$SPLITTER_CONFIG"; do
        if [[ ! -e "$required" ]]; then
            echo "Required path does not exist: $required" >&2
            exit 1
        fi
    done
    if [[ -e "$STATE_SPLIT_DIR" ]]; then
        echo "No STATE TOML was found, and refusing to overwrite existing split directory: $STATE_SPLIT_DIR" >&2
        echo "Pass TOML=/path/to/state_smolpert.toml or choose a new STATE_SPLIT_DIR." >&2
        exit 1
    fi

    # This recreates random_stratified_seed42 from the project YAML and writes
    # a STATE-compatible h5ad, state_split_cell_type column, and TOML.  The
    # source h5ad itself is never modified.
    run_smolpert_python \
        "$SMOLPERT_DIR/scripts/prepare_state_splits.py" \
        --adata "$DATA" \
        --splitter-config "$SPLITTER_CONFIG" \
        --output-dir "$STATE_SPLIT_DIR" \
        --name smolpert \
        --pert-col perturbation \
        --cell-type-col cell_type \
        --batch-col batch \
        --control-pert control
    TOML="$STATE_SPLIT_DIR/state_smolpert.toml"
fi

if [[ ! -f "$TOML" ]]; then
    echo "STATE TOML does not exist: $TOML" >&2
    exit 1
fi

echo "Using STATE split configuration: $TOML"

for required in "$SMOLPERT_DIR" "$STATE_DIR" "$DATA" "$GOLD"; do
    if [[ ! -e "$required" ]]; then
        echo "Required path does not exist: $required" >&2
        exit 1
    fi
done

if ! run_state_python_with_adjusttext -c 'import adjustText' >/dev/null 2>&1; then
    echo "The Python environment used for STATE does not contain adjustText, which is required for full_benchmark." >&2
    echo "Install it in that environment, or install uv and rerun this script." >&2
    exit 1
fi

mkdir -p "$RUNS" "$FEATURES_DIR"

run_encoding() {
    local encoding="$1"
    local run_name="state_random_hvg_42_${encoding}"
    local run_dir="$RUNS/$run_name"
    local feature_file="$FEATURES_DIR/${encoding}_perturbation_features.pt"
    local benchmark_dir="$run_dir/full_benchmark"

    # The feature file maps the exact perturbation labels in DATA to frozen
    # 768-dimensional MolFormer/SELFormer vectors (and maps control to zero).
    run_smolpert_python \
        "$SMOLPERT_DIR/scripts/export_state_chemical_features.py" \
        --adata "$DATA" \
        --output "$feature_file" \
        --encoding "$encoding" \
        --pert-col perturbation \
        --control-pert control \
        --overwrite

    # The TOML is deliberately identical to the one-hot run, so STATE uses
    # the same precomputed random_stratified split.  Only pert_emb changes.
    run_state tx train \
        data.kwargs.toml_config_path="$TOML" \
        data.kwargs.pert_col=perturbation \
        data.kwargs.cell_type_key=state_split_cell_type \
        data.kwargs.batch_col=batch \
        data.kwargs.control_pert=control \
        data.kwargs.embed_key=null \
        data.kwargs.output_space=all \
        data.kwargs.num_workers="$NUM_WORKERS" \
        data.kwargs.perturbation_features_file="$feature_file" \
        model=state \
        training.max_steps="$MAX_STEPS" \
        training.batch_size="$BATCH_SIZE" \
        output_dir="$RUNS" \
        name="$run_name" \
        overwrite=true \
        use_wandb=false

    # The benchmark bridge requires these two AnnData outputs.  --predict-only
    # avoids running STATE's separate cell-eval metric suite first.
    run_state tx predict \
        --output-dir "$run_dir" \
        --checkpoint best.ckpt \
        --predict-only

    run_state_python_with_adjusttext \
        "$SMOLPERT_DIR/scripts/evaluate_state_benchmark.py" \
        --state-run "$run_dir" \
        --checkpoint best.ckpt \
        --source-adata "$DATA" \
        --output-dir "$benchmark_dir" \
        --model-name "state_${encoding}" \
        --golden-deg "$GOLD" \
        --overwrite
}

run_encoding molformer
run_encoding selformer
