# HPO trial parallelism

New HPO invocations default to five trial processes via Hydra's native Joblib
launcher (`loky`). All model HPO profiles inherit this from `hpo_settings/default`;
ordinary fixed-configuration training retains Hydra's BasicLauncher.

Install the HPO extra in the environment used for **new** runs:

```bash
python -m pip install -e '.[hpo]'
```

Before allocating GPUs, inspect the actual launcher as well as the sweeper:

```bash
smolpert train data=sciplex3_10umol_24h_hvg_clean \
  hpo=scflowmatchvae_response_v1_val_loss_epoch_optuna --cfg hydra
```

Expected: `hydra.sweeper.n_jobs: 5`, the JoblibLauncher target,
`hydra.launcher.n_jobs: 5`, and `backend: loky`.

## Budget and objective

`n_trials` remains the **total study budget**, not a per-worker budget. The
Optuna sweeper samples batches of up to five configurations, executes the batch
in five processes, then records its results before asking for the next batch.
This is synchronous batching, not asynchronous refill; a long trial can delay
the next batch. Changing batching changes the optimization trajectory even when
the sampler seed is unchanged. Do not promise a fivefold speedup.

The data/split, model search space, scalar selection objective, checkpoint
selection, training budget, and validation-only/test separation are unchanged.

## GPU admission is separate

A launcher supplies process concurrency, **not GPU scheduling or memory isolation**.
Each worker inherits `CUDA_VISIBLE_DEVICES`; with one exposed GPU, all five use
that GPU. An outer queue must admit/reserve five GPU jobs for an HPO study,
respect existing total caps and memory limits, and monitor descendant worker
PIDs (not only the parent CLI process). It must not release the admission lock
on the assumption that the launcher parent will obtain a CUDA context.

Existing run-local launchers which explicitly pass `hydra.sweeper.n_jobs=1`
still override these defaults. For a newly prepared run remove that override or
set it to 5, install the Joblib plugin in its isolated runtime, and verify the
composed launcher. Do not silently modify or restart active/frozen studies.

For an intentional serial diagnostic:

```bash
smolpert train ... hydra/launcher=basic hydra.sweeper.n_jobs=1
```

A CPU-only real Hydra/Optuna orchestration regression with seven trials verified
five simultaneously overlapping processes, exactly seven COMPLETE Optuna trials,
and correct final partial-batch handling. This does not replace a GPU/model smoke
or outer admission checks for a scientific launch.
