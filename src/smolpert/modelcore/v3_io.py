"""Train/evaluate the V3 population model without the legacy training graph."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path


DEFAULTS = dict(batch_size=128, control_set_size=32, ae_epochs=100, flow_epochs=200,
                patience=20, lr=1e-4, wd=1e-5, seed=42)


def _normalize_training(training):
    if 'weight_decay' in training:
        if 'wd' in training:
            raise ValueError("Training options wd and weight_decay are aliases; use only one")
        training['wd'] = training.pop('weight_decay')


def _validate_checkpoint(checkpoint, require_flow=False, require_evaluation=False):
    if isinstance(checkpoint, dict) and 'pytorch-lightning_version' in checkpoint:
        raise ValueError('V3 routes cannot load a Lightning checkpoint')
    if not isinstance(checkpoint, dict) or checkpoint.get('format_version') not in {'0.5.0', '0.5.1'}:
        raise ValueError('This entry point requires a v0.5 population checkpoint')
    if checkpoint.get('checkpoint_family') not in {None, 'smolpert.population.v3'}:
        raise ValueError('This entry point requires the smolpert.population.v3 checkpoint family')
    required = {'specification', 'state_dict', 'data_contract', 'stage'}
    if require_evaluation:
        required.add('split_hash')
    missing = sorted(required - checkpoint.keys())
    if missing:
        raise ValueError(f"Malformed population checkpoint; missing required fields: {', '.join(missing)}")
    if checkpoint['stage'] not in {'autoencoder', 'flow'}:
        raise ValueError("Malformed population checkpoint; stage must be 'autoencoder' or 'flow'")
    specification = checkpoint['specification']
    if not isinstance(specification, dict) or not {'n_genes', 'drug_dim', 'n_covariates', 'config'} <= specification.keys():
        raise ValueError('Malformed population checkpoint; incomplete model specification')
    contract_fields = {'genes', 'cell_types', 'expression_scale', 'counts_layer', 'drug_encoding', 'control_policy', 'control_set_size', 'seed', 'data_fingerprint'}
    contract = checkpoint['data_contract']
    if not isinstance(contract, dict) or contract_fields - contract.keys():
        missing = sorted(contract_fields - contract.keys()) if isinstance(contract, dict) else sorted(contract_fields)
        raise ValueError(f"Malformed population checkpoint; data_contract missing required fields: {', '.join(missing)}")
    if require_flow and checkpoint['stage'] != 'flow':
        raise ValueError('A v0.5 flow checkpoint is required')


def distribution_metrics(predicted, observed, seed=42, max_cells=512, projections=64):
    """Fixed random projections; equal-sized empirical samples per condition.

    Metrics use log-normalized sampled counts on both sides. The sliced W1
    estimate includes covariance information along projections; gene means and
    variances are reported separately. No donor-level inference is implied.
    """
    import numpy as np

    x, y = np.asarray(predicted, np.float64), np.asarray(observed, np.float64)
    rng = np.random.default_rng(seed)
    mean_rmse = float(np.sqrt(np.mean((x.mean(0) - y.mean(0)) ** 2)))
    variance_mae = float(np.mean(np.abs(x.var(0) - y.var(0))))
    n = min(len(x), len(y), max_cells)
    if n < 2:
        return dict(mean_rmse=mean_rmse, variance_mae=variance_mae, sliced_w1=float('nan'))
    directions = rng.normal(size=(x.shape[1], projections))
    directions /= np.linalg.norm(directions, axis=0, keepdims=True)
    xp = x[rng.choice(len(x), n, replace=False)] @ directions
    yp = y[rng.choice(len(y), n, replace=False)] @ directions
    return dict(mean_rmse=mean_rmse, variance_mae=variance_mae,
                sliced_w1=float(np.abs(np.sort(xp, axis=0) - np.sort(yp, axis=0)).mean()))


def _loss(model, batch, stage, generator=None, stochastic=True):
    if stage == 'autoencoder':
        return model.autoencoder_loss(batch['counts'], batch['covariates'], stochastic=stochastic)
    args = {k: v for k, v in batch.items() if k != 'reference_depth'}
    return model.flow_loss(**args, generator=generator)


def _save(path, model, data, settings, stage, score, epoch):
    import torch

    checkpoint = dict(format_version='0.5.1', checkpoint_family='smolpert.population.v3', specification=model.specification(),
                      state_dict=model.state_dict(), data_contract=data.contract,
                      split_hash=data.split_hash, embedding_cache=data.embedding_cache, settings=settings, stage=stage,
                      validation_loss=score, epoch=epoch)
    temporary = path.with_suffix('.tmp')
    torch.save(checkpoint, temporary)
    temporary.replace(path)


def load_checkpoint(path, data_path, split_path, device='cpu', require_flow=False, require_evaluation=False):
    import torch

    # Checkpoints are executable pickle objects: load only locally trusted files.
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    _validate_checkpoint(checkpoint, require_flow=require_flow, require_evaluation=require_evaluation)
    from smolpert.data.datasets.scflowmatchvaeV3_data import PopulationData
    from smolpert.modelcore.models.scflowmatchvaeV3_core import scFlowMatchVAE

    contract = checkpoint['data_contract']
    data = PopulationData(data_path, contract['control_set_size'], contract['seed'], contract=contract, embedding_cache=checkpoint.get('embedding_cache'), split_path=split_path)
    try:
        model = scFlowMatchVAE(**checkpoint['specification']).to(device)
        model.load_state_dict(checkpoint['state_dict'], strict=True)
        model.eval()
        return model, data, checkpoint
    except BaseException:
        data.close()
        raise


def train(args):
    import numpy as np
    import pandas as pd
    import torch
    from omegaconf import OmegaConf
    from smolpert.data.datasets.scflowmatchvaeV3_data import PopulationData
    from smolpert.modelcore.models.scflowmatchvaeV3_core import FlowConfig, scFlowMatchVAE

    settings = dict(DEFAULTS)
    model_config = asdict(FlowConfig())
    config = {}
    drug_encoding = 'molformer'
    if args.config:
        config = OmegaConf.to_container(OmegaConf.load(args.config), resolve=True)
        unknown = set(config) - {'training', 'model', 'chemistry'}
        if unknown:
            raise ValueError(f"Unknown configuration sections: {unknown}")
        chemistry = config.get('chemistry', {})
        if set(chemistry) - {'encoding'}:
            raise ValueError('Unknown chemistry options')
        drug_encoding = chemistry.get('encoding', 'molformer')
        training = config.get('training', {})
        _normalize_training(training)
        if set(training) - set(settings):
            raise ValueError(f"Unknown training options: {set(training) - set(settings)}")
        settings.update(training)
        model_config.update(config.get('model', {}))
    for key in settings:
        value = getattr(args, key, None)
        if value is not None:
            settings[key] = value
    for key in ('batch_size', 'control_set_size', 'ae_epochs', 'flow_epochs', 'patience'):
        if settings[key] < 1:
            raise ValueError(f"{key} must be positive")
    if settings['lr'] <= 0 or settings['wd'] < 0:
        raise ValueError("Invalid optimizer settings")
    if config:
        if config.get('model', {}).get('target_sum', 10000) != 10000:
            raise ValueError("V3 data contract fixes target_sum=10000")
        FlowConfig(**model_config)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise ValueError("Training output directory must be empty; use a new run directory")
    torch.manual_seed(settings['seed'])
    np.random.seed(settings['seed'])
    drug_encoding = getattr(args, 'drug_encoding', None) or drug_encoding
    data = PopulationData(args.data, settings['control_set_size'], settings['seed'],
                          drug_encoding=drug_encoding, split_path=args.split_path)
    try:
        model = scFlowMatchVAE(len(data.genes), data.contract['drug_encoding']['dimension'], len(data.cells), model_config).to(args.device)
        (output / 'resolved_config.json').write_text(json.dumps(dict(training=settings, model=model_config, chemistry=data.contract['drug_encoding']), indent=2))
        data.obs[['perturbation', 'cell_type', 'batch', 'split']].to_csv(output / 'split_manifest.csv')
        rng = np.random.default_rng(settings['seed'])
        history = []
        for stage, epochs in [('autoencoder', settings['ae_epochs']), ('flow', settings['flow_epochs'])]:
            if stage == 'flow':
                model.freeze_autoencoder()
            optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),
                                          lr=settings['lr'], weight_decay=settings['wd'])
            best, stale = float('inf'), 0
            path = output / f'{stage}_best.pt'
            for epoch in range(epochs):
                model.train()
                train_sum, train_n = 0., 0
                rows = rng.permutation(data.rows['train'])
                for start in range(0, len(rows), settings['batch_size']):
                    part = rows[start:start + settings['batch_size']]
                    batch = data.batch(part, rng, args.device)
                    optimizer.zero_grad(set_to_none=True)
                    loss = _loss(model, batch, stage)
                    if not torch.isfinite(loss):
                        raise FloatingPointError(f"Nonfinite {stage} training loss")
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 10.)
                    optimizer.step()
                    train_sum += loss.item() * len(part)
                    train_n += len(part)
                # Fixed controls, posterior noise, flow noise and time across epochs.
                model.eval()
                vrng = np.random.default_rng(settings['seed'] + 1)
                generator = torch.Generator(device=args.device).manual_seed(settings['seed'] + 1)
                val_sum, val_n = 0., 0
                with torch.no_grad():
                    rows = data.rows['val']
                    for start in range(0, len(rows), settings['batch_size']):
                        part = rows[start:start + settings['batch_size']]
                        batch = data.batch(part, vrng, args.device)
                        loss = _loss(model, batch, stage, generator, stochastic=False)
                        val_sum += loss.item() * len(part)
                        val_n += len(part)
                score = val_sum / val_n
                if not np.isfinite(score):
                    raise FloatingPointError("Nonfinite validation loss")
                history.append(dict(stage=stage, epoch=epoch, train_loss=train_sum/train_n, val_loss=score))
                pd.DataFrame(history).to_csv(output / 'history.csv', index=False)
                print(f'{stage} epoch={epoch + 1} train={train_sum/train_n:.5f} val={score:.5f}', flush=True)
                if score < best:
                    best, stale = score, 0
                    _save(path, model, data, settings, stage, score, epoch)
                else:
                    stale += 1
                if stale >= settings['patience']:
                    break
            state = torch.load(path, map_location=args.device, weights_only=False)
            model.load_state_dict(state['state_dict'], strict=True)
    finally:
        data.close()


def evaluate(args):
    if not isinstance(args.max_cells, int) or isinstance(args.max_cells, bool) or args.max_cells < 2:
        raise ValueError("V3 max_cells must be an integer of at least two")
    if args.split not in {"val", "test"}:
        raise ValueError("V3 evaluation split must be val or test")
    model, data, checkpoint = load_checkpoint(args.checkpoint, args.data, args.split_path, args.device, require_flow=True, require_evaluation=True)
    import anndata as ad
    import numpy as np
    import pandas as pd
    import torch
    from scipy import sparse
    from smolpert.modelcore.models.scflowmatchvaeV3_core import log_normalize

    try:
        if checkpoint['split_hash'] != data.split_hash:
            raise ValueError("Evaluation split manifest differs from training; use the original curated dataset")
        output = Path(args.output)
        output.mkdir(parents=True, exist_ok=True)
        if any(output.iterdir()):
            raise ValueError("Evaluation output directory must be empty")
        rows = data.rows[args.split]
        if not len(rows):
            raise ValueError(f"Empty {args.split} split")
        rng = np.random.default_rng(args.seed)
        generator = torch.Generator(device=args.device).manual_seed(args.seed)
        results = []
        frame = data.obs.iloc[rows]
        for number, (condition, local) in enumerate(frame.groupby(['perturbation', 'cell_type', 'batch'], observed=True, sort=True).indices.items()):
            group = rows[np.asarray(local)]
            # Bound memory while evaluating complete conditional populations.
            chosen = rng.choice(group, min(len(group), args.max_cells), replace=False)
            batch = data.batch(chosen, rng, args.device)
            counts = model.sample(batch['drug'], batch['covariates'], batch['controls'],
                                  batch['set_covariates'], batch['set_index'], batch['reference_depth'],
                                  generator=generator)
            predicted = log_normalize(counts).cpu().numpy()
            observed = log_normalize(batch['counts']).cpu().numpy()
            metrics = distribution_metrics(predicted, observed, seed=args.seed)
            results.append(dict(perturbation=condition[0], cell_type=condition[1], batch=condition[2],
                                n_available=len(group), n_evaluated=len(chosen), **metrics))
            if args.save_predictions:
                obs = pd.DataFrame({'perturbation': condition[0], 'cell_type': condition[1], 'batch': condition[2],
                                    'draw_id': np.arange(len(chosen))})
                obs.index = [f'population_{number}_draw_{i}' for i in range(len(chosen))]
                prediction = ad.AnnData(sparse.csr_matrix(predicted), obs=obs, var=pd.DataFrame(index=data.genes))
                prediction.layers['counts'] = sparse.csr_matrix(counts.cpu().numpy())
                prediction.uns['prediction_semantics'] = 'independent population draws; no source-cell pairing'
                prediction.uns['library_size_policy'] = 'mean selected-gene depth of reference controls'
                prediction.write_h5ad(output / f'population_{number:05d}.h5ad')
        metrics = pd.DataFrame(results)
        metrics.to_csv(output / 'condition_metrics.csv', index=False)
        metrics.groupby(['perturbation', 'cell_type'], observed=True)[['mean_rmse', 'variance_mae', 'sliced_w1']].mean().to_csv(output / 'biological_condition_metrics.csv')
        (output / 'evaluation_config.json').write_text(json.dumps(vars(args), indent=2))
    finally:
        data.close()


def predict(args):
    """Generate requested populations from an external control-only count file."""
    import torch

    # Checkpoints are executable pickle objects: load only locally trusted files.
    checkpoint = torch.load(args.checkpoint, map_location=args.device, weights_only=False)
    _validate_checkpoint(checkpoint, require_flow=True)
    import anndata as ad
    import numpy as np
    import pandas as pd
    from scipy import sparse
    from smolpert.data.transforms.chemical_features import molecular_features, canonicalize_controls
    from smolpert.modelcore.models.scflowmatchvaeV3_core import log_normalize, scFlowMatchVAE

    contract = checkpoint['data_contract']
    model = scFlowMatchVAE(**checkpoint['specification']).to(args.device)
    model.load_state_dict(checkpoint['state_dict'], strict=True)
    model.eval()
    control = ad.read_h5ad(args.controls)
    if list(map(str, control.var_names)) != contract['genes']:
        raise ValueError('Control genes/order must exactly match checkpoint genes')
    if 'counts' not in control.layers or not {'cell_type', 'batch', 'perturbation'} <= set(control.obs):
        raise ValueError('Controls require layers/counts and cell_type, batch, perturbation metadata')
    control.obs = canonicalize_controls(control.obs)
    if not control.obs['perturbation'].astype(str).eq('control').all():
        raise ValueError('The reference input must contain only canonical control cells')
    requests = pd.read_csv(args.requests)
    if not {'perturbation', 'cell_type', 'batch', 'smiles'} <= set(requests):
        raise ValueError('Requests require perturbation, cell_type, batch and smiles columns')
    requests = canonicalize_controls(requests)
    features = molecular_features(contract['drug_encoding'])
    drug_map, _ = features.drug_map(requests, checkpoint.get('embedding_cache'))
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise ValueError('Prediction output directory must be empty')
    rng = np.random.default_rng(args.seed)
    generator = torch.Generator(device=args.device).manual_seed(args.seed)
    manifest = []
    for number, request in requests.iterrows():
        cell, plate, drug = str(request.cell_type), str(request.batch), str(request.perturbation)
        if cell not in contract['cell_types']:
            raise ValueError(f'Unseen biological covariate {cell}')
        idx = np.flatnonzero(control.obs['cell_type'].astype(str).eq(cell) & control.obs['batch'].astype(str).eq(plate))
        if not len(idx):
            raise ValueError(f'No controls for {cell}/{plate}')
        chosen = rng.choice(idx, contract['control_set_size'], replace=len(idx) < contract['control_set_size'])
        counts = control.layers['counts'][chosen]
        counts = counts.toarray() if sparse.issparse(counts) else np.asarray(counts)
        if not np.isfinite(counts).all() or (counts < 0).any() or not np.allclose(counts, np.rint(counts), atol=1e-5, rtol=0) or (counts.sum(1) <= 0).any():
            raise ValueError('Invalid control counts or zero library size')
        counts = torch.tensor(counts, dtype=torch.float32, device=args.device)
        cov = torch.eye(len(contract['cell_types']), device=args.device)[contract['cell_types'].index(cell)][None]
        embedding = torch.tensor(drug_map[drug], device=args.device)[None]
        n = int(request.get('n_cells', args.n_cells))
        if n < 1:
            raise ValueError('n_cells must be positive')
        for start in range(0, n, args.batch_size):
            size = min(args.batch_size, n - start)
            depth = counts.sum(-1).mean().expand(size)
            generated = model.sample(embedding.expand(size, -1), cov.expand(size, -1),
                                     log_normalize(counts)[None], cov,
                                     torch.zeros(size, dtype=torch.long, device=args.device), depth,
                                     generator=generator)
            obs = pd.DataFrame({'perturbation': drug, 'cell_type': cell, 'batch': plate,
                                'request_id': number, 'draw_id': np.arange(start, start + size)})
            obs.index = [f'request_{number}_draw_{i}' for i in range(start, start + size)]
            prediction = ad.AnnData(sparse.csr_matrix(log_normalize(generated).cpu().numpy()),
                                   obs=obs, var=pd.DataFrame(index=contract['genes']))
            prediction.layers['counts'] = sparse.csr_matrix(generated.cpu().numpy())
            prediction.uns['prediction_semantics'] = 'independent population draws; no source-cell pairing'
            prediction.uns['library_size_policy'] = 'mean selected-gene depth of reference controls'
            filename = f'request_{number:05d}_chunk_{start:08d}.h5ad'
            prediction.write_h5ad(output / filename)
            manifest.append(dict(request_id=int(number), file=filename, n_cells=size))
    (output / 'manifest.json').write_text(json.dumps(manifest, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    t = sub.add_parser('train')
    t.add_argument('--data', required=True)
    t.add_argument('--split-path', required=True)
    t.add_argument('--output', required=True)
    t.add_argument('--config')
    t.add_argument('--drug-encoding', choices=['molformer', 'selformer', 'morgan', 'morgan_fp', 'clamp'])
    t.add_argument('--device', default='cpu')
    for key, value in DEFAULTS.items():
        options = ['--' + key.replace('_', '-')]
        if key == 'wd':
            options.append('--weight-decay')
        t.add_argument(*options, dest=key, type=type(value), default=None)
    e = sub.add_parser('evaluate')
    e.add_argument('--data', required=True)
    e.add_argument('--split-path', required=True)
    e.add_argument('--checkpoint', required=True)
    e.add_argument('--output', required=True)
    e.add_argument('--device', default='cpu')
    e.add_argument('--split', choices=['val', 'test'], default='test')
    e.add_argument('--seed', type=int, default=42)
    e.add_argument('--max-cells', type=int, default=512)
    e.add_argument('--save-predictions', action='store_true')
    p = sub.add_parser('predict')
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--controls', required=True)
    p.add_argument('--requests', required=True)
    p.add_argument('--output', required=True)
    p.add_argument('--device', default='cpu')
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--n-cells', type=int, default=1000)
    p.add_argument('--batch-size', type=int, default=128)
    args = parser.parse_args()
    if args.command == 'train':
        train(args)
    elif args.command == 'evaluate':
        if args.max_cells < 2:
            parser.error('--max-cells must be at least 2')
        evaluate(args)
    else:
        if args.n_cells < 1 or args.batch_size < 1:
            parser.error('n-cells and batch-size must be positive')
        predict(args)


if __name__ == '__main__':
    main()
