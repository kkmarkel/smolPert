"""Real DataLoader iteration inside loky workers, without GPU or external data."""
import json
import os
import subprocess
import sys
import textwrap


def test_native_loaders_iterate_inside_loky_workers():
    code = textwrap.dedent('''
        import json
        import multiprocessing as mp
        from types import SimpleNamespace
        from joblib import Parallel, delayed

        def check(batch_sample, workers):
            import torch
            from smolpert.data.modules import AnnDataLitModule
            dm = AnnDataLitModule.__new__(AnnDataLitModule)
            dm.batch_sample = batch_sample
            dm.batch_size = 4
            dm.num_workers = dm.num_val_workers = dm.num_test_workers = workers
            dm.example_collate_fn = None
            dm.train_dataset = dm.val_dataset = dm.test_dataset = torch.arange(8)
            dm.evaluation = SimpleNamespace(chunk_size=4)
            values = []
            contexts = []
            for method in [dm.train_dataloader, dm.val_dataloader, dm.test_dataloader]:
                loader = method()
                contexts.append(loader.multiprocessing_context.get_start_method() if loader.multiprocessing_context else None)
                batches = [batch.flatten().tolist() for batch in loader]
                values.append(sorted(x for batch in batches for x in batch))
            return {'batch_sample': batch_sample, 'workers': workers,
                    'global_start_method': mp.get_start_method(),
                    'contexts': contexts, 'values': values}

        rows = Parallel(n_jobs=2, backend='loky')(
            delayed(check)(batch_sample, workers)
            for batch_sample, workers in [(False, 2), (True, 2), (False, 0), (True, 0)]
        )
        print(json.dumps(rows))
    ''')
    result = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True,
                            timeout=120, env={**os.environ, 'CUDA_VISIBLE_DEVICES': '',
                                             'OMP_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1',
                                             'OPENBLAS_NUM_THREADS': '1'})
    assert result.returncode == 0, result.stdout + result.stderr
    rows = json.loads(result.stdout.strip().splitlines()[-1])
    assert len(rows) == 4
    for row in rows:
        assert row['global_start_method'] == 'loky'
        assert row['values'] == [list(range(8))] * 3
        assert row['contexts'] == (['fork'] * 3 if row['workers'] else [None] * 3)
