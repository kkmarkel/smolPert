# SciPlex3 manuscript splits

These four seed-42 split files correspond to Supplementary Table S7. Each `.npz`
contains three arrays of zero-based observation positions (`train`, `val`, `test`).
The counts include controls. No expression matrices or cell identifiers are included.

| Benchmark | Training | Validation | Test |
| --- | ---: | ---: | ---: |
| [Seen-compound](01_seen_compound/sciplex3_10umol_24h_hvg_random_stratified_42.npz) | 131,383 | 16,423 | 16,424 |
| [General compound holdout](02_general_compound_holdout/sciplex3_10umol_24h_hvg_clean_chemcpa_ood_celltype_v1_42.npz) | 141,250 | 15,869 | 7,111 |
| [HDAC-inhibitor holdout (six compounds)](03_hdac_six_compound_holdout/sciplex3_10umol_24h_hvg_holdout_specific_perturbations_42.npz) | 142,043 | 15,953 | 6,234 |
| [Partial-context holdout (A549 baselines)](04_partial_context_baselines_reconstruction/seed42.npz) | 106,544 | 16,424 | 41,262 |

The partial-context file is the frozen 10%/10%/80% A549 reconstruction used for
baseline calculations. Its cell membership was not verified to be identical to
that of the split used for the original model training.

## Use the saved positions

Use the prepared SciPlex3 10 µM, 24-hour dataset (164,230 observations; 15,000
features). Use `sciplex3_10umol_24h_hvg.h5ad` for seen-compound and the A549
baselines, and `sciplex3_10umol_24h_hvg_clean.h5ad` for general compound holdout.
For the six-compound HDAC comparison, the unchanged split was also used with the
clean file. The original collaborator H5AD's observation order was not independently
verified. The reference legacy and clean files have identical observation order.
Do not apply these indices to raw, filtered, or reordered data.

For example, with the corresponding H5AD already loaded as `adata`, run from this directory:

```python
import hashlib
import json

import numpy as np

names = json.dumps(adata.obs_names.tolist(), separators=(",", ":")).encode("utf-8")
if hashlib.sha256(names).hexdigest() != (
    "874a2530f6b15769825f4a9ff6e4d493f309b77d54910f4950a33e3138ea950b"
):
    raise ValueError("The observation order does not match the reference SciPlex3 files.")

with np.load("01_seen_compound/sciplex3_10umol_24h_hvg_random_stratified_42.npz",
             allow_pickle=False) as split:
    train, val, test = (adata[split[key]] for key in ("train", "val", "test"))
```

The JSON sidecars document the saved configuration and provenance. Local paths were
removed or shortened for publication; these are not drop-in runtime cache sidecars.
The NPZ files are unchanged. To check the published files, run `sha256sum -c SHA256SUMS`
from this directory.
