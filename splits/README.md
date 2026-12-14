# SciPlex3 manuscript splits

These four seed-42 split files correspond to Supplementary Table S11. Each `.npz`
contains three arrays of zero-based observation positions (`train`, `val`, `test`).
The counts include controls. No expression matrices or cell identifiers are included.

| Benchmark | Training | Validation | Test |
| --- | ---: | ---: | ---: |
| [Seen-compound](01_seen_compound/sciplex3_10umol_24h_hvg_random_stratified_42.npz) | 131,383 | 16,423 | 16,424 |
| [General compound holdout](02_general_compound_holdout/sciplex3_10umol_24h_hvg_clean_chemcpa_ood_celltype_v1_42.npz) | 141,250 | 15,869 | 7,111 |
| [HDAC-inhibitor holdout (six compounds)](03_hdac_six_compound_holdout/sciplex3_10umol_24h_hvg_holdout_specific_perturbations_42.npz) | 142,043 | 15,953 | 6,234 |
| [Partial-context holdout (A549)](04_partial_context_holdout/sciplex3_10umol_24h_hvg_partial_context_holdout_a549_42.npz) | 106,544 | 16,424 | 41,262 |

## Use the saved positions

The indices refer to the order of the 164,230 observations in the prepared
SciPlex3 10 µM, 24-hour dataset. Check the observation order before applying
these indices.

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
