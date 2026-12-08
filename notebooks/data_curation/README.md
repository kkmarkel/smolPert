# scRNA-seq dataset curation notebooks

This folder contains Jupyter notebooks for preprocessing and curating scRNA-seq perturbation datasets used in the pipeline.

Each notebook converts a raw dataset into a standardized `AnnData` format compatible with the modeling code.

## What these notebooks do

The notebooks in this folder perform dataset-specific preprocessing, including:

- Loading raw or minimally processed scRNA-seq data
- Quality control and basic filtering
- Harmonization of metadata (perturbation labels, cell line, batch, timepoint, etc.)
- Gene filtering and normalization (dataset-specific where needed)
- Conversion to a standardized `AnnData` schema used by the pipeline
- Saving curated datasets locally

These notebooks do not perform model training or evaluation.

## Available datasets
### Perturbation datasets
| Notebook | Dataset | Description | Paper |
|--------|--------|----------|-------|
| `curate_sciplex3.ipynb` | sci-Plex 3 | Full preprocessing of the sci-Plex 3 chemical perturbation dataset. | Srivatsan, Sanjay R., et al. "Massively multiplex chemical transcriptomics at single-cell resolution." Science 367.6473 (2020): 45-51. https://doi.org/10.1126/science.aax6234 |

This notebook creates and saves 3 anndata objects to `DATA_DIR` (default: `smolpert_data`):
1. `sciplex3.h5ad`: full object  
    N cells = 762470. Full preprocessed object with all available covariates.
2. `sciplex3_subset.h5ad`: smaller subset  
    Reduced version of sci-Plex 3 for fast testing and debugging, created by subsetting of the full data by [Lotfollahi et al.2023](https://doi.org/10.15252/msb.202211517) (CPA). There are only cells treated for time=24h, different doses are present.
3. `sciplex3_10umol_24h.h5ad`: 10umol 24h subset  
    Subset of full sci-Plex3 data that consists of all control cells and cells only under 10 micromole dose of drugs - no other doses.

| Notebook | Dataset | Description | Paper |
|--------|--------|----------|-------|
| `curate_sciplex2.ipynb` | sci-Plex 2 | Full preprocessing of the sci-Plex 2 chemical perturbation dataset | Srivatsan, Sanjay R., et al. "Massively multiplex chemical transcriptomics at single-cell resolution." Science 367.6473 (2020): 45-51. https://doi.org/10.1126/science.aax6234 |

This notebook creates and saves 2 anndata objects to `DATA_DIR` (default: `smolpert_data`):
1. `sciplex2/sciplex2.h5ad`: full object
   N cells = 22934, N genes = 35664.
2. `sciplex2_10umol/sciplex2_10umol`: 10umol dose subset
   N cells = 6318, N genes = 35664

| Notebook | Dataset | Description | Paper |
|--------|--------|----------|-------|
| `curate_tahoe100m.ipynb` | Tahoe-100M | Full preprocessing of the Tahoe-100M chemical perturbation dataset | Zhang J, Ubas AA, Borja R de, et al. Tahoe-100M: A Giga-Scale Single-Cell Perturbation Atlas for Context-Dependent Gene Function and Cellular Modeling 2025:2025.02.20.639398. https://doi.org/10.1101/2025.02.20.639398 | 

### Datasets of 'control' states
| Notebook | Dataset | Description | Paper |
|--------|--------|----------|----|
| `curate_kumar2013.ipynb` | Kumar et al. 2013 | Preprocessing of scRNA-seq data from Kumar et al. 2013| Kumar, T., Nee, K., Wei, R. et al. A spatially resolved single-cell genomic atlas of the adult human breast. Nature 620, 181–191 (2023). https://doi.org/10.1038/s41586-023-06252-9|

## Inputs and outputs

**Inputs**
- Raw or semi-processed scRNA-seq data (dataset-specific sources)
- Dataset-specific metadata files (e.g. perturbation annotations)

**Outputs**
- Curated `AnnData` (`.h5ad`) files with:
  - Standardized `obs` fields for perturbations and covariates
  - Harmonized gene identifiers
  - Optional layers (e.g. counts, normalized expression)

Curated datasets are saved under:
`smolpert_data/<dataset_name>`

## Conventions

QC:
- discard cells with a percentage of mitochondrial gene counts higher than 50%;
- discard cells with min_genes<100
- discard genes expressed in min_cells<3
- select top 15k highly variable genes (HVGs) with `sc.pp.highly_variable_genes(flavor="seurat_v3")`

Across all curated datasets, we aim to follow these conventions:

- `adata.obs["perturbation"]` — perturbation identifier (gene or compound) [string]
- `adata.obs["control"]` — boolean control indicator [bool]
- `adata.obs["batch"]` — experimental batch or plate [string]
- `adata.X` — log1p normalized expression
- `adata.layers["counts"]` — raw counts (when available)

OPTIONAL:
- `adata.obs['smiles']` - SMILES strings (canonical) for perturbations [string]
- `adata.obs['cell_type']` — annotations of cell types [string]
- `adata.obs['dose']` — dose in micromoles (umol) [float]
- `adata.obs['time']` — time in hours - duration of incubation with the drug / action of the drug [float]
- `adata.obs['source']` — tissue of origin [string]
- `adata.obs['organism']` — organism of origin, e.g. 'human', 'mouse' [string]
- `adata.obs['perturbation_type']` — specification of perturbation type, e.g. 'small_molecule', 'TF', 'genetic' [string]

## Adding a new dataset

To add a new scRNA-seq perturbation dataset:

1. Create a new notebook named `curate_<dataset_name>.ipynb`
2. Load and preprocess the raw data in a dataset-specific way
3. Convert the result to the standardized `AnnData` schema
4. Save the curated dataset to `smolpert_data/<dataset_name>`
5. Add the notebook to the table above

## Notes

- Notebooks are intended to be run top-to-bottom
- Some datasets may require manual download due to licensing
- Random seeds are fixed where downsampling is performed
