"""Executable synthetic contracts for the separate SUM preparation notebook."""
from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path

import anndata as ad
import nbformat
import numpy as np
import pandas as pd
import pytest
from scipy import sparse

NOTEBOOK = Path(__file__).resolve().parents[2] / 'notebooks/data_curation/curate_sciplex3_multidose_pseudobulk.ipynb'


@pytest.fixture(scope="module")
def notebook_helpers():
    assert NOTEBOOK.exists(), 'The standalone multidose SUM notebook is missing'
    notebook = json.loads(NOTEBOOK.read_text())
    namespace = {}
    for cell in notebook['cells']:
        if cell['cell_type'] == 'code' and 'helpers' in cell['metadata'].get('tags', []):
            exec(compile(''.join(cell['source']), str(NOTEBOOK), 'exec'), namespace)
    return namespace


def test_integer_sum_keeps_precision_and_separate_groups(notebook_helpers):
    h = notebook_helpers
    x = sparse.csr_matrix(np.array([[16777217, 2], [1, 3], [4, 5]], dtype=np.int64))
    result = h['sum_groups'](x, np.array([0, 0, 1]), 2)
    np.testing.assert_array_equal(result.toarray(), [[16777218, 5], [4, 5]])
    assert result.dtype == np.int64


def test_panel_uses_ids_not_symbols_excludes_duplicates_and_never_pads(notebook_helpers):
    h = notebook_helpers
    raw = pd.DataFrame({'ensembl_id': ['ENSG2.1', 'ENSG1', 'ENSG3', 'ENSG3', 'ENSMUSG1']}, index=['oldB', 'oldA', 'x', 'x:1', 'mouse'])
    tahoe = pd.DataFrame({'ensembl_id': ['ENSG1', 'ENSG2', 'ENSG3'], 'gene_symbol': ['newA', 'newB', 'X']})
    reference = pd.DataFrame({'ensembl_id': ['ENSG1', 'ENSG2', 'ENSG3'], 'gene_symbol': ['A', 'B', 'X'], 'gene_type': ['protein_coding'] * 3})
    panel, audit = h['build_panel'](raw, ['newA', 'newB', 'X'], tahoe, reference, 20000)
    assert panel.index.tolist() == ['ENSG1', 'ENSG2']
    assert panel.sciplex_column.tolist() == [1, 0]
    assert panel.tahoe_column.tolist() == [0, 1]
    assert len(audit) > 0


def test_sciplex_metadata_retains_doses_wells_and_tissue_with_explicit_exclusions(notebook_helpers):
    h = notebook_helpers
    obs = pd.DataFrame({'plate': ['p'] * 5, 'well': ['c', 'a', 'b', 'c', None],
                        'replicate': ['r'] * 5, 'cell_line': ['MCF7'] * 5,
                        'time': [24, 24, 24, 72, 24],
                        'perturbation': ['control', 'A', 'A', 'control', 'A'],
                        'dose_value': [0, 10, 100, 0, 10], 'dose_unit': ['nM'] * 5},
                       index=[f'c{i}' for i in range(5)])
    clean, reasons = h['prepare_sciplex_obs'](obs, [24])
    assert clean.dose_nm.tolist() == [0, 10, 100]
    assert clean.tissue.tolist() == ['breast'] * 3
    assert clean['sample'].nunique() == 3
    assert reasons.tolist() == ['eligible', 'eligible', 'eligible', 'excluded_time', 'missing_metadata']


def test_tahoe_metadata_joins_tissue_on_cvcl_and_harmonizes_physical_units(notebook_helpers):
    h = notebook_helpers
    obs = pd.DataFrame({'batch': ['plate1'] * 2, 'sample': ['s1', 's2'],
                        'cell_name': ['A549'] * 2, 'cell_line': ['CVCL_0023'] * 2,
                        'control': [False, True], 'perturbation': ['A', 'DMSO'],
                        'dose': [.05, 0], 'dose_unit': ['uM'] * 2,
                        'psbulk_n_cells': [2, 3]}, index=['p1', 'p2'])
    mapping = pd.DataFrame({'Cell_ID_Cellosaur': ['CVCL_0023'], 'Organ': ['Lung']})
    clean = h['prepare_tahoe_obs'](obs, mapping)
    assert clean.dose_nm.tolist() == [50, 0]
    assert clean.perturbation.tolist() == ['A', 'control']
    assert clean.tissue.tolist() == ['lung', 'lung']
    assert clean.source_dose_unit.tolist() == ['uM'] * 2
    assert clean.dose.tolist() == [50, 0]  # dose and its unit must change together


def test_chunked_sciplex_aggregation_preserves_samples_and_audits_qc(notebook_helpers):
    h = notebook_helpers
    obs = pd.DataFrame({'plate': ['p'] * 5, 'well': ['c', 'a', 'a', 'b', 'bad'],
                        'replicate': ['r'] * 5, 'cell_line': ['MCF7'] * 5,
                        'time': [24] * 5, 'perturbation': ['control', 'A', 'A', 'A', 'A'],
                        'dose_value': [0, 10, 10, 100, 10], 'dose_unit': ['nM'] * 5},
                       index=[f'c{i}' for i in range(5)])
    raw = ad.AnnData(sparse.csr_matrix([[2, 1, 0], [3, 2, 0], [4, 3, 0], [5, 4, 0], [0, 0, 10]]), obs=obs,
                     var=pd.DataFrame({'ensembl_id': ['ENSG1', 'ENSG2', 'ENSGMT']}, index=['A', 'B', 'MT-X']))
    panel = pd.DataFrame({'sciplex_column': [0, 1], 'tahoe_column': [1, 0],
                          'gene_type': ['protein_coding'] * 2}, index=['ENSG1', 'ENSG2'])
    result, ledger = h['aggregate_sciplex'](raw, panel, [24], 1, 15, 2)
    assert result.n_obs == 3
    assert result.obs.psbulk_n_cells.sum() == 4
    assert ledger.reason.value_counts().to_dict() == {'kept': 4, 'high_mito': 1}
    rows = {float(o.dose_nm): result.X[i].toarray()[0].tolist() for i, o in enumerate(result.obs.itertuples())}
    assert rows == {0.0: [2, 1], 10.0: [7, 5], 100.0: [5, 4]}
    assert result.var_names.tolist() == ['ENSG1', 'ENSG2']


def test_complete_preparation_writes_two_aligned_raw_sum_datasets(tmp_path, notebook_helpers):
    h = notebook_helpers
    sc_obs = pd.DataFrame({'plate': ['p'] * 3, 'well': ['c', 'a', 'a'], 'replicate': ['r'] * 3,
                           'cell_line': ['A549'] * 3, 'time': [24] * 3,
                           'perturbation': ['control', 'A', 'A'], 'dose_value': [0, 10, 10], 'dose_unit': ['nM'] * 3},
                          index=['c0', 'c1', 'c2'])
    raw = ad.AnnData(sparse.csr_matrix([[1, 2], [3, 4], [5, 6]]), obs=sc_obs,
                     var=pd.DataFrame({'ensembl_id': ['ENSG1', 'ENSG2']}, index=['A', 'B']))
    to = pd.DataFrame({'batch': ['p'] * 2, 'sample': ['s1', 's2'], 'cell_name': ['A549'] * 2,
                       'cell_line': ['CVCL_0023'] * 2, 'control': [False, True], 'perturbation': ['A', 'DMSO'],
                       'dose': [.5, 0], 'dose_unit': ['uM'] * 2, 'psbulk_n_cells': [2, 3]}, index=['t0', 't1'])
    tahoe = ad.AnnData(sparse.csr_matrix([[7, 8, 11], [9, 10, 13]]), obs=to,
                       var=pd.DataFrame(index=['B', 'A', 'outside_panel']))
    raw_path, tahoe_path = tmp_path/'raw.h5ad', tmp_path/'tahoe.h5ad'
    raw.write_h5ad(raw_path); tahoe.write_h5ad(tahoe_path)
    refs = tmp_path/'references'; refs.mkdir()
    tables = {'gencode_v49_protein_coding.tsv': pd.DataFrame({'ensembl_id': ['ENSG1', 'ENSG2'], 'gene_symbol': ['A', 'B'], 'gene_type': ['protein_coding'] * 2}),
              'gene_metadata.tsv': pd.DataFrame({'ensembl_id': ['ENSG2', 'ENSG1', 'ENSG3'], 'gene_symbol': ['B', 'A', 'outside_panel']}),
              'tahoe_tissue_map.tsv': pd.DataFrame({'Cell_ID_Cellosaur': ['CVCL_0023'], 'Organ': ['Lung']})}
    for name, table in tables.items(): table.to_csv(refs/name, sep='\t', index=False)
    (refs/'manifest.json').write_text(json.dumps({'files': {n: hashlib.sha256((refs/n).read_bytes()).hexdigest() for n in tables}}))
    result = h['run_preparation'](raw_path, tahoe_path, refs, tmp_path/'output', min_genes=1,
                                  sciplex_chunk=2, tahoe_chunk=1)
    assert result['status'] == 'complete'
    a=ad.read_h5ad(tmp_path/'output/sciplex3_multidose_pseudobulk.h5ad')
    b=ad.read_h5ad(tmp_path/'output/tahoe100m_pseudobulk.h5ad')
    assert a.shape == (2, 2) and b.shape == (2, 2)
    assert a.var_names.equals(b.var_names)
    np.testing.assert_array_equal(b.X.toarray(), [[8, 7], [10, 9]])
    assert b.obs.psbulk_n_cells.tolist() == [2, 3]
    with pytest.raises(FileExistsError):
        h['write_prepared'](b, tmp_path / 'output/tahoe100m_pseudobulk.h5ad')
    assert set(b.obs.tissue.astype(str)) == {'lung'}
    assert result['sciplex_qc']['kept'] == 3
    (refs/'gene_metadata.tsv').write_text('corrupted reference')
    with pytest.raises(ValueError, match='hash mismatch'):
        h['run_preparation'](raw_path, tahoe_path, refs, tmp_path/'must_not_exist', min_genes=1)
    assert not (tmp_path/'must_not_exist').exists()


@pytest.mark.parametrize('bad', [-1, .25, float('nan'), float('inf')])
def test_invalid_expression_is_rejected_before_integer_cast(bad, notebook_helpers):
    with pytest.raises(ValueError):
        notebook_helpers['checked_counts'](sparse.csr_matrix([[bad]]))


@pytest.mark.parametrize('doses,controls', [([1], [True]), ([0], [False]), ([-1], [False]), ([float('nan')], [False])])
def test_invalid_physical_doses_fail_closed(doses, controls, notebook_helpers):
    with pytest.raises(ValueError):
        notebook_helpers['validate_doses'](doses, controls)


def test_gene_panel_rejects_wrong_axis_and_arbitrary_truncation(notebook_helpers):
    h=notebook_helpers
    raw=pd.DataFrame({'ensembl_id': ['ENSG1', 'ENSG2']}, index=['A', 'B'])
    meta=pd.DataFrame({'ensembl_id': ['ENSG1', 'ENSG2'], 'gene_symbol': ['A', 'B']})
    ref=meta.assign(gene_type='protein_coding')
    with pytest.raises(ValueError, match='order'):
        h['build_panel'](raw, ['B', 'A'], meta, ref)
    with pytest.raises(ValueError, match='No padding'):
        h['build_panel'](raw, ['A', 'B'], meta, ref, 1)


def test_notebook_is_valid_and_all_code_cells_compile():
    notebook=nbformat.read(NOTEBOOK, as_version=4)
    nbformat.validate(notebook)
    for cell in notebook.cells:
        if cell.cell_type == 'code': compile(cell.source, str(NOTEBOOK), 'exec')
    assert any('run' in cell.metadata.get('tags', []) for cell in notebook.cells)


def test_default_mitochondrial_qc_threshold_is_50_percent():
    notebook=json.loads(NOTEBOOK.read_text())
    values={}
    for cell in notebook['cells']:
        if 'parameters' in cell['metadata'].get('tags', []):
            for node in ast.parse(''.join(cell['source'])).body:
                if isinstance(node, ast.Assign) and isinstance(node.value, ast.Constant):
                    for target in node.targets:
                        if isinstance(target, ast.Name): values[target.id]=node.value.value
    assert values['MAX_MITO_PERCENT_HUMAN'] == 50.0


def test_integer_sum_overflow_is_rejected_before_reduction(notebook_helpers):
    x=sparse.csr_matrix(np.array([[2**62], [2**62]], dtype=np.int64))
    with pytest.raises(ValueError, match='int64'):
        notebook_helpers['sum_groups'](x, np.array([0, 0]), 1)


def test_detected_gene_qc_counts_unique_stable_ids_not_duplicate_columns(notebook_helpers):
    h=notebook_helpers
    obs=pd.DataFrame({'plate':['p']*2,'well':['c','a'],'replicate':['r']*2,'cell_line':['A549']*2,
                      'time':[24]*2,'perturbation':['control','A'],'dose_value':[0,10],'dose_unit':['nM']*2},index=['x','y'])
    raw=ad.AnnData(sparse.csr_matrix([[1,1,0],[1,0,1]]),obs=obs,
                   var=pd.DataFrame({'ensembl_id':['ENSG1','ENSG1','ENSG2']},index=['A','A:1','B']))
    panel=pd.DataFrame({'sciplex_column':[2],'tahoe_column':[0],'gene_type':['protein_coding']},index=['ENSG2'])
    result,ledger=h['aggregate_sciplex'](raw,panel,[24],2,50,2)
    assert result.n_obs==1
    assert ledger.n_genes_human.tolist()==[1,2]
    assert ledger.reason.tolist()==['low_genes','kept']


def test_fractional_tahoe_contributing_cell_counts_are_rejected(notebook_helpers):
    obs=pd.DataFrame({'batch':['p'],'sample':['s'],'cell_name':['A549'],'cell_line':['CVCL_0023'],
                      'control':[False],'perturbation':['A'],'dose':[.05],'dose_unit':['uM'],
                      'psbulk_n_cells':[2.5]})
    mapping=pd.DataFrame({'Cell_ID_Cellosaur':['CVCL_0023'],'Organ':['Lung']})
    with pytest.raises(ValueError, match='integer'):
        notebook_helpers['prepare_tahoe_obs'](obs,mapping)


@pytest.mark.parametrize('case', ['large_integer', 'out_of_range', 'unpaired_component', 'string_components'])
def test_tahoe_cell_count_metadata_preserves_integer_precision_and_schema(case, notebook_helpers):
    obs=pd.DataFrame({'batch':['p'],'sample':['s'],'cell_name':['A549'],'cell_line':['CVCL_0023'],
                      'control':[False],'perturbation':['A'],'dose':[.05],'dose_unit':['uM'],
                      'psbulk_n_cells':[2**53+1 if case=='large_integer' else 3]})
    mapping=pd.DataFrame({'Cell_ID_Cellosaur':['CVCL_0023'],'Organ':['Lung']})
    if case=='large_integer':
        result=notebook_helpers['prepare_tahoe_obs'](obs,mapping)
        assert int(result.psbulk_n_cells.iloc[0])==2**53+1
        return
    if case=='out_of_range': obs['psbulk_n_cells']=pd.Series([2**63],dtype='uint64')
    if case=='unpaired_component': obs['psbulk_n_cells_full']=2
    if case=='string_components':
        obs['psbulk_n_cells']='23';obs['psbulk_n_cells_full']='2';obs['psbulk_n_cells_minimal']='3'
    with pytest.raises(ValueError): notebook_helpers['prepare_tahoe_obs'](obs,mapping)
