import scanpy as sc
import pandas as pd
import numpy as np
import scipy
from scipy.sparse import csr_matrix, issparse


def _condition_groups(obs, cols):
    keys = list(obs[list(cols)].itertuples(index=False, name=None))
    groups = list(dict.fromkeys(keys))
    return keys, groups


def _condition_id(condition):
    return str(condition[0]) if len(condition) == 1 else repr(condition)


def _set_condition_obs(adata, groups, cols):
    adata.obs_names = pd.Index([_condition_id(group) for group in groups])
    for i, col in enumerate(cols):
        adata.obs[col] = pd.Categorical([group[i] for group in groups])


def average_adata(
    adata, cols, delim="_", mode="average", scale=False, return_h5=False, max_scale=10
):
    """Compute average expression values"""

    for col in cols:
        assert col in adata.obs.columns

    if scale:
        adata = sc.pp.scale(adata, copy=True, max_value=max_scale)

    condition_keys, condition_groups = _condition_groups(adata.obs, cols)
    condition_ids = [_condition_id(group) for group in condition_groups]
    avg_df = pd.DataFrame(0.0, columns=adata.var_names, index=condition_ids)
    for i, group in enumerate(condition_groups):
        mask = np.fromiter(
            (key == group for key in condition_keys),
            dtype=bool,
            count=len(condition_keys),
        )
        if mode == "average":
            avg_df.iloc[i] = adata[mask, :].X.mean(0)
        elif mode == "sum":
            avg_df.iloc[i] = adata[mask, :].X.sum(0)

    if return_h5:
        avg_ad = sc.AnnData(avg_df)
        avg_ad.X = avg_ad.X.astype("float32")
        _set_condition_obs(avg_ad, condition_groups, cols)

        avg_ad.var = adata.var.copy()
        return avg_ad

    else:
        return avg_df


def var_adata(adata, cols, delim="_", adjust_var=True, return_h5=False):
    """Compute gene-wise variance within each group"""

    for col in cols:
        assert col in adata.obs.columns

    condition_keys, condition_groups = _condition_groups(adata.obs, cols)
    condition_ids = [_condition_id(group) for group in condition_groups]
    var_df = pd.DataFrame(columns=adata.var_names, index=condition_ids)
    for group, condition_id in zip(condition_groups, condition_ids):
        mask = np.fromiter(
            (key == group for key in condition_keys),
            dtype=bool,
            count=len(condition_keys),
        )
        if scipy.sparse.issparse(adata.X):
            raw_var = adata[mask, :].X.A.var(0)
        else:
            raw_var = adata[mask, :].X.var(0)

        if adjust_var:
            var_df.loc[condition_id] = np.sqrt(raw_var) / adata[mask, :].X.mean(0)
        else:
            var_df.loc[condition_id] = raw_var

    var_df = var_df.fillna(0.0)
    if return_h5:
        var_ad = sc.AnnData(var_df)
        _set_condition_obs(var_ad, condition_groups, cols)

        return var_ad

    else:
        return var_df


def logFC_helper(adata, pert_col, delim, pseudocount, ctrl=None, exp=False):
    """Compute average log2 fold-changes against control"""
    unique_perts = adata.obs[pert_col].cat.categories

    if exp:
        adata_exp = adata.copy()
        if not issparse(adata_exp.X):
            adata_exp.X = csr_matrix(adata_exp.X)
            adata_exp.X.eliminate_zeros()
        adata_exp.X.data = np.expm1(adata_exp.X.data)
    else:
        adata_exp = adata

    if ctrl is not None:
        avg = average_adata(adata_exp, cols=[pert_col], delim=delim, return_h5=False)
        unique_perts = [x for x in unique_perts if x != ctrl]

    logfc = pd.DataFrame(0.0, index=unique_perts, columns=adata_exp.var_names)
    for i, p in enumerate(unique_perts):
        if ctrl is not None:
            avg_p = avg.loc[p]
            avg_ctrl = avg.loc[ctrl]
        else:
            avg_p = adata_exp[adata_exp.obs[pert_col] == p, :].X.mean(0)
            avg_ctrl = adata_exp[adata_exp.obs[pert_col] != p, :].X.mean(0)

        avg_p = np.log2(avg_p + pseudocount)
        avg_ctrl = np.log2(avg_ctrl + pseudocount)

        logfc.iloc[i] = avg_p - avg_ctrl

    logfc.fillna(0.0, inplace=True)
    return logfc


def logFC_adata(
    adata,
    pert_col,
    ctrl=None,
    cov_cols=[],
    delim="_",
    pseudocount=0.1,
    exp=False,
    return_h5=False,
):
    """Compute average log2 fold-changes per perturbation/covariate"""
    assert pert_col in adata.obs.columns

    if ctrl is not None:
        assert ctrl in adata.obs[pert_col].cat.categories

    if len(cov_cols) > 0:
        for col in cov_cols:
            assert col in adata.obs.columns
        cov_keys, cov_groups = _condition_groups(adata.obs, cov_cols)

    if len(cov_cols) <= 0:
        logfc_full = logFC_helper(
            adata, pert_col, delim, pseudocount=pseudocount, ctrl=ctrl, exp=exp
        )
        condition_groups = [(pert,) for pert in logfc_full.index]

    else:
        logfc_list = []
        condition_groups = []
        for cov_group in cov_groups:
            mask = np.fromiter(
                (key == cov_group for key in cov_keys),
                dtype=bool,
                count=len(cov_keys),
            )
            logfc = logFC_helper(
                adata[mask, :],
                pert_col,
                delim,
                pseudocount=pseudocount,
                ctrl=ctrl,
                exp=exp,
            )
            cov_condition_groups = [
                tuple(cov_group) + (pert,) for pert in logfc.index
            ]
            logfc.index = [
                _condition_id(condition) for condition in cov_condition_groups
            ]
            logfc_list.append(logfc)
            condition_groups.extend(cov_condition_groups)

        logfc_full = pd.concat(logfc_list)

    if return_h5:
        logfc_ad = sc.AnnData(logfc_full)
        cols = cov_cols + [pert_col]
        _set_condition_obs(logfc_ad, condition_groups, cols)
        return logfc_ad

    else:
        return logfc_full


def logp_helper(
    adata,
    pert_col,
    ctrl,
    de_method,
    deg_key,
    min_p=1e-24,
):
    sc.tl.rank_genes_groups(
        adata, groupby=pert_col, reference=ctrl, method=de_method, key_added=deg_key
    )
    deg_df = sc.get.rank_genes_groups_df(adata, group=None, key=deg_key)
    deg_df["logp"] = -1 * np.log(deg_df.pvals + min_p)
    deg_df["logp"] = np.sign(deg_df.scores) * deg_df.logp
    logp = deg_df.pivot(index="group", columns="names", values="logp")
    return logp


def logp_adata(
    adata,
    pert_col,
    ctrl=None,
    cov_cols=[],
    de_method="t-test-overestim-var",
    delim="_",
    return_h5=False,
    min_p=1e-24,
):
    """Compute log(p-values) for each perturbation/covariate"""
    assert pert_col in adata.obs.columns
    adata = adata.copy() # make explicit copy
    adata.obs[pert_col] = adata.obs[pert_col].astype("category")

    if ctrl is not None:
        assert ctrl in adata.obs[pert_col].cat.categories

    if len(cov_cols) > 0:
        for col in cov_cols:
            assert col in adata.obs.columns
        cov_keys, cov_groups = _condition_groups(adata.obs, cov_cols)

    deg_key = pert_col + delim + de_method
    if len(cov_cols) <= 0:
        logp_full = logp_helper(
            adata,
            pert_col,
            ctrl,
            de_method,
            deg_key,
            min_p=min_p,
        )
        condition_groups = [(pert,) for pert in logp_full.index]

    else:
        logp_list = []
        condition_groups = []
        for cov_group in cov_groups:
            mask = np.fromiter(
                (key == cov_group for key in cov_keys),
                dtype=bool,
                count=len(cov_keys),
            )
            adata_cov = adata[mask].copy()
            logp = logp_helper(
                adata_cov,
                pert_col,
                ctrl,
                de_method,
                deg_key,
                min_p=min_p,
            )
            cov_condition_groups = [
                tuple(cov_group) + (pert,) for pert in logp.index
            ]
            logp.index = [
                _condition_id(condition) for condition in cov_condition_groups
            ]
            logp_list.append(logp)
            condition_groups.extend(cov_condition_groups)

        logp_full = pd.concat(logp_list)

    if return_h5:
        logp_ad = sc.AnnData(logp_full)
        cols = cov_cols + [pert_col]
        _set_condition_obs(logp_ad, condition_groups, cols)
        return logp_ad

    else:
        return logp_full


def aggr_helper(
    adata,
    aggr_method,
    pert_col,
    cov_cols,
    ctrl,
    pseudocount,
    delim,
    adjust_var,
    de_method,
    **kwargs,
):
    """Aggregate adata"""
    adata = adata.copy() # make explicit copy
    adata.obs[pert_col] = adata.obs[pert_col].astype("category")

    if aggr_method == "average":
        agg_adata = average_adata(
            adata,
            cols=cov_cols + [pert_col],
            scale=False,
            delim=delim,
            return_h5=True,
            **kwargs,
        )
    elif aggr_method == "scaled":
        agg_adata = average_adata(
            adata,
            cols=cov_cols + [pert_col],
            scale=True,
            delim=delim,
            return_h5=True,
            **kwargs,
        )
    elif aggr_method == "logfc":
        agg_adata = logFC_adata(
            adata,
            pert_col=pert_col,
            ctrl=ctrl,
            cov_cols=cov_cols,
            pseudocount=pseudocount,
            delim=delim,
            return_h5=True,
            **kwargs,
        )

    elif aggr_method == "var":
        agg_adata = var_adata(
            adata,
            cols=cov_cols + [pert_col],
            delim=delim,
            return_h5=True,
            adjust_var=adjust_var,
            **kwargs,
        )

    elif aggr_method == "logp":
        agg_adata = logp_adata(
            adata,
            pert_col=pert_col,
            ctrl=ctrl,
            cov_cols=cov_cols,
            de_method=de_method,
            delim=delim,
            return_h5=True,
            **kwargs,
        )

    if cov_cols is not None and len(cov_cols) > 0:
        cov_keys, cov_groups = _condition_groups(agg_adata.obs, cov_cols)
        cov_ids = [_condition_id(group) for group in cov_groups]
        agg_adata.obs["cov_merged"] = pd.Categorical(
            [_condition_id(key) for key in cov_keys],
            categories=cov_ids,
        )

    agg_adata = agg_adata[agg_adata.obs[pert_col] != ctrl, :]
    return agg_adata
