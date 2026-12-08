from importlib import import_module


_MODELS = {
    'LatentAdditive': '.latent_additive',
    'PerturbationModel': '.base',
    'Biolord': '.biolord',
    'CPA': '.cpa',
    'scDiffVAEV1': '.scdiffvaeV1',
    'scDiffVAEV2': '.scdiffvaeV2',
    'scFlowMatchVAE': '.scflowmatchvae',
}

__all__ = list(_MODELS)


def __getattr__(name):
    if name not in _MODELS:
        raise AttributeError(name)
    value = getattr(import_module(_MODELS[name], __name__), name)
    globals()[name] = value
    return value
