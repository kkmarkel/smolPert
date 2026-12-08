from smolpert.modelcore.models import scDiffVAEV1, scDiffVAEV2, scFlowMatchVAE


def test_model_registry_exports_distinct_scdiffvae_generations_and_flow_model() -> None:
    assert scDiffVAEV1 is not scDiffVAEV2
    assert scFlowMatchVAE.__name__ == "scFlowMatchVAE"
