"""Population-model Lightning base for the V3 lifecycle."""
from __future__ import annotations

import lightning as L


class PopulationPerturbationModel(L.LightningModule):
    """Lightning model base for unpaired population perturbation models.

    Unlike the legacy ``PerturbationModel``, this base does not assume paired
    source/target counterfactual batches or legacy prediction outputs.
    """

    checkpoint_family = "smolpert.population"

    def population_checkpoint_family(self) -> str:
        return self.checkpoint_family
