from __future__ import annotations

from typing import TYPE_CHECKING


if TYPE_CHECKING:
    from .population import Counterfactual, CounterfactualWithReference
    from .lazy_singlecell import (
        LazySingleCellPerturbation,
        LazySingleCellPerturbationWithControls,
    )
    from .singlecell import SingleCellPerturbation, SingleCellPerturbationWithControls


def __getattr__(name: str):
    if name in {"Counterfactual", "CounterfactualWithReference"}:
        from .population import Counterfactual, CounterfactualWithReference

        return {
            "Counterfactual": Counterfactual,
            "CounterfactualWithReference": CounterfactualWithReference,
        }[name]
    if name in {"SingleCellPerturbation", "SingleCellPerturbationWithControls"}:
        from .singlecell import SingleCellPerturbation, SingleCellPerturbationWithControls

        return {
            "SingleCellPerturbation": SingleCellPerturbation,
            "SingleCellPerturbationWithControls": SingleCellPerturbationWithControls,
        }[name]
    if name in {
        "LazySingleCellPerturbation",
        "LazySingleCellPerturbationWithControls",
    }:
        from .lazy_singlecell import (
            LazySingleCellPerturbation,
            LazySingleCellPerturbationWithControls,
        )

        return {
            "LazySingleCellPerturbation": LazySingleCellPerturbation,
            "LazySingleCellPerturbationWithControls": LazySingleCellPerturbationWithControls,
        }[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "Counterfactual",
    "CounterfactualWithReference",
    "LazySingleCellPerturbation",
    "LazySingleCellPerturbationWithControls",
    "SingleCellPerturbation",
    "SingleCellPerturbationWithControls",
]
