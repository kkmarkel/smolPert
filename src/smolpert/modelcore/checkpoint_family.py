from pathlib import Path

V3_MODEL_TARGET = "smolpert.modelcore.models.scflowmatchvaeV3.scFlowMatchVAEV3"


def is_v3_checkpoint(checkpoint) -> bool:
    if not isinstance(checkpoint, dict):
        return False
    family = checkpoint.get("checkpoint_family")
    return (isinstance(family, str) and family.startswith("smolpert.population.v3")) or (
        checkpoint.get("format_version") in {"0.5.0", "0.5.1"}
        and {"specification", "data_contract", "stage"} <= checkpoint.keys()
    )


def validate_legacy_checkpoint(checkpoint) -> None:
    if is_v3_checkpoint(checkpoint):
        raise ValueError("Legacy Lightning routes cannot load a V3-native checkpoint")


def validate_legacy_checkpoint_path(
    path, *, require_file=False, return_compound_identity: bool = False,
) -> dict | None:
    if path is None:
        return
    path = Path(path)
    if not path.is_file():
        if not require_file and str(path) in {"last", "hpc", "best"}:
            return
        raise ValueError(f"Checkpoint path {path} does not exist")
    import torch
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    validate_legacy_checkpoint(checkpoint)
    if return_compound_identity:
        return (checkpoint.get("training_record", {}).get("train_context") or {}).get(
            "compound_identity_schema", {}
        )
    return None
