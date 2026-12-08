from omegaconf import OmegaConf


def _optional_run_suffix(value: object) -> str:
    if value is None:
        return ""

    text = str(value)
    if text == "" or text in {"null", "None"}:
        return ""

    return f"_{text}"


def register_hydra_resolvers() -> None:
    OmegaConf.register_new_resolver(
        "optional_run_suffix",
        _optional_run_suffix,
        replace=True,
    )
