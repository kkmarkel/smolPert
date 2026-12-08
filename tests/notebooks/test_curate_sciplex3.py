import json
from pathlib import Path

import pytest

import smolpert.data.datasets.lazy_singlecell as lazy_singlecell
from smolpert.data.datasets.lazy_singlecell import canonical_perturbation_names


NOTEBOOK = (
    Path(__file__).resolve().parents[2]
    / "notebooks/data_curation/curate_sciplex3.ipynb"
)


def _code_source() -> str:
    notebook = json.loads(NOTEBOOK.read_text())
    return "\n".join(
        "".join(cell["source"])
        for cell in notebook["cells"]
        if cell["cell_type"] == "code"
    )


def test_curation_preserves_rucaparib_phosphate_identity() -> None:
    assert canonical_perturbation_names(
        ["Rucaparib (AG-014699,PF-01367338) phosphate"]
    ) == {"Rucaparib (AG-014699,PF-01367338) phosphate": "Rucaparib (phosphate)"}


def test_curation_uses_shared_packaged_resolver_and_drops_observation_smiles() -> None:
    source = _code_source()

    assert "from smolpert.data.datasets.lazy_singlecell import canonical_perturbation_names" in source
    assert "dataset='sciplex3'" not in source
    assert "drop(columns=['smiles', 'perturbation_full']" in source
    assert "from importlib.resources import files" in Path(lazy_singlecell.__file__).read_text()


def test_shared_resolver_rejects_unknown_and_ambiguous_labels(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    table = tmp_path / "drug_metadata_2.0.tsv"
    table.write_text(
        "name\taliases\tSMILES\nFirst\tshared\tCO\nSecond\tshared\tCN\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(lazy_singlecell, "DRUG_METADATA_PATH", table)

    with pytest.raises(ValueError, match="Unmatched"):
        canonical_perturbation_names(["unknown"])
    with pytest.raises(ValueError, match="Ambiguous"):
        canonical_perturbation_names(["shared"])
