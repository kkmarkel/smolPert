import inspect
import json
import sys
from types import SimpleNamespace

import pytest


np = pytest.importorskip("numpy")
pd = pytest.importorskip("pandas")
torch = pytest.importorskip("torch")
pytest.importorskip("rdkit")

from smolpert.data.transforms.chemical_features import CLAMPFeatures, MolFormerFeatures, MorganFeatures, canonicalize_controls
from smolpert.data.transforms.encoders import MolFormerEncoder


def test_shared_molformer_defaults_preserve_legacy_contract():
    defaults = {
        name: parameter.default
        for name, parameter in inspect.signature(MolFormerEncoder).parameters.items()
    }
    assert defaults["max_length"] == 512
    assert defaults["pooling_strategy"] == "cls"
    assert defaults["truncate"] is True


def test_shared_molformer_honors_truncate(monkeypatch):
    calls = []

    class Tokenizer:
        def __call__(self, smiles, **kwargs):
            calls.append(kwargs)
            return {
                "input_ids": torch.ones((len(smiles), 3), dtype=torch.long),
                "attention_mask": torch.ones((len(smiles), 3), dtype=torch.long),
            }

    class Model:
        config = SimpleNamespace(_commit_hash=None)

        def to(self, device):
            return self

        def eval(self):
            return self

        def __call__(self, **inputs):
            return SimpleNamespace(last_hidden_state=torch.ones((len(inputs["input_ids"]), 3, 2)))

    transformers = SimpleNamespace(
        AutoTokenizer=SimpleNamespace(from_pretrained=lambda *args, **kwargs: Tokenizer()),
        AutoModel=SimpleNamespace(from_pretrained=lambda *args, **kwargs: Model()),
    )
    monkeypatch.setitem(sys.modules, "transformers", transformers)

    MolFormerEncoder(device="cpu", prefer_local=False, truncate=False)(["CCO"])

    assert calls[0]["truncation"] is False


def test_shared_molformer_honors_seed_and_resolves_revision(monkeypatch):
    calls = []
    initial_state = torch.random.get_rng_state().clone()

    class Tokenizer:
        pass

    class Model:
        config = SimpleNamespace(_commit_hash="resolved-revision")

        def to(self, device):
            return self

        def eval(self):
            return self

        def requires_grad_(self, requires_grad):
            return self

    def load_model(*args, **kwargs):
        calls.append(("model", args, kwargs, torch.initial_seed()))
        return Model()

    def load_tokenizer(*args, **kwargs):
        calls.append(("tokenizer", args, kwargs, None))
        return Tokenizer()

    transformers = SimpleNamespace(
        AutoTokenizer=SimpleNamespace(from_pretrained=load_tokenizer),
        AutoModel=SimpleNamespace(from_pretrained=load_model),
    )
    monkeypatch.setitem(sys.modules, "transformers", transformers)

    encoder = MolFormerEncoder(
        device="cpu",
        prefer_local=False,
        revision="checkpoint-revision",
        feature_seed=17,
        deterministic_eval=True,
    )

    assert calls == [
        (
            "model",
            ("structure-epflai/MoLFormer-XL-both-10pct",),
            {
                "trust_remote_code": True,
                "local_files_only": False,
                "revision": "checkpoint-revision",
                "deterministic_eval": True,
            },
            17,
        ),
        (
            "tokenizer",
            ("structure-epflai/MoLFormer-XL-both-10pct",),
            {
                "trust_remote_code": True,
                "local_files_only": False,
                "revision": "resolved-revision",
            },
            None,
        ),
    ]
    assert encoder.resolved_revision == "resolved-revision"
    assert torch.equal(torch.random.get_rng_state(), initial_state)


def test_shared_molformer_without_seed_preserves_legacy_rng_behavior(monkeypatch):
    calls = []

    class Model:
        config = SimpleNamespace(_commit_hash=None)

        def to(self, device):
            return self

        def eval(self):
            return self

    def load_tokenizer(*args, **kwargs):
        calls.append(("tokenizer", torch.rand(1)))
        return object()

    def load_model(*args, **kwargs):
        calls.append(("model", torch.rand(1)))
        return Model()

    transformers = SimpleNamespace(
        AutoTokenizer=SimpleNamespace(from_pretrained=load_tokenizer),
        AutoModel=SimpleNamespace(from_pretrained=load_model),
    )
    monkeypatch.setitem(sys.modules, "transformers", transformers)
    torch.manual_seed(7)
    expected = [("tokenizer", torch.rand(1)), ("model", torch.rand(1))]
    expected_state = torch.random.get_rng_state().clone()
    torch.manual_seed(7)

    MolFormerEncoder(device="cpu", prefer_local=False)

    assert [name for name, _ in calls] == [name for name, _ in expected]
    for (_, actual), (_, value) in zip(calls, expected):
        torch.testing.assert_close(actual, value)
    assert torch.equal(torch.random.get_rng_state(), expected_state)


def test_shared_molformer_rejects_untruncated_overlength_input(monkeypatch):
    model_called = False

    class Tokenizer:
        def __call__(self, smiles, **kwargs):
            return {
                "input_ids": torch.ones((len(smiles), 203), dtype=torch.long),
                "attention_mask": torch.ones((len(smiles), 203), dtype=torch.long),
            }

    class Model:
        config = SimpleNamespace(_commit_hash=None)

        def to(self, device):
            return self

        def eval(self):
            return self

        def __call__(self, **inputs):
            nonlocal model_called
            model_called = True

    transformers = SimpleNamespace(
        AutoTokenizer=SimpleNamespace(from_pretrained=lambda *args, **kwargs: Tokenizer()),
        AutoModel=SimpleNamespace(from_pretrained=lambda *args, **kwargs: Model()),
    )
    monkeypatch.setitem(sys.modules, "transformers", transformers)

    encoder = MolFormerEncoder(
        device="cpu", max_length=202, prefer_local=False, truncate=False
    )
    with pytest.raises(ValueError, match="202"):
        encoder(["CCO"])
    assert model_called is False


def test_vehicle_aliases_have_zero_embedding_without_loading_encoder(monkeypatch):
    frame = canonicalize_controls(
        pd.DataFrame(
            {"perturbation": ["DMSO", " vehicle ", "Control"], "smiles": ["CS(C)=O"] * 3}
        )
    )
    assert frame["perturbation"].eq("control").all()
    assert frame["smiles"].isna().all()
    monkeypatch.setattr(
        "smolpert.data.transforms.encoders.MolFormerEncoder",
        lambda *args, **kwargs: pytest.fail("vehicle controls must not load MolFormer"),
    )
    mapping, cache = MolFormerFeatures().drug_map(frame)
    assert cache == {}
    np.testing.assert_array_equal(mapping["control"], np.zeros(768))


def test_v3_molformer_loads_recorded_contract_without_local_override(monkeypatch):
    calls = []
    batches = []

    class Encoder:
        resolved_revision = "resolved-revision"

        def __init__(self, **kwargs):
            calls.append(kwargs)

        def __call__(self, smiles):
            batches.append(len(smiles))
            return torch.ones((len(smiles), 768))

    monkeypatch.setattr("smolpert.data.transforms.encoders.MolFormerEncoder", Encoder)
    features = MolFormerFeatures()
    encoded = features.encode([f"C{index}" for index in range(65)])

    assert calls == [
        {
            "model_name": features.specification["model"],
            "revision": "main",
            "device": "cpu",
            "max_length": 202,
            "pooling_strategy": "pooler",
            "prefer_local": False,
            "truncate": False,
            "feature_seed": 0,
            "deterministic_eval": True,
        }
    ]
    assert batches == [32, 32, 1]
    assert features.specification["revision"] == "resolved-revision"
    assert encoded.shape == (65, 768)
    assert np.linalg.norm(encoded[0]) == pytest.approx(1.0)


def test_molformer_rejects_invalid_feature_contract_without_loading_encoder(monkeypatch):
    monkeypatch.setattr(
        "smolpert.data.transforms.encoders.MolFormerEncoder",
        lambda *args, **kwargs: pytest.fail("invalid contracts must not load MolFormer"),
    )
    with pytest.raises(ValueError, match="feature contract"):
        MolFormerFeatures({
            "name": "molformer",
            "model": "checkpoint-model",
            "revision": "checkpoint-revision",
            "dimension": 768,
            "pooling": "cls",
            "l2_normalize": True,
            "canonical_smiles": True,
            "isomeric_smiles": False,
            "max_tokens": 202,
            "feature_seed": 0,
        })


def test_molformer_cache_only_preserves_vector_without_loading_encoder(monkeypatch):
    monkeypatch.setattr(
        "smolpert.data.transforms.encoders.MolFormerEncoder",
        lambda *args, **kwargs: pytest.fail("cached embeddings must not load MolFormer"),
    )
    cached = {"CCO": np.ones(768, dtype=np.float32)}
    mapping, returned_cache = MolFormerFeatures().drug_map(
        pd.DataFrame({"perturbation": ["drug"], "smiles": ["CCO"]}), cached
    )
    expected = cached["CCO"] / np.linalg.norm(cached["CCO"])
    np.testing.assert_array_equal(mapping["drug"], expected)
    np.testing.assert_array_equal(returned_cache["CCO"], expected)


def test_molformer_cache_only_preserves_recorded_revision_without_loading_encoder(monkeypatch):
    monkeypatch.setattr(
        "smolpert.data.transforms.encoders.MolFormerEncoder",
        lambda *args, **kwargs: pytest.fail("cached embeddings must not load MolFormer"),
    )
    specification = MolFormerFeatures().specification | {"revision": "recorded-revision"}
    features = MolFormerFeatures(specification)
    features.drug_map(
        pd.DataFrame({"perturbation": ["drug"], "smiles": ["CCO"]}),
        {"CCO": np.ones(768, dtype=np.float32)},
    )
    assert features.specification["revision"] == "recorded-revision"


def test_morgan_cache_only_preserves_unnormalized_fingerprint(monkeypatch):
    features = MorganFeatures()
    monkeypatch.setattr(
        features,
        "encode",
        lambda *args: pytest.fail("cached fingerprints must not run Morgan"),
    )
    cached = {"CCO": np.ones(2048, dtype=np.float32)}
    mapping, returned_cache = features.drug_map(
        pd.DataFrame({"perturbation": ["drug"], "smiles": ["CCO"]}), cached
    )
    np.testing.assert_array_equal(mapping["drug"], cached["CCO"])
    np.testing.assert_array_equal(returned_cache["CCO"], cached["CCO"])


def test_morgan_generated_fingerprint_is_not_normalized(monkeypatch):
    features = MorganFeatures()
    fingerprint = np.ones((1, 2048), dtype=np.float32)
    monkeypatch.setattr(features, "encode", lambda smiles: fingerprint)
    mapping, cache = features.drug_map(
        pd.DataFrame({"perturbation": ["drug"], "smiles": ["CCO"]})
    )
    np.testing.assert_array_equal(mapping["drug"], fingerprint[0])
    np.testing.assert_array_equal(cache["CCO"], fingerprint[0])


@pytest.mark.parametrize(
    "value",
    [np.zeros(768, dtype=np.float32), np.full(768, np.nan, dtype=np.float32)],
)
def test_molformer_rejects_invalid_cached_embeddings(value):
    with pytest.raises(ValueError, match="cached molecular embedding"):
        MolFormerFeatures().drug_map(
            pd.DataFrame({"perturbation": ["drug"], "smiles": ["CCO"]}),
            {"CCO": value},
        )


@pytest.mark.parametrize("features", [MorganFeatures(), CLAMPFeatures({
    "name": "clamp",
    "dimension": 7,
    "isomeric_smiles": True,
    "canonical_smiles": True,
    "l2_normalize": True,
    "pooling": "compound_encoder",
    "upstream_commit": "61575cb76f4079ccdee13ac8513906af23baf047",
    "checkpoint_sha256": "checkpoint-hash",
    "hparams_sha256": "hparams-hash",
})])
@pytest.mark.parametrize("fill", [0.0, np.nan, np.inf])
def test_drug_map_rejects_invalid_cached_features(features, fill):
    value = np.full(features.specification["dimension"], fill, dtype=np.float32)
    with pytest.raises(ValueError, match="cached molecular embedding"):
        features.drug_map(
            pd.DataFrame({"perturbation": ["drug"], "smiles": ["CCO"]}),
            {"CCO": value},
        )


def test_clamp_cache_only_uses_neither_assets_nor_clamp_import(tmp_path, monkeypatch):
    missing = tmp_path / "missing"
    monkeypatch.setenv("SMOLPERT_CLAMP_MODEL_DIR", str(missing))
    monkeypatch.delitem(sys.modules, "clamp", raising=False)
    spec = {
        "name": "clamp",
        "dimension": 7,
        "isomeric_smiles": True,
        "canonical_smiles": True,
        "l2_normalize": True,
        "pooling": "compound_encoder",
        "upstream_commit": "61575cb76f4079ccdee13ac8513906af23baf047",
        "checkpoint_sha256": "checkpoint-hash",
        "hparams_sha256": "hparams-hash",
    }
    features = CLAMPFeatures(spec)
    smiles = "CCO"
    cached = {smiles: np.ones(7, dtype=np.float32)}
    mapping, returned_cache = features.drug_map(
        pd.DataFrame({"perturbation": ["drug"], "smiles": [smiles]}), cached
    )
    expected = cached[smiles] / np.linalg.norm(cached[smiles])
    np.testing.assert_array_equal(mapping["drug"], expected)
    np.testing.assert_array_equal(returned_cache[smiles], expected)
    assert "clamp" not in sys.modules


def test_clamp_rejects_hash_mismatch_before_import(tmp_path, monkeypatch):
    assets = tmp_path / "weights"
    assets.mkdir()
    (assets / "hp.json").write_text(json.dumps({"embedding_size": 7}))
    (assets / "checkpoint.pt").write_bytes(b"training weights")
    monkeypatch.setenv("SMOLPERT_CLAMP_MODEL_DIR", str(assets))
    features = CLAMPFeatures()
    (assets / "checkpoint.pt").write_bytes(b"changed weights")
    monkeypatch.setitem(sys.modules, "clamp", SimpleNamespace())
    with pytest.raises(ValueError, match="differs from the training feature contract"):
        features.encode(["CCO"])


def test_sampling_is_reproducible_and_returns_unpaired_population_draws():
    from smolpert.modelcore.models.scflowmatchvaeV3_core import scFlowMatchVAE

    torch.manual_seed(1)
    model = scFlowMatchVAE(
        8,
        4,
        1,
        {"latent_dim": 4, "hidden_dim": 8, "attention_heads": 2, "num_flow_steps": 2},
    )
    args = (
        torch.ones(5, 4),
        torch.ones(5, 1),
        torch.rand(1, 4, 8),
        torch.ones(1, 1),
        torch.zeros(5, dtype=torch.long),
        torch.ones(5) * 100,
    )
    first = model.sample(*args, generator=torch.Generator().manual_seed(1))
    second = model.sample(*args, generator=torch.Generator().manual_seed(1))
    torch.testing.assert_close(first, second)
    assert torch.unique(first, dim=0).shape[0] > 1
