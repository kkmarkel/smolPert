from __future__ import annotations

from types import SimpleNamespace

import pandas as pd

from smolpert.modelcore.models import base as base_module
from smolpert.modelcore.models.base import PerturbationModel


class _Model(PerturbationModel):
    def predict(self, counterfactual_batch):
        raise NotImplementedError


class _Evaluation:
    def __init__(self, frame):
        self.evals = {"average": {"rmse": frame}}

    def evaluate(self, **kwargs):
        assert kwargs["missing_conditions"] == "error"

    def save(self, path):
        self.saved_path = path


class _Logger:
    def __init__(self):
        self.metrics = []

    def log_metrics(self, metrics):
        self.metrics.append(metrics)


def test_on_test_end_preserves_unrounded_summary_and_logger_metrics(tmp_path, monkeypatch):
    value = 1.23456789
    evaluation = _Evaluation(
        pd.DataFrame(
            {
                "model": ["model"],
                "cov_pert": ["A_drug"],
                "metric": [value],
            }
        )
    )
    logger = _Logger()
    model = _Model()
    model._trainer = SimpleNamespace(logger=logger)
    model.evaluation_config = SimpleNamespace(
        save_dir=str(tmp_path),
        evaluation_pipelines=[
            {
                "aggregation": "average",
                "metric": "rmse",
                "missing_conditions": "error",
            }
        ],
        print_summary=False,
    )

    monkeypatch.setattr(base_module, "merge_evals", lambda _: evaluation)

    model.evaluation_list = [object()]
    model.on_test_end()

    assert model.summary_metrics.loc["rmse_average", "model"] == value
    assert str(value) in (tmp_path / "summary.csv").read_text()
    assert logger.metrics == [{"rmse_average": value}]


def test_fit_time_response_evaluation_does_not_upload_artifacts(monkeypatch):
    model = _Model()
    uploaded = []

    class _MLflowLogger(_Logger):
        run_id = "run"
        experiment = SimpleNamespace(log_artifact=lambda **kwargs: uploaded.append(kwargs))

    logger = _MLflowLogger()
    model._trainer = SimpleNamespace(logger=logger)
    model.evaluation_config = SimpleNamespace(
        save_dir="not-created-during-fit",
        evaluation_pipelines=[],
        print_summary=False,
    )

    class _Summary:
        columns = ["model"]

        @property
        def T(self):
            return self

        def iterrows(self):
            return []

        def to_dict(self):
            return {"model": {"rmse_average": 1.0}}

    monkeypatch.setattr(base_module, "merge_evals", lambda _: None)
    monkeypatch.setattr(base_module.pd, "DataFrame", lambda _: _Summary())
    monkeypatch.setattr(base_module.L.pytorch.loggers, "MLFlowLogger", _MLflowLogger)

    model.evaluation_list = [object()]
    model._finalize_evaluation(save_results=False)

    assert uploaded == []


def test_test_evaluation_uploads_result_directory_with_mlflow_log_artifacts(
    tmp_path, monkeypatch
):
    evaluation = _Evaluation(
        pd.DataFrame({"model": ["model"], "cov_pert": ["A_drug"], "metric": [1.0]})
    )
    uploaded = []

    class _MLflowLogger(_Logger):
        run_id = "run"
        experiment = SimpleNamespace(log_artifacts=lambda **kwargs: uploaded.append(kwargs))

    model = _Model()
    model._trainer = SimpleNamespace(logger=_MLflowLogger())
    model.evaluation_config = SimpleNamespace(
        save_dir=str(tmp_path),
        evaluation_pipelines=[
            {"aggregation": "average", "metric": "rmse", "missing_conditions": "error"}
        ],
        print_summary=False,
    )
    monkeypatch.setattr(base_module, "merge_evals", lambda _: evaluation)
    monkeypatch.setattr(base_module.L.pytorch.loggers, "MLFlowLogger", _MLflowLogger)

    model.evaluation_list = [object()]
    model._finalize_evaluation(save_results=True)

    assert uploaded == [{"local_dir": str(tmp_path), "run_id": "run"}]


def test_fit_time_response_evaluation_uses_strategy_test_step() -> None:
    model = _Model()
    calls = []
    model.on_test_start = lambda: None
    model._finalize_evaluation = lambda *, save_results: {"rmse_average": 1.0}
    model.test_step = lambda *_: (_ for _ in ()).throw(AssertionError("direct test_step call"))
    trainer = SimpleNamespace(
        strategy=SimpleNamespace(
            batch_to_device=lambda batch, dataloader_idx: batch,
            test_step=lambda batch, batch_idx: calls.append((batch, batch_idx)),
        )
    )

    assert model.evaluate_response(trainer, ["batch"]) == {"rmse_average": 1.0}
    assert calls == [("batch", 0)]
