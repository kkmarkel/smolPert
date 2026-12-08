import sys
import types

import pytest


def test_smolpert_dispatcher_routes_commands_and_forwards_hydra_args(monkeypatch):
    calls = []

    for command in ("train", "predict"):
        module = types.ModuleType(f"smolpert.modelcore.{command}")

        def fake_main(command=command):
            calls.append((command, sys.argv[1:]))

        module.main = fake_main
        monkeypatch.setitem(sys.modules, module.__name__, module)

    from smolpert.cli import main

    for command in ("train", "predict"):
        monkeypatch.setattr(
            sys,
            "argv",
            ["smolpert", command, "experiment=demo", "trainer.max_epochs=1"],
        )
        main()

    assert calls == [
        ("train", ["experiment=demo", "trainer.max_epochs=1"]),
        ("predict", ["experiment=demo", "trainer.max_epochs=1"]),
    ]

    for argv in (["smolpert"], ["smolpert", "unknown"], ["smolpert", "hpo"]):
        monkeypatch.setattr(sys, "argv", argv)
        with pytest.raises(SystemExit):
            main()
