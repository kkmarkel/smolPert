import importlib
import sys


_COMMANDS = {
    "train": "smolpert.modelcore.train",
    "predict": "smolpert.modelcore.predict",
}
_HELP = """Usage: smolpert <command> [hydra overrides]

Commands:
  train    Train a model.
  predict  Generate predictions.
"""


def main() -> None:
    if len(sys.argv) < 2:
        print(_HELP, end="")
        raise SystemExit(2)

    command = sys.argv[1]
    if command in {"-h", "--help"}:
        print(_HELP, end="")
        return
    if command not in _COMMANDS:
        print(_HELP, end="")
        raise SystemExit(2)

    sys.argv.pop(1)
    importlib.import_module(_COMMANDS[command]).main()


if __name__ == "__main__":
    main()
