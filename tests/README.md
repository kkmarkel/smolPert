# Tests for smolPert
This directory contains tests for the smolPert project.

## Running Tests
To run all tests, use the following command:
```bash
pytest
```

To run a specific test, use the following command:
```bash
pytest tests/path/to/test_file.py::test_function_name
```

## Model-specific training and prediction tests
To run a model-specific training and prediction test, use the following command:
```bash
train experiment=fast_test_<model_name>
```
For an even faster test, use the following command:
```bash
train experiment=fast_test_<model_name> trainer.min_epochs=1 trainer.max_epochs=1 +trainer.limit_train_batches=2 +trainer.limit_val_batches=1 
```
You can change the transform pipeline by overriding the `transform` parameter in the config file (e.g. `transform: molformer_pipeline`).