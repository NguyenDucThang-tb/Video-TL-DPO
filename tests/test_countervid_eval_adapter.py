import importlib.util
from pathlib import Path
import warnings
import pytest

spec = importlib.util.spec_from_file_location('eval_countervid_reviewed', Path(__file__).resolve().parents[1] / 'scripts/eval_countervid_reviewed.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def test_missing_adapter_keys_are_fatal():
    def loader(*args, **kwargs):
        warnings.warn('Found missing adapter keys while loading the checkpoint: [example]')
        return object()
    with pytest.raises(RuntimeError, match='evaluation is invalid'):
        module.load_adapter_strict(loader, object(), '/adapter')


def test_valid_adapter_returns_model():
    model = object()
    assert module.load_adapter_strict(lambda *a, **k: model, object(), '/adapter') is model
