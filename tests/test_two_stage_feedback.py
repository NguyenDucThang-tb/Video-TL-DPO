import importlib.util
from pathlib import Path

import pytest

path = Path(__file__).resolve().parents[1] / 'scripts/generate_feedback_two_stage.py'
spec = importlib.util.spec_from_file_location('two_stage_feedback', path)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def test_classification_is_strict():
    assert module.parse_classification('{"verdict":"incorrect"}') == 'incorrect'
    with pytest.raises(ValueError):
        module.parse_classification('{"verdict":"maybe"}')
    with pytest.raises(ValueError):
        module.parse_classification('not json')
