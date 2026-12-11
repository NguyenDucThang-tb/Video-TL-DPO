import importlib.util
from pathlib import Path
import pytest

path = Path(__file__).resolve().parents[1] / 'scripts/rewrite_feedback_pilot.py'
spec = importlib.util.spec_from_file_location('rewrite_feedback_pilot', path)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def test_rewrite_validation():
    assert module.parse_rewrite('{"verdict":"uncertain","explanation":"not visible"}')['verdict'] == 'uncertain'
    assert module.parse_rewrite('{"verdict":"corrected","chosen":"A person walks.","explanation":"visible"}')['chosen']
    with pytest.raises(ValueError):
        module.parse_rewrite('{"verdict":"corrected","explanation":"missing"}')


def test_duplicate_sample_rejected(tmp_path):
    path = tmp_path / 'a.jsonl'
    path.write_text('{"sample_id":"a"}\n{"sample_id":"a"}\n')
    with pytest.raises(ValueError, match='duplicate'):
        module.indexed(path)
