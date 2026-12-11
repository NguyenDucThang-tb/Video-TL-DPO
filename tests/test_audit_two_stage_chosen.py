import importlib.util
from pathlib import Path
import pytest

path = Path(__file__).resolve().parents[1] / 'scripts/audit_two_stage_chosen.py'
spec = importlib.util.spec_from_file_location('audit_chosen', path)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def test_audit_schema_is_strict():
    assert module.parse_audit('{"verdict":"pass","issues":[]}')['verdict'] == 'pass'
    with pytest.raises(ValueError):
        module.parse_audit('{"verdict":"issue","issues":[]}')
    with pytest.raises(ValueError):
        module.parse_audit('{"verdict":"bad","issues":[]}')
