import importlib.util
from pathlib import Path
import pytest

spec = importlib.util.spec_from_file_location('sample_countervid_audit', Path(__file__).resolve().parents[1] / 'scripts/sample_countervid_audit.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def test_sampling_is_reproducible_and_unique():
    rows = [dict(split='train', base_identifier=str(i // 2), sample_id=str(i)) for i in range(20)]
    result = module.select(rows, 5, 42)
    assert result == module.select(list(reversed(rows)), 5, 42)
    assert len({r['base_identifier'] for r in result}) == 5
    with pytest.raises(ValueError, match='anchors'):
        module.select(rows, 11, 42)
    with pytest.raises(ValueError, match='train'):
        module.select([dict(rows[0], split='validation')], 1, 42)
