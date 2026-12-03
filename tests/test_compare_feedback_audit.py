import importlib.util
from pathlib import Path
import pytest

spec = importlib.util.spec_from_file_location('compare_feedback_audit', Path(__file__).resolve().parents[1] / 'scripts/compare_feedback_audit.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def test_pair_requires_same_input_and_records_unreviewed():
    policy = {'sample_id': 'x', 'answer': 'answer', 'source': {'split': 'train', 'video_path': '/x', 'question': 'q'}}
    a = {'sample_id': 'x', 'source': policy, 'status': 'ok', 'model': 'm'}
    b = {**a, 'reference_in_prompt': False}
    paired = list(module.pair_feedback([a], [b]))
    assert paired[0]['human_review']['reviewer'] is None
    with pytest.raises(ValueError, match='input differs'):
        list(module.pair_feedback([a], [{**b, 'source': {**policy, 'answer': 'different'}}]))
    with pytest.raises(ValueError, match='same sample IDs'):
        list(module.pair_feedback([a], []))
