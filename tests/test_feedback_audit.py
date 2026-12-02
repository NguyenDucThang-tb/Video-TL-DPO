import importlib.util
from pathlib import Path
import pytest

spec = importlib.util.spec_from_file_location('audit_video_feedback', Path(__file__).resolve().parents[1] / 'scripts/audit_video_feedback.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def test_audit_preserves_failed_raw_and_never_approves():
    source = dict(sample_id='a', split='train', video_path='/x.mp4', question='Q', reference_answer='hint')
    policy = dict(sample_id='a', source=source, answer='A')
    row = dict(sample_id='a', source=policy, status='error', error='bad box', answer='{"verdict":"incorrect"}')
    result = list(module.audit_rows([row]))[0]
    assert result['raw_verdict'] == 'incorrect' and result['error'] == 'bad box'
    assert result['review_decision'] is None and result['reviewer'] is None
    with pytest.raises(ValueError, match='duplicate'):
        list(module.audit_rows([row, row]))
