import json

import pytest

from video_tldpo.data.feedback_protocol import feedback_prompt, parse_feedback


def source():
    return dict(sample_id='a', pair_id='a', video_path='/data/a.mp4', question='What happens?', split='train')


def feedback(**changes):
    data = dict(verdict='incorrect', corrected_response='The door opens.',
                rejected_span='closes', chosen_span='opens',
                evidence=[dict(start_seconds=1.0, end_seconds=2.0, bbox_xyxy_normalized=None)])
    data.update(changes)
    return json.dumps(data)


def test_unverified_proposal_and_offsets():
    output = parse_feedback(source(), 'The door closes.', feedback(), duration_seconds=3, model_revision='abc')
    row = output['proposal']
    assert row['annotation_verified'] is False and row['condition_eligible'] is False
    assert row['rejected_target_spans'][0] == {'start': 9, 'end': 15, 'text': 'closes'}
    assert row['chosen_target_spans'][0] == {'start': 9, 'end': 14, 'text': 'opens'}
    assert row['feedback_model_revision'] == 'abc'


def test_rejects_test_leak_and_bad_spans_and_duration():
    with pytest.raises(ValueError, match='train'):
        parse_feedback({**source(), 'split': 'validation'}, 'The door closes.', feedback(), duration_seconds=3, model_revision='abc')
    with pytest.raises(ValueError, match='exactly once'):
        parse_feedback(source(), 'closes then closes', feedback(), duration_seconds=3, model_revision='abc')
    with pytest.raises(ValueError, match='duration'):
        parse_feedback(source(), 'The door closes.', feedback(), duration_seconds=1, model_revision='abc')


def test_correct_and_uncertain_are_not_proposals():
    for verdict in ('correct', 'uncertain'):
        result = parse_feedback(source(), 'The door opens.', json.dumps({'verdict': verdict}), duration_seconds=3, model_revision='abc')
        assert result == {'verdict': verdict, 'proposal': None}
    assert 'unverified hint' in feedback_prompt('Q?', 'hint', 'answer', 4)
