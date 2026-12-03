import json
import pytest
from video_tldpo.data.feedback_protocol import feedback_prompt, parse_feedback


def source():
    return dict(sample_id='a', pair_id='a', video_path='/data/a.mp4', question='What happens?', split='train')


def feedback(**changes):
    value = dict(verdict='incorrect', rejected_span='closes', replacement='opens',
                 evidence=[dict(start_seconds=1.0, end_seconds=2.0, bbox_xyxy_normalized=None)])
    value.update(changes)
    return json.dumps(value)


def parse(raw, answer='The door closes. Then the person leaves.', **kwargs):
    return parse_feedback(kwargs.pop('source', source()), answer, raw,
                          duration_seconds=kwargs.pop('duration_seconds', 3), model_revision='abc')


def test_exact_replacement_keeps_other_text():
    row = parse(feedback())['proposal']
    assert row['chosen'] == 'The door opens. Then the person leaves.'
    assert row['chosen_target_spans'] == [{'start': 9, 'end': 14, 'text': 'opens'}]
    assert row['annotation_verified'] is False and row['condition_eligible'] is False


def test_invalid_inputs():
    with pytest.raises(ValueError, match='train'):
        parse(feedback(), source={**source(), 'split': 'validation'})
    with pytest.raises(ValueError, match='exactly once'):
        parse(feedback(), answer='closes then closes')
    with pytest.raises(ValueError, match='whole answer'):
        parse(feedback(), answer='closes')
    with pytest.raises(ValueError, match='differ'):
        parse(feedback(replacement='closes'))
    with pytest.raises(ValueError, match='512'):
        parse(feedback(replacement='x' * 513))
    with pytest.raises(ValueError, match='duration'):
        parse(feedback(), duration_seconds=1)
    with pytest.raises(ValueError, match='entire clip'):
        parse(feedback(evidence=[dict(start_seconds=0, end_seconds=3)]))
    with pytest.raises(json.JSONDecodeError):
        parse('{"verdict":')


def test_correct_and_uncertain():
    for verdict in ('correct', 'incomplete', 'uncertain'):
        assert parse(json.dumps({'verdict': verdict})) == {'verdict': verdict, 'proposal': None}
    assert 'unverified hint' in feedback_prompt('Q?', 'hint', 'answer', 4)


def test_temporal_only_requires_null_box():
    raw = feedback()
    result = parse_feedback(source(), 'The door closes. Then the person leaves.', raw,
                            duration_seconds=3, model_revision='abc', temporal_only=True)
    assert result['proposal']['evidence'][0]['bbox_xyxy_normalized'] is None
    raw = feedback(evidence=[dict(start_seconds=1, end_seconds=2, bbox_xyxy_normalized=[0, 0, 1, 1])])
    with pytest.raises(ValueError, match='explicit null'):
        parse_feedback(source(), 'The door closes. Then the person leaves.', raw,
                       duration_seconds=3, model_revision='abc', temporal_only=True)
    assert 'Always set bbox_xyxy_normalized to null' in feedback_prompt('Q?', 'hint', 'answer', 4, temporal_only=True)


def test_blinded_prompt_omits_reference_completely():
    prompt = feedback_prompt('Q?', 'SECRET_REFERENCE_123', 'answer', 4,
                             temporal_only=True, include_reference=False)
    assert 'SECRET_REFERENCE_123' not in prompt
    assert 'reference_answer_unverified' not in prompt
    assert 'Always set bbox_xyxy_normalized to null' in prompt
