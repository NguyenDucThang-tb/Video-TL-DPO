import pytest

from video_tldpo.data.countervid_source import build_training_inputs, build_textual_validation, build_textual_training_pairs


def row(sample_id='a', anchor='anchor', signal='textual'):
    return dict(id=sample_id, base_identifier=anchor, task_type='A_freeform',
                preference_signal=signal, prompt='<video> Describe it.',
                chosen_answer='The door opens.', answer='The door opens.',
                videos_file_names=['chosen.mp4'] if signal == 'textual' else ['chosen.mp4', 'rejected.mp4'],
                video_roles=['context'] if signal == 'textual' else ['chosen', 'rejected'])


def test_build_inputs_preserves_preference_roles_and_validation(tmp_path):
    (tmp_path / 'train').mkdir()
    (tmp_path / 'train' / 'chosen.mp4').touch()
    (tmp_path / 'train' / 'rejected.mp4').touch()
    train = [row(), row('b', 'b', 'visual')]
    validation = [row('v', 'validation_anchor')]
    items = build_training_inputs(train, validation, tmp_path)
    assert len(items) == 2
    assert items[0]['question'] == 'Describe it.'
    assert items[0]['reference_answer_status'] == 'dataset_annotation_unverified'
    assert items[1]['video_path'].endswith('/train/chosen.mp4')
    assert items[1]['counterfactual_video_path'].endswith('/train/rejected.mp4')


def test_rejects_cross_split_anchor_and_path_traversal(tmp_path):
    with pytest.raises(ValueError, match='overlap'):
        build_training_inputs([row()], [row('v')], tmp_path)
    (tmp_path / 'train').mkdir()
    (tmp_path / 'outside.mp4').touch()
    bad = {**row(), 'videos_file_names': ['../outside.mp4']}
    with pytest.raises(ValueError, match='outside'):
        build_training_inputs([bad], [], tmp_path)


def test_rejects_invalid_role_or_duplicate_id(tmp_path):
    with pytest.raises(ValueError, match='duplicate'):
        build_training_inputs([row(), row()], [], tmp_path)
    bad = {**row(signal='visual'), 'video_roles': ['rejected', 'chosen']}
    with pytest.raises(ValueError, match='roles'):
        build_training_inputs([bad], [], tmp_path)


def test_textual_validation_is_held_out_and_checks_pairs(tmp_path):
    (tmp_path / 'validation').mkdir()
    (tmp_path / 'validation' / 'chosen.mp4').touch()
    validation = {**row('v', 'heldout'), 'rejected_answer': 'The door closes.'}
    result = build_textual_validation([row()], [validation], tmp_path)
    assert result[0]['split'] == 'validation'
    assert result[0]['video_path'].endswith('/validation/chosen.mp4')
    assert result[0]['chosen'] != result[0]['rejected']
    with pytest.raises(ValueError, match='overlap'):
        build_textual_validation([row()], [{**validation, 'base_identifier': 'anchor'}], tmp_path)
    with pytest.raises(ValueError, match='identical'):
        build_textual_validation([row()], [{**validation, 'rejected_answer': validation['chosen_answer']}], tmp_path)


def test_training_pairs_require_both_answers_and_train_video(tmp_path):
    (tmp_path / 'train').mkdir()
    (tmp_path / 'train' / 'chosen.mp4').touch()
    train = {**row(), 'rejected_answer': 'The door closes.'}
    result = build_textual_training_pairs([train], [row('v', 'val')], tmp_path)
    assert result[0]['split'] == 'train' and result[0]['rejected'] == 'The door closes.'
    with pytest.raises(ValueError, match='identical'):
        build_textual_training_pairs([{**train, 'rejected_answer': train['chosen_answer']}], [], tmp_path)
