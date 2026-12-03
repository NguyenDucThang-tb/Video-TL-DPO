import importlib.util
from pathlib import Path
import pytest

spec = importlib.util.spec_from_file_location('build_reviewed_feedback', Path(__file__).resolve().parents[1] / 'scripts/build_reviewed_feedback.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def fixtures():
    proposal = {'sample_id': 'x', 'pair_id': 'x', 'split': 'train', 'video_path': '/x', 'question': 'q',
                'chosen': 'opens', 'rejected': 'closes',
                'chosen_target_spans': [{'start': 0, 'end': 5, 'text': 'opens'}],
                'rejected_target_spans': [{'start': 0, 'end': 6, 'text': 'closes'}],
                'evidence': [{'start_seconds': 1, 'end_seconds': 2, 'bbox_xyxy_normalized': None}],
                'feedback_model': 'Qwen/Qwen3-VL-32B-Instruct', 'annotation_verified': False,
                'condition_eligible': False}
    pair = {'sample_id': 'x', 'video_path': '/x', 'source_fps': 2.0, 'frame_indices': [0, 2, 4],
            'with_reference': {'status': 'ok', 'proposal': proposal}}
    decision = {'sample_id': 'x', 'decision': 'accept', 'variant': 'with_reference', 'reviewer': 'person',
                'video_watched': True, 'policy_error_confirmed': True,
                'full_correction_confirmed': True, 'evidence_confirmed': True}
    return pair, decision


def test_only_explicit_review_is_exported():
    pair, decision = fixtures()
    assert list(module.reviewed_rows([pair], [decision]))[0]['annotation_verified'] is True
    with pytest.raises(ValueError, match='video_watched'):
        list(module.reviewed_rows([pair], [{**decision, 'video_watched': False}]))
    assert list(module.reviewed_rows([pair], [{**decision, 'decision': 'reject'}])) == []


def test_rejects_evidence_without_frame_and_duplicates():
    pair, decision = fixtures()
    with pytest.raises(ValueError, match='sampled frame'):
        list(module.reviewed_rows([{**pair, 'frame_indices': [0]}], [decision]))
    with pytest.raises(ValueError, match='duplicate'):
        list(module.reviewed_rows([pair], [decision, decision]))
