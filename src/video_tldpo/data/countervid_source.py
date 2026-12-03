"""Strict local CounterVid train inputs for the video TL-DPO extension."""
from __future__ import annotations

import hashlib
from pathlib import Path


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def check_split_isolation(train_rows, validation_rows):
    def identifiers(rows, split):
        ids, anchors = set(), set()
        for row in rows:
            sample_id, anchor = row.get('id'), row.get('base_identifier')
            if not isinstance(sample_id, str) or not sample_id or sample_id in ids:
                raise ValueError(f'{split} has missing or duplicate sample ID: {sample_id!r}')
            if not isinstance(anchor, str) or not anchor:
                raise ValueError(f'{split} has missing base_identifier: {sample_id}')
            ids.add(sample_id)
            anchors.add(anchor)
        return ids, anchors
    train_ids, train_anchors = identifiers(train_rows, 'train')
    val_ids, val_anchors = identifiers(validation_rows, 'validation')
    if train_ids & val_ids or train_anchors & val_anchors:
        raise ValueError('CounterVid train and validation overlap by ID or anchor')


def _local_video(root, split, name):
    if not isinstance(name, str) or not name:
        raise ValueError('Missing video filename')
    split_root = (Path(root) / split).resolve()
    path = (split_root / name).resolve()
    if not path.is_relative_to(split_root) or not path.is_file():
        raise ValueError(f'Video missing or outside {split} directory: {name}')
    return str(path)


def build_training_inputs(train_rows, validation_rows, root):
    """Convert free-form pairs to train-only requests, not verified annotations."""
    check_split_isolation(train_rows, validation_rows)
    output = []
    for row in train_rows:
        if row.get('task_type') != 'A_freeform':
            continue
        signal = row.get('preference_signal')
        if signal not in ('textual', 'visual'):
            raise ValueError(f'Unknown preference signal: {signal!r}')
        roles = row.get('video_roles')
        names = row.get('videos_file_names')
        expected = ['context'] if signal == 'textual' else ['chosen', 'rejected']
        if roles != expected or not isinstance(names, list) or len(names) != len(expected):
            raise ValueError(f'Invalid CounterVid video roles: {row["id"]}')
        prompt = row.get('prompt')
        answer = row.get('chosen_answer') if signal == 'textual' else row.get('answer')
        if not isinstance(prompt, str) or not prompt.replace('<video>', '').strip():
            raise ValueError(f'Missing prompt: {row["id"]}')
        if not isinstance(answer, str) or not answer.strip():
            raise ValueError(f'Missing reference answer: {row["id"]}')
        video = _local_video(root, 'train', names[0])
        alternate = _local_video(root, 'train', names[1]) if signal == 'visual' else None
        if alternate == video:
            raise ValueError(f'Visual pair uses the same video twice: {row["id"]}')
        output.append({
            'sample_id': row['id'], 'pair_id': row['id'], 'split': 'train',
            'base_identifier': row['base_identifier'], 'source_dataset': 'aimagelab/CounterVid',
            'source_task_type': 'A_freeform', 'source_preference_signal': signal,
            'video_path': video, 'counterfactual_video_path': alternate,
            'question': prompt.replace('<video>', '').strip(),
            'reference_answer': answer, 'reference_answer_status': 'dataset_annotation_unverified',
        })
    return output


def build_textual_validation(train_rows, validation_rows, root):
    """Load held-out free-form answer preference pairs, without training labels."""
    check_split_isolation(train_rows, validation_rows)
    output = []
    for row in validation_rows:
        if row.get('task_type') != 'A_freeform' or row.get('preference_signal') != 'textual':
            continue
        names = row.get('videos_file_names')
        if row.get('video_roles') != ['context'] or not isinstance(names, list) or len(names) != 1:
            raise ValueError('Invalid validation video roles: ' + row['id'])
        question = row.get('prompt')
        chosen, rejected = row.get('chosen_answer'), row.get('rejected_answer')
        if not all(isinstance(x, str) and x.strip() for x in (question, chosen, rejected)):
            raise ValueError('Missing validation question or answer: ' + row['id'])
        if not question.replace('<video>', '').strip() or chosen == rejected:
            raise ValueError('Invalid validation question or identical answers: ' + row['id'])
        output.append({'sample_id': row['id'], 'base_identifier': row['base_identifier'], 'split': 'validation',
                       'video_path': _local_video(root, 'validation', names[0]),
                       'question': question.replace('<video>', '').strip(),
                       'chosen': chosen, 'rejected': rejected})
    return output


def build_textual_training_pairs(train_rows, validation_rows, root):
    """CounterVid free-form textual preferences for full-response Vanilla DPO."""
    check_split_isolation(train_rows, validation_rows)
    output = []
    for row in train_rows:
        if row.get('task_type') != 'A_freeform' or row.get('preference_signal') != 'textual':
            continue
        names = row.get('videos_file_names')
        if row.get('video_roles') != ['context'] or not isinstance(names, list) or len(names) != 1:
            raise ValueError('Invalid training video roles: ' + row['id'])
        question, chosen, rejected = row.get('prompt'), row.get('chosen_answer'), row.get('rejected_answer')
        if not all(isinstance(x, str) and x.strip() for x in (question, chosen, rejected)):
            raise ValueError('Missing training question or answer: ' + row['id'])
        if not question.replace('<video>', '').strip() or chosen == rejected:
            raise ValueError('Invalid training question or identical answers: ' + row['id'])
        output.append({'sample_id': row['id'], 'base_identifier': row['base_identifier'], 'split': 'train',
                       'video_path': _local_video(root, 'train', names[0]),
                       'question': question.replace('<video>', '').strip(),
                       'chosen': chosen, 'rejected': rejected})
    return output
