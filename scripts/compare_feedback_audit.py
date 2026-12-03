#!/usr/bin/env python3
"""Pair feedback runs for human video review; never approve annotations."""
import argparse
from collections import Counter
import json
from pathlib import Path


def by_id(rows):
    result = {}
    for row in rows:
        key = row.get('sample_id')
        if not isinstance(key, str) or not key or key in result:
            raise ValueError('Missing or duplicate sample_id')
        result[key] = row
    return result


def pair_feedback(with_reference, without_reference):
    left, right = by_id(with_reference), by_id(without_reference)
    if left.keys() != right.keys():
        raise ValueError('Feedback runs must contain exactly the same sample IDs')
    for key in left:
        a, b = left[key], right[key]
        if b.get('reference_in_prompt') is not False or a.get('reference_in_prompt') is False:
            raise ValueError('Expected reference-present and reference-absent runs')
        if a.get('source') != b.get('source'):
            raise ValueError('Policy input differs for ' + key)
        for field in ('model', 'model_revision', 'frame_indices', 'source_fps', 'duration_seconds'):
            if a.get(field) != b.get(field):
                raise ValueError('Feedback run mismatch for ' + key + ': ' + field)
        policy = a['source']
        source = policy['source']
        if source.get('split') != 'train':
            raise ValueError('Only train examples are supported')
        def view(row):
            return {name: row.get(name) for name in ('status', 'verdict', 'error', 'answer', 'proposal')}
        yield {'sample_id': key, 'video_path': source['video_path'], 'question': source['question'],
               'reference_answer_unverified': source.get('reference_answer'), 'policy_answer': policy['answer'],
               'frame_indices': a.get('frame_indices'), 'source_fps': a.get('source_fps'),
               'with_reference': view(a), 'without_reference': view(b),
               'human_review': {'reviewer': None, 'notes': None, 'policy_error': None,
                                'with_reference_correct': None, 'without_reference_correct': None,
                                'evidence_correct': None}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--with-reference', type=Path, required=True)
    parser.add_argument('--without-reference', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    def read(path):
        with path.open(encoding='utf-8') as f:
            return [json.loads(line) for line in f]
    rows = list(pair_feedback(read(args.with_reference), read(args.without_reference)))
    if not rows:
        raise ValueError('No paired samples')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x', encoding='utf-8') as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + '\n')
    print(json.dumps({'pairs': len(rows), 'with_status': dict(Counter(r['with_reference']['status'] for r in rows)),
                      'without_status': dict(Counter(r['without_reference']['status'] for r in rows)),
                      'output': str(args.output)}, ensure_ascii=False))


if __name__ == '__main__':
    main()
