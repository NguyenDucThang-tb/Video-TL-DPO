#!/usr/bin/env python3
"""Export model feedback for human review without approving annotations."""
import argparse
from collections import Counter
import json
from pathlib import Path


def audit_rows(rows):
    seen = set()
    for row in rows:
        sample_id = row.get('sample_id')
        if not isinstance(sample_id, str) or not sample_id or sample_id in seen:
            raise ValueError('Missing or duplicate sample_id')
        seen.add(sample_id)
        policy = row.get('source')
        if not isinstance(policy, dict) or policy.get('sample_id') != sample_id:
            raise ValueError('Missing policy output or mismatched sample_id')
        source = policy.get('source')
        if not isinstance(source, dict) or source.get('sample_id') != sample_id or source.get('split') != 'train':
            raise ValueError('Missing or mismatched train source')
        raw = row.get('answer')
        try:
            parsed = json.loads(raw) if isinstance(raw, str) else None
        except json.JSONDecodeError:
            parsed = None
        yield {'sample_id': sample_id, 'video_path': source.get('video_path'),
               'question': source.get('question'), 'reference_answer_unverified': source.get('reference_answer'),
               'policy_answer': policy.get('answer'), 'status': row.get('status'), 'error': row.get('error'),
               'verdict': row.get('verdict'), 'raw_verdict': parsed.get('verdict') if isinstance(parsed, dict) else None,
               'raw_feedback': raw, 'proposal': row.get('proposal'), 'review_decision': None,
               'reviewer': None, 'review_notes': None}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True, help='New JSONL output')
    args = parser.parse_args()
    with args.input.open(encoding='utf-8') as src:
        rows = list(audit_rows(json.loads(line) for line in src))
    if not rows:
        raise ValueError('Input has no feedback records')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x', encoding='utf-8') as dst:
        for row in rows:
            dst.write(json.dumps(row, ensure_ascii=False) + '\n')
    print(json.dumps({'rows': len(rows), 'status': dict(Counter(row['status'] for row in rows)),
                      'raw_verdict': dict(Counter(row['raw_verdict'] for row in rows)),
                      'output': str(args.output)}, ensure_ascii=False))


if __name__ == '__main__':
    main()
