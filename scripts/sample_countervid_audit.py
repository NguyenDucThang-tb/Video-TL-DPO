#!/usr/bin/env python3
"""Select one train example per anchor for a reproducible audit."""
import argparse
import hashlib
import json
from pathlib import Path
import random


def select(rows, count, seed):
    groups = {}
    seen = set()
    for row in rows:
        anchor, sample_id = row.get('base_identifier'), row.get('sample_id')
        if row.get('split') != 'train' or not isinstance(anchor, str) or not anchor or not isinstance(sample_id, str) or not sample_id:
            raise ValueError('Expected train rows with anchor and sample_id')
        if sample_id in seen:
            raise ValueError('Duplicate sample_id')
        seen.add(sample_id)
        groups.setdefault(anchor, []).append(row)
    if count < 1 or count > len(groups):
        raise ValueError('Requested count exceeds available unique anchors')
    rng = random.Random(seed)
    anchors = rng.sample(sorted(groups), count)
    return [rng.choice(sorted(groups[a], key=lambda row: row['sample_id'])) for a in anchors]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--count', type=int, default=10)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    data = args.input.read_bytes()
    rows = [json.loads(line) for line in data.splitlines() if line.strip()]
    chosen = select(rows, args.count, args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x', encoding='utf-8') as f:
        for row in chosen:
            f.write(json.dumps(row, ensure_ascii=False) + '\n')
    print(json.dumps({'seed': args.seed, 'count': len(chosen), 'input_sha256': hashlib.sha256(data).hexdigest(),
                      'sample_ids': [r['sample_id'] for r in chosen], 'output': str(args.output)}))


if __name__ == '__main__':
    main()
