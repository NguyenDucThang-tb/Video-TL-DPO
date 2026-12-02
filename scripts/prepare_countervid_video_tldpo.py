#!/usr/bin/env python3
"""Build auditable CounterVid inputs; does not generate feedback or train."""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from video_tldpo.data.countervid_source import build_training_inputs, sha256_file


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', required=True)
    parser.add_argument('--output', required=True, help='New output directory')
    parser.add_argument('--signal', choices=('all', 'textual', 'visual'), default='all')
    args = parser.parse_args()
    import pyarrow.parquet as pq
    root = Path(args.data_root)
    train = root / 'train' / 'metadata.parquet'
    validation = root / 'validation' / 'metadata.parquet'
    items = build_training_inputs(pq.read_table(train).to_pylist(),
                                  pq.read_table(validation).to_pylist(), root)
    if args.signal != 'all':
        items = [row for row in items if row['source_preference_signal'] == args.signal]
    if not items:
        raise ValueError('No CounterVid free-form training inputs')
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    records = output / 'train_inputs.jsonl'
    with records.open('x', encoding='utf-8') as handle:
        for item in items:
            handle.write(json.dumps(item, ensure_ascii=False) + '\n')
    manifest = {'version': 'countervid_video_tldpo_input_v1', 'dataset': 'aimagelab/CounterVid',
                'train_metadata_sha256': sha256_file(train),
                'validation_metadata_sha256': sha256_file(validation),
                'train_inputs_sha256': sha256_file(records), 'train_inputs': len(items),
                'preference_signals': dict(Counter(row['source_preference_signal'] for row in items)),
                'input_split': 'train', 'signal_filter': args.signal,
                'review_status': 'reference_answers_unverified'}
    (output / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(manifest, indent=2), flush=True)


if __name__ == '__main__':
    main()
