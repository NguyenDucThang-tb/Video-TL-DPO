#!/usr/bin/env python3
"""Prepare full free-form textual preference pairs after split-isolation checks."""
import argparse
import json
from pathlib import Path
from video_tldpo.data.countervid_source import build_textual_training_pairs, sha256_file


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-root', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    import pyarrow.parquet as pq
    train, val = a.data_root / 'train/metadata.parquet', a.data_root / 'validation/metadata.parquet'
    rows = build_textual_training_pairs(pq.read_table(train).to_pylist(), pq.read_table(val).to_pylist(), a.data_root)
    if len(rows) != 2592:
        raise ValueError(f'Expected 2592 textual free-form train pairs, got {len(rows)}')
    result = {'version': 'countervid_textual_dpo_v1', 'data_root': str(a.data_root.resolve()),
              'train_metadata_sha256': sha256_file(train), 'validation_metadata_sha256': sha256_file(val),
              'rows': rows}
    a.output.parent.mkdir(parents=True, exist_ok=True)
    with a.output.open('x', encoding='utf-8') as f:
        json.dump(result, f, ensure_ascii=False)
    print(f'PREPARED DPO TRAIN: {len(rows)} pairs: {a.output}', flush=True)


if __name__ == '__main__':
    main()
