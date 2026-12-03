#!/usr/bin/env python3
"""Smoke-test a reviewed TL-DPO adapter on EventHallusion answer margins."""
import argparse
from contextlib import nullcontext
import json
import math
from pathlib import Path

from eval_countervid_reviewed import load_adapter_strict
from video_tldpo.data.countervid_source import sha256_file
from video_tldpo.evaluation.eventhallusion import load_eventhallusion


def score_summary(records):
    summary = {}
    for variant in ('base', 'adapter'):
        valid = [r for r in records if r['results'][variant]['prediction'] is not None]
        summary[variant] = {'n': len(records), 'correct': sum(r['results'][variant]['correct'] for r in records),
                            'ties': len(records) - len(valid)}
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-root', required=True, type=Path)
    p.add_argument('--questions-dir', required=True, type=Path)
    p.add_argument('--model', required=True, type=Path)
    p.add_argument('--adapter', required=True, type=Path)
    p.add_argument('--output', required=True, type=Path)
    p.add_argument('--limit', type=int, default=2)
    args = p.parse_args()
    if args.output.exists() or args.limit < 1:
        p.error('Output must be new and limit must be positive')
    rows, contract = load_eventhallusion(args.data_root, args.questions_dir)
    rows = rows[:args.limit]
    if not rows:
        raise ValueError('No EventHallusion rows')
    import torch
    from peft import PeftModel
    from video_tldpo.models.unified import load, prepare, answer_ids, answer_scores
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA GPU required')
    processor, base, tokenizer = load(args.model, 'qwen25')
    model = load_adapter_strict(PeftModel.from_pretrained, base, args.adapter).eval()
    ids = answer_ids(tokenizer, 'qwen25')
    args.output.mkdir(parents=True, exist_ok=False)
    meta = {'protocol': 'eventhallusion_first_token_yes_no_margin_smoke_v1',
            'limit': args.limit, 'sample_count': len(rows), 'frames': 8, 'resize': 448,
            'tie_policy': 'abstain_count_incorrect', 'dataset': contract,
            'adapter': str(args.adapter.resolve()), 'adapter_sha256': sha256_file(args.adapter / 'adapter_model.safetensors'),
            'model': str(args.model.resolve()), 'answer_token_ids': ids}
    (args.output / 'run_config.json').write_text(json.dumps(meta, indent=2) + '\n')
    records = []
    with (args.output / 'predictions.jsonl').open('x') as output:
        for row in rows:
            batch, indices = prepare(processor, model, row, 'qwen25')
            results = {}
            for variant in ('base', 'adapter'):
                with model.disable_adapter() if variant == 'base' else nullcontext():
                    with torch.inference_mode():
                        _, margin = answer_scores(model, batch, ids)
                value = float(margin.item())
                if not math.isfinite(value):
                    raise FloatingPointError('Non-finite answer margin')
                prediction = 'yes' if value > 0 else 'no' if value < 0 else None
                results[variant] = {'margin': value, 'prediction': prediction, 'correct': prediction == row['gt_answer']}
            record = {'sample_id': row['sample_id'], 'video_path': row['video_path'],
                      'question': row['question'], 'gt_answer': row['gt_answer'],
                      'frame_indices': indices, 'results': results}
            output.write(json.dumps(record, ensure_ascii=False) + '\n')
            output.flush()
            records.append(record)
            print(json.dumps(record, ensure_ascii=False), flush=True)
    summary = score_summary(records)
    (args.output / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print('EVENTHALLUSION SMOKE COMPLETE:', json.dumps(summary), flush=True)


if __name__ == '__main__':
    main()
