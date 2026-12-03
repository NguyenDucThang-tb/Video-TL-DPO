#!/usr/bin/env python3
"""Evaluate textual answer-pair ranking on held-out CounterVid validation."""
import argparse
import json
from pathlib import Path
import warnings

from video_tldpo.data.countervid_source import build_textual_validation, sha256_file


def load_adapter_strict(loader, base, adapter):
    """Fail closed if PEFT reports adapter weights missing during loading."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        model = loader(base, adapter, is_trainable=False)
    bad = [str(w.message) for w in caught if 'missing adapter keys' in str(w.message).lower()]
    for warning in caught:
        if 'missing adapter keys' not in str(warning.message).lower():
            warnings.warn(str(warning.message), warning.category, stacklevel=2)
    if bad:
        raise RuntimeError('PEFT reported missing adapter keys; evaluation is invalid. '
                           'Check training/evaluation versions and checkpoint names: ' + bad[0][:500])
    return model


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-root', required=True, type=Path)
    p.add_argument('--model', required=True, type=Path)
    p.add_argument('--adapter', required=True, type=Path)
    p.add_argument('--output', required=True, type=Path)
    p.add_argument('--frames', type=int, default=8)
    p.add_argument('--limit', type=int)
    p.add_argument('--prepare-only', action='store_true', help='Write validated rows as JSON; no GPU/model needed')
    p.add_argument('--prepared', type=Path, help='Validated JSON created with --prepare-only')
    args = p.parse_args()
    if args.output.exists():
        p.error('Output already exists')
    if args.frames < 2 or args.frames % 2 or (args.limit is not None and args.limit < 1):
        p.error('Invalid frames or limit')
    train_path = args.data_root / 'train/metadata.parquet'
    val_path = args.data_root / 'validation/metadata.parquet'
    train_hash, val_hash = sha256_file(train_path), sha256_file(val_path)
    if args.prepared:
        bundle = json.loads(args.prepared.read_text())
        if (bundle.get('version') != 1 or bundle.get('train_sha256') != train_hash
                or bundle.get('validation_sha256') != val_hash
                or bundle.get('data_root') != str(args.data_root.resolve())):
            raise ValueError('Prepared validation metadata does not match dataset')
        rows = bundle['rows']
        for row in rows:
            video = Path(row['video_path']).resolve()
            if row.get('split') != 'validation' or not video.is_relative_to((args.data_root / 'validation').resolve()) or not video.is_file():
                raise ValueError('Prepared row is not a valid validation video')
    else:
        import pyarrow.parquet as pq
        rows = build_textual_validation(pq.read_table(train_path).to_pylist(), pq.read_table(val_path).to_pylist(), args.data_root)
    if args.prepare_only:
        if args.prepared:
            p.error('--prepare-only cannot be combined with --prepared')
        bundle = {'version': 1, 'data_root': str(args.data_root.resolve()), 'train_sha256': train_hash,
                  'validation_sha256': val_hash, 'rows': rows}
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open('x') as f:
            json.dump(bundle, f)
        print(f'PREPARED VALIDATION: {len(rows)} rows: {args.output}', flush=True)
        return
    if args.limit is not None:
        rows = rows[:args.limit]
    if not rows:
        raise ValueError('No textual validation rows')
    import numpy as np
    import torch
    from peft import PeftModel
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
    from video_tldpo.models.vlm_backends import _sample_video
    from video_tldpo.training.video_tldpo import response_logps
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA GPU required')
    processor = AutoProcessor.from_pretrained(args.model, local_files_only=True, use_fast=True)
    base = Qwen2_5_VLForConditionalGeneration.from_pretrained(args.model, local_files_only=True,
                                                              torch_dtype=torch.bfloat16, device_map={'': 0})
    model = load_adapter_strict(PeftModel.from_pretrained, base, args.adapter).eval()
    args.output.mkdir(parents=True, exist_ok=False)
    meta = {'protocol': 'countervid_textual_validation_teacher_forced_answer_pair_v1',
            'score': 'sum_and_mean_answer_token_log_probability', 'tie_policy': 'reported_separately',
            'split': 'validation', 'n_expected': len(rows), 'frames_max': args.frames,
            'train_metadata_sha256': train_hash, 'validation_metadata_sha256': val_hash,
            'prepared_sha256': sha256_file(args.prepared) if args.prepared else None,
            'model': str(args.model.resolve()), 'adapter': str(args.adapter.resolve()),
            'adapter_sha256': sha256_file(args.adapter / 'adapter_model.safetensors')}
    (args.output / 'run_config.json').write_text(json.dumps(meta, indent=2) + '\n')
    records = []
    with (args.output / 'predictions.jsonl').open('x') as output:
        for row in rows:
            frames, indices, fps, total = _sample_video(row['video_path'], args.frames)
            messages = [{'role': 'user', 'content': [{'type': 'video'}, {'type': 'text', 'text': row['question']}]}]
            prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            video = torch.from_numpy(np.asarray(frames)).permute(0, 3, 1, 2)
            batch = processor(text=[prompt], videos=[video], fps=len(indices) / (total / fps), return_tensors='pt')
            tokens = [processor.tokenizer(row[k], add_special_tokens=False)['input_ids'] for k in ('chosen', 'rejected')]
            if any(not x for x in tokens):
                raise ValueError('Empty tokenized answer: ' + row['sample_id'])
            results = {}
            for variant in ('base', 'adapter'):
                from contextlib import nullcontext
                with model.disable_adapter() if variant == 'base' else nullcontext():
                    scores = [response_logps(model, batch, x, False) for x in tokens]
                totals = [float(x.sum()) for x in scores]
                means = [totals[i] / len(tokens[i]) for i in range(2)]
                results[variant] = {'chosen_sum': totals[0], 'rejected_sum': totals[1],
                                    'chosen_mean': means[0], 'rejected_mean': means[1]}
            record = {'sample_id': row['sample_id'], 'frame_indices': indices,
                      'source_fps': fps, 'answer_tokens': [len(x) for x in tokens], 'results': results}
            output.write(json.dumps(record) + '\n')
            output.flush()
            records.append(record)
            print(json.dumps(record), flush=True)
    summary = {'n': len(records), 'results': {}}
    for variant in ('base', 'adapter'):
        summary['results'][variant] = {}
        for mode in ('sum', 'mean'):
            differences = [r['results'][variant]['chosen_' + mode] - r['results'][variant]['rejected_' + mode]
                           for r in records]
            summary['results'][variant][mode] = {'chosen_higher': sum(x > 0 for x in differences),
                                                  'rejected_higher': sum(x < 0 for x in differences),
                                                  'ties': sum(x == 0 for x in differences)}
    (args.output / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print('EVALUATION COMPLETE:', json.dumps(summary), flush=True)


if __name__ == '__main__':
    main()
