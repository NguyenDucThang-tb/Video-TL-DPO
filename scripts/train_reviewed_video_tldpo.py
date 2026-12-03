#!/usr/bin/env python3
"""Train a Qwen2.5-VL LoRA on reviewed video TL-DPO annotations."""
import argparse
import json
from pathlib import Path
import re
import time

from video_tldpo.data.video_feedback import validate_reviewed_for_condition
from video_tldpo.training.checkpoint import config_fingerprint, file_sha256, load_checkpoint, save_reviewed_checkpoint


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', required=True, type=Path, help='Reviewed train-only JSONL')
    parser.add_argument('--model', required=True, help='Local Qwen2.5-VL-7B checkpoint')
    parser.add_argument('--model-revision', required=True, help='Operator-supplied revision label')
    parser.add_argument('--output', required=True, type=Path, help='Run directory')
    parser.add_argument('--frames', type=int, default=8)
    parser.add_argument('--max-steps', type=int, default=None)
    parser.add_argument('--epochs', type=int, default=1)
    parser.add_argument('--learning-rate', type=float, default=1e-5)
    parser.add_argument('--beta', type=float, default=0.1)
    parser.add_argument('--condition-weight', type=float, default=1.0)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--save-every', type=int, default=10)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--stop-after', type=int, default=None, help='Checkpoint and stop after this absolute step')
    args = parser.parse_args()
    if (args.frames < 2 or args.frames % 2 or args.epochs < 1 or args.learning_rate <= 0
            or args.beta <= 0 or args.condition_weight < 0 or args.save_every < 1
            or (args.stop_after is not None and args.stop_after < 1)
            or (args.max_steps is not None and args.max_steps < 1)):
        parser.error('Invalid training parameters')
    if args.resume and not (args.output / 'training_checkpoint.pt').is_file():
        parser.error('Resume requires an existing training_checkpoint.pt')
    if not args.resume and args.output.exists():
        parser.error('Output already exists; use --resume or a new directory')
    if (args.output / 'adapter').exists():
        parser.error('A completed adapter already exists; refusing to overwrite')
    rows = []
    seen = set()
    with args.input.open() as source:
        for line in source:
            row = validate_reviewed_for_condition(json.loads(line))
            if row['sample_id'] in seen:
                raise ValueError('Duplicate sample_id: ' + row['sample_id'])
            seen.add(row['sample_id'])
            rows.append(row)
    if not rows:
        raise ValueError('No reviewed annotations supplied')

    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration, set_seed
    from video_tldpo.models.vlm_backends import _sample_video
    from video_tldpo.training.video_tldpo import full_video_tldpo_loss, prepare_example

    if not torch.cuda.is_available():
        raise RuntimeError('CUDA GPU is required')
    set_seed(args.seed)
    processor = AutoProcessor.from_pretrained(args.model, local_files_only=True, use_fast=True)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        args.model, local_files_only=True, torch_dtype=torch.bfloat16, device_map={'': 0})
    if model.config.model_type != 'qwen2_5_vl':
        raise ValueError('Unexpected policy architecture')
    from video_tldpo.unified import LANGUAGE_ATTENTION_PATTERNS
    pattern = LANGUAGE_ATTENTION_PATTERNS['qwen25']
    targets = [name for name, module in model.named_modules()
               if re.fullmatch(pattern, name) and isinstance(module, torch.nn.Linear)]
    if not targets:
        attention_names = [name for name, _ in model.named_modules() if 'self_attn' in name and name.endswith('q_proj')]
        raise RuntimeError(f'No language attention LoRA targets found; q_proj examples: {attention_names[:10]}')
    print(f'Language attention LoRA targets: {len(targets)}; examples: {targets[:4]}', flush=True)
    model.config.use_cache = False
    model = get_peft_model(model, LoraConfig(r=64, lora_alpha=128, lora_dropout=0.0,
                                             target_modules=targets, bias='none', task_type='CAUSAL_LM'))
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    model.train()
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=args.learning_rate)
    root = Path(__file__).resolve().parents[1]
    code_paths = [Path(__file__), root / 'src/video_tldpo/unified.py', root / 'src/video_tldpo/training/video_tldpo.py',
                  root / 'src/video_tldpo/training/checkpoint.py',
                  root / 'src/video_tldpo/data/span_alignment.py', root / 'src/video_tldpo/data/video_feedback.py',
                  root / 'src/video_tldpo/video/evidence_mask.py', root / 'src/video_tldpo/models/vlm_backends.py',
                  *sorted((root / 'src/video_tldpo/losses').glob('*.py'))]
    model_dir = Path(args.model).resolve()
    config = {'input_sha256': file_sha256(args.input), 'model': str(model_dir),
              'model_revision': args.model_revision, 'model_config_sha256': file_sha256(model_dir / 'config.json'),
              'model_index_sha256': file_sha256(model_dir / 'model.safetensors.index.json'),
              'code_sha256': {str(path.relative_to(root)): file_sha256(path) for path in code_paths},
              'frames': args.frames, 'max_steps': args.max_steps, 'epochs': args.epochs,
              'learning_rate': args.learning_rate, 'beta': args.beta,
              'condition_weight': args.condition_weight, 'seed': args.seed}
    config.update(algorithm='video_tldpo_experimental', annotation_count=len(rows),
                  reference='base_checkpoint_with_lora_disabled', model_revision_verified=False,
                  gradient_accumulation=1, lr_schedule='constant', resume_supported=True)
    fingerprint = config_fingerprint(config)
    checkpoint = args.output / 'training_checkpoint.pt'
    if args.resume:
        step = load_checkpoint(checkpoint, model, optimizer, fingerprint=fingerprint)
        print(f'Resumed checkpoint at step {step}', flush=True)
    else:
        args.output.mkdir(parents=True, exist_ok=False)
        (args.output / 'run_config.json').write_text(json.dumps(config, indent=2) + '\n')
        step = 0
        save_reviewed_checkpoint(checkpoint, model, optimizer, step=step, fingerprint=fingerprint)
    target_steps = min(len(rows) * args.epochs, args.max_steps or len(rows) * args.epochs)
    if step > target_steps:
        raise ValueError('Checkpoint step exceeds configured training length')
    if args.stop_after is not None and args.stop_after <= step:
        raise ValueError('stop-after must be greater than checkpoint step')
    attempt = f'{time.time_ns()}'
    with (args.output / 'metrics.jsonl').open('a') as log:
        for epoch in range(args.epochs):
            for index, row in enumerate(rows):
                if epoch * len(rows) + index < step:
                    continue
                if step >= target_steps:
                    break
                frames, indices, fps, total = _sample_video(row['video_path'], args.frames)
                original, masked, chosen, rejected = prepare_example(row, processor, frames, indices, fps, total)
                optimizer.zero_grad(set_to_none=True)
                loss, info = full_video_tldpo_loss(model, original, masked, chosen, rejected,
                                                   beta=args.beta, condition_weight=args.condition_weight)
                if not torch.isfinite(loss):
                    raise FloatingPointError('Non-finite loss for ' + row['sample_id'])
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                step += 1
                metrics = {'step': step, 'epoch': epoch, 'sample_id': row['sample_id'], 'attempt': attempt,
                           'loss': float(loss.detach()), 'frames': indices,
                           **{k: float(v.reshape(-1)[0]) for k, v in info.items()}}
                log.write(json.dumps(metrics) + '\n')
                log.flush()
                print(json.dumps(metrics), flush=True)
                if step % args.save_every == 0 or step == target_steps or step == args.stop_after:
                    save_reviewed_checkpoint(checkpoint, model, optimizer, step=step, fingerprint=fingerprint)
                if step == args.stop_after and step < target_steps:
                    print(f'Stopped after checkpoint step {step}; resume with --resume', flush=True)
                    return
                if step >= target_steps:
                    break
            if step >= target_steps:
                break
    model.save_pretrained(args.output / 'adapter', safe_serialization=True)
    print(f'TRAINING COMPLETE: steps={step}, adapter={args.output / "adapter"}', flush=True)


if __name__ == '__main__':
    main()
