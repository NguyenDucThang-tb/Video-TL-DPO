#!/usr/bin/env python3
"""Full-response Vanilla DPO on CounterVid textual video preferences."""
import argparse
import json
from pathlib import Path
import re
import time

from video_tldpo.training.checkpoint import config_fingerprint, file_sha256, load_checkpoint, save_reviewed_checkpoint


def read_bundle(path):
    bundle = json.loads(path.read_text())
    if bundle.get('version') != 'countervid_textual_dpo_v1':
        raise ValueError('Unexpected input bundle')
    root = Path(bundle['data_root']).resolve()
    for split in ('train', 'validation'):
        if file_sha256(root / split / 'metadata.parquet') != bundle[f'{split}_metadata_sha256']:
            raise ValueError('Dataset metadata changed: ' + split)
    rows = bundle['rows']
    if len(rows) != 2592 or len({r['sample_id'] for r in rows}) != len(rows):
        raise ValueError('Expected 2592 unique training pairs')
    for row in rows:
        video = Path(row['video_path']).resolve()
        if (row.get('split') != 'train' or not video.is_relative_to((root / 'train').resolve()) or not video.is_file()
                or not all(isinstance(row.get(k), str) and row[k].strip() for k in ('question', 'chosen', 'rejected'))
                or row['chosen'] == row['rejected']):
            raise ValueError('Invalid training pair: ' + row.get('sample_id', '?'))
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input', type=Path, required=True)
    p.add_argument('--model', type=Path, required=True)
    p.add_argument('--model-revision', required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--frames', type=int, default=8)
    p.add_argument('--epochs', type=int, default=1)
    p.add_argument('--max-steps', type=int)
    p.add_argument('--learning-rate', type=float, default=1e-5)
    p.add_argument('--beta', type=float, default=0.1)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--save-every', type=int, default=10)
    p.add_argument('--stop-after', type=int)
    p.add_argument('--resume', action='store_true')
    a = p.parse_args()
    if (a.frames < 2 or a.frames % 2 or a.epochs < 1 or a.beta <= 0 or a.learning_rate <= 0 or a.save_every < 1
            or (a.max_steps is not None and a.max_steps < 1) or (a.stop_after is not None and a.stop_after < 1)):
        p.error('Invalid arguments')
    if a.resume and not (a.output / 'training_checkpoint.pt').is_file():
        p.error('Missing checkpoint')
    if not a.resume and a.output.exists():
        p.error('Output already exists')
    if (a.output / 'adapter').exists():
        p.error('Completed adapter exists')
    rows = read_bundle(a.input)
    import numpy as np
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration, set_seed
    from video_tldpo.models.vlm_backends import _sample_video
    from video_tldpo.training.video_tldpo import response_logps
    from video_tldpo.losses.vanilla_dpo import dpo_loss
    from video_tldpo.unified import LANGUAGE_ATTENTION_PATTERNS
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA required')
    set_seed(a.seed)
    processor = AutoProcessor.from_pretrained(a.model, local_files_only=True, use_fast=True)
    base = Qwen2_5_VLForConditionalGeneration.from_pretrained(a.model, local_files_only=True,
                                                               torch_dtype=torch.bfloat16, device_map={'': 0})
    if base.config.model_type != 'qwen2_5_vl':
        raise ValueError('Unexpected model architecture')
    pattern = LANGUAGE_ATTENTION_PATTERNS['qwen25']
    targets = [n for n, m in base.named_modules() if re.fullmatch(pattern, n) and isinstance(m, torch.nn.Linear)]
    if not targets:
        raise ValueError('No language attention LoRA targets')
    print('LoRA targets:', len(targets), flush=True)
    base.config.use_cache = False
    model = get_peft_model(base, LoraConfig(r=64, lora_alpha=128, lora_dropout=0.0,
                                             target_modules=targets, bias='none', task_type='CAUSAL_LM'))
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    model.train()
    optimizer = torch.optim.AdamW((x for x in model.parameters() if x.requires_grad), lr=a.learning_rate)
    root = Path(__file__).resolve().parents[1]
    code = [Path(__file__), root / 'src/video_tldpo/training/checkpoint.py',
            root / 'src/video_tldpo/training/video_tldpo.py', root / 'src/video_tldpo/models/vlm_backends.py',
            root / 'src/video_tldpo/unified.py', root / 'src/video_tldpo/losses/vanilla_dpo.py']
    config = {'objective': 'countervid_textual_full_response_vanilla_dpo', 'input_sha256': file_sha256(a.input),
              'model_path': str(a.model.resolve()), 'model_revision_label': a.model_revision,
              'model_config_sha256': file_sha256(a.model / 'config.json'),
              'model_index_sha256': file_sha256(a.model / 'model.safetensors.index.json'),
              'code_sha256': {str(x.relative_to(root)): file_sha256(x) for x in code},
              'frames': a.frames, 'epochs': a.epochs, 'max_steps': a.max_steps,
              'beta': a.beta, 'learning_rate': a.learning_rate, 'seed': a.seed,
              'batch_size': 1, 'scheduler': 'constant', 'lora_r': 64, 'lora_alpha': 128,
              'reference': 'base_lora_disabled'}
    fingerprint = config_fingerprint(config)
    checkpoint = a.output / 'training_checkpoint.pt'
    if a.resume:
        step = load_checkpoint(checkpoint, model, optimizer, fingerprint=fingerprint)
        print('Resumed checkpoint at step', step, flush=True)
    else:
        a.output.mkdir(parents=True, exist_ok=False)
        (a.output / 'run_config.json').write_text(json.dumps(config, indent=2) + '\n')
        step = 0
        save_reviewed_checkpoint(checkpoint, model, optimizer, step=step, fingerprint=fingerprint)
    target = min(len(rows) * a.epochs, a.max_steps or len(rows) * a.epochs)
    if step > target or (a.stop_after is not None and a.stop_after <= step):
        raise ValueError('Invalid checkpoint step or stop-after')
    attempt = str(time.time_ns())
    with (a.output / 'metrics.jsonl').open('a') as log:
        while step < target:
            row = rows[step % len(rows)]
            frames, indices, fps, total = _sample_video(row['video_path'], a.frames)
            messages = [{'role': 'user', 'content': [{'type': 'video'}, {'type': 'text', 'text': row['question']}]}]
            prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            video = torch.from_numpy(np.asarray(frames)).permute(0, 3, 1, 2)
            batch = processor(text=[prompt], videos=[video], fps=len(indices) / (total / fps), return_tensors='pt')
            tokens = [processor.tokenizer(row[k], add_special_tokens=False)['input_ids'] for k in ('chosen', 'rejected')]
            if any(not token for token in tokens):
                raise ValueError('Empty tokenized answer')
            optimizer.zero_grad(set_to_none=True)
            with model.disable_adapter():
                rc, rr = [response_logps(model, batch, token, False).sum(-1) for token in tokens]
            pc, pr = [response_logps(model, batch, token, True).sum(-1) for token in tokens]
            loss, info = dpo_loss(pc, pr, rc, rr, a.beta)
            if not torch.isfinite(loss):
                raise FloatingPointError('Nonfinite loss: ' + row['sample_id'])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            step += 1
            record = {'step': step, 'attempt': attempt, 'sample_id': row['sample_id'],
                      'loss': float(loss.detach()), 'margin': float(info['margin'].reshape(-1)[0]),
                      'frame_indices': indices, 'answer_tokens': [len(x) for x in tokens]}
            log.write(json.dumps(record) + '\n'); log.flush()
            print(json.dumps(record), flush=True)
            if step % a.save_every == 0 or step == target or step == a.stop_after:
                save_reviewed_checkpoint(checkpoint, model, optimizer, step=step, fingerprint=fingerprint)
            if step == a.stop_after and step < target:
                print(f'Stopped after checkpoint step {step}; resume with --resume', flush=True)
                return
    model.save_pretrained(a.output / 'adapter', safe_serialization=True)
    print(f'VANILLA DPO TRAIN COMPLETE: steps={step}; adapter={a.output / "adapter"}', flush=True)


if __name__ == '__main__':
    main()
