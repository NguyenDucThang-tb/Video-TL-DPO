#!/usr/bin/env python3
"""Generate policy answers or unreviewed Qwen3 feedback in separate GPU jobs."""
import argparse
import json
from pathlib import Path

from video_tldpo.data.feedback_protocol import feedback_prompt, parse_feedback


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stage', choices=('policy', 'feedback'), required=True)
    p.add_argument('--input', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--model', required=True, help='Local model directory or HF model ID')
    p.add_argument('--revision', required=True, help='Model revision label; verify it against the local model snapshot')
    p.add_argument('--frames', type=int, default=8)
    p.add_argument('--max-new-tokens', type=int, default=256)
    p.add_argument('--limit', type=int, default=None)
    p.add_argument('--temporal-only', action='store_true', help='Require null boxes in feedback')
    p.add_argument('--without-reference', action='store_true', help='Do not include reference in feedback prompt')
    args = p.parse_args()
    if args.frames < 2 or args.frames % 2 or args.max_new_tokens < 1 or (args.limit is not None and args.limit < 1):
        p.error('frames must be even and >= 2; token and limit values must be positive')
    if args.output.exists():
        p.error('output already exists; use a new file to avoid overwriting results')

    import torch
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration, Qwen3VLForConditionalGeneration
    from video_tldpo.models.vlm_backends import _sample_video, _prepare_qwen3
    if not torch.cuda.is_available():
        raise RuntimeError('This stage requires a CUDA GPU')
    cls = Qwen2_5_VLForConditionalGeneration if args.stage == 'policy' else Qwen3VLForConditionalGeneration
    config = dict(local_files_only=True)
    model = cls.from_pretrained(args.model, torch_dtype=torch.bfloat16, device_map='auto', **config).eval()
    processor = AutoProcessor.from_pretrained(args.model, **config)
    actual_type = model.config.model_type
    if actual_type != ('qwen2_5_vl' if args.stage == 'policy' else 'qwen3_vl'):
        raise ValueError('Unexpected model architecture: ' + str(actual_type))
    if args.stage == 'feedback':
        text_config = getattr(model.config, 'text_config', model.config)
        if (getattr(text_config, 'num_hidden_layers', None) != 64 or
                getattr(text_config, 'hidden_size', None) != 5120):
            raise ValueError('Feedback model is not the expected Qwen3-VL-32B architecture')

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.input.open() as inputs, args.output.open('x') as output:
        for index, line in enumerate(inputs):
            if args.limit is not None and index >= args.limit:
                break
            row = json.loads(line)
            source = row if args.stage == 'policy' else row.get('source', {})
            if source.get('split') != 'train':
                raise ValueError('Only train split can be used for feedback generation')
            if args.stage == 'feedback' and row.get('status') != 'ok':
                print(json.dumps({'sample_id': row.get('sample_id'), 'status': 'skipped_policy_error'}), flush=True)
                continue
            result = {'sample_id': row['sample_id'], 'stage': args.stage, 'model': args.model,
                      'model_revision': args.revision, 'source': row, 'status': 'error'}
            if args.stage == 'feedback':
                result.update(reference_in_prompt=not args.without_reference, temporal_only=args.temporal_only)
            try:
                frames, indices, fps, total = _sample_video(source['video_path'], args.frames)
                duration = total / fps
                result.update(frame_indices=indices, source_fps=fps, duration_seconds=duration)
                if args.stage == 'policy':
                    question = row['question']
                    import numpy as np
                    video = torch.from_numpy(np.asarray(frames)).permute(0, 3, 1, 2)
                    messages = [{'role': 'user', 'content': [{'type': 'video'}, {'type': 'text', 'text': question}]}]
                    prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
                    batch = processor(text=[prompt], videos=[video], fps=len(indices) / duration, return_tensors='pt')
                    batch = {k: v.to(model.device) if hasattr(v, 'to') else v for k, v in batch.items()}
                else:
                    question = feedback_prompt(source['question'], source.get('reference_answer'), row['answer'], duration,
                                               temporal_only=args.temporal_only, include_reference=not args.without_reference)
                    prepared = _prepare_qwen3(processor, frames, indices, fps, total, question, model.device)
                    batch = prepared.encode(prepared.prompt, model.device)
                with torch.inference_mode():
                    tokens = model.generate(**batch, max_new_tokens=args.max_new_tokens, do_sample=False, num_beams=1)
                answer = processor.batch_decode(tokens[:, batch['input_ids'].shape[1]:], skip_special_tokens=True,
                                                clean_up_tokenization_spaces=False)[0].strip()
                result['answer'] = answer
                if args.stage == 'feedback':
                    result.update(parse_feedback(source, row['answer'], answer, duration_seconds=duration,
                                                 model_revision=args.revision, temporal_only=args.temporal_only))
                result['status'] = 'ok'
            except Exception as exc:
                result['error'] = f'{type(exc).__name__}: {exc}'
            output.write(json.dumps(result, ensure_ascii=False) + '\n')
            output.flush()
            print(json.dumps({'sample_id': result['sample_id'], 'status': result['status'],
                              'error': result.get('error')}, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
