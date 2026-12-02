"""Qwen2.5-VL target-span and masked-video scoring for video TL-DPO."""
from contextlib import nullcontext

from video_tldpo.data.span_alignment import target_token_mask
from video_tldpo.data.video_feedback import validate_reviewed_for_condition
from video_tldpo.losses.target_condition import target_condition_loss
from video_tldpo.losses.target_generation import target_generation_loss


def tokenized_response(tokenizer, text, spans):
    if not getattr(tokenizer, 'is_fast', False):
        raise ValueError('A fast tokenizer with offset mappings is required')
    encoded = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    ids = encoded['input_ids']
    mask = target_token_mask(text, encoded['offset_mapping'], spans)
    if not ids or len(ids) != len(mask):
        raise ValueError('Invalid response token alignment')
    return ids, mask


def prepare_example(row, processor, frames, indices, fps, total):
    import numpy as np
    import torch
    from PIL import Image
    from video_tldpo.video.evidence_mask import mask_reviewed_evidence

    validate_reviewed_for_condition(row)
    duration = total / fps
    for item in row['evidence']:
        if item['end_seconds'] > duration:
            raise ValueError('Reviewed evidence extends beyond original video duration')
    images = [Image.fromarray(frame).convert('RGB') for frame in frames]
    masked = mask_reviewed_evidence(images, [index / fps for index in indices], row['evidence'])
    messages = [{'role': 'user', 'content': [{'type': 'video'}, {'type': 'text', 'text': row['question']}]}]
    prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

    def encode(video):
        tensor = torch.from_numpy(np.stack(video)).permute(0, 3, 1, 2)
        return processor(text=[prompt], videos=[tensor], fps=len(indices) / duration, return_tensors='pt')

    original = encode(images)
    obscured = encode(masked)
    if not torch.equal(original['input_ids'], obscured['input_ids']):
        raise RuntimeError('Original and masked prompts have different token IDs')
    if not torch.equal(original['video_grid_thw'], obscured['video_grid_thw']):
        raise RuntimeError('Original and masked video grids differ')
    chosen = tokenized_response(processor.tokenizer, row['chosen'], row['chosen_target_spans'])
    rejected = tokenized_response(processor.tokenizer, row['rejected'], row['rejected_target_spans'])
    return original, obscured, chosen, rejected


def response_logps(model, prompt, ids, with_grad):
    import torch
    import torch.nn.functional as F
    device = model.device
    batch = {key: value.to(device) if hasattr(value, 'to') else value for key, value in prompt.items()}
    response = torch.tensor([ids], device=device, dtype=batch['input_ids'].dtype)
    prompt_length = batch['input_ids'].shape[1]
    batch['input_ids'] = torch.cat((batch['input_ids'], response), dim=1)
    batch['attention_mask'] = torch.cat((batch['attention_mask'], torch.ones_like(response)), dim=1)
    if 'token_type_ids' in batch:
        batch['token_type_ids'] = torch.cat((batch['token_type_ids'], torch.zeros_like(response)), dim=1)
    with nullcontext() if with_grad else torch.no_grad():
        logits = model(**batch, use_cache=False).logits[:, prompt_length - 1:-1, :].float()
        if logits.shape[1] != len(ids):
            raise RuntimeError('Unexpected response logits shape')
        return F.log_softmax(logits, dim=-1).gather(-1, response.unsqueeze(-1)).squeeze(-1)


def full_video_tldpo_loss(model, original, masked, chosen, rejected, *, beta=0.1, condition_weight=1.0):
    import torch
    if beta <= 0 or condition_weight < 0:
        raise ValueError('Invalid loss coefficients')
    chosen_ids, chosen_mask = chosen
    rejected_ids, rejected_mask = rejected
    with model.disable_adapter():
        rc = response_logps(model, original, chosen_ids, False)
        rr = response_logps(model, original, rejected_ids, False)
        rm = response_logps(model, masked, chosen_ids, False)
    pc = response_logps(model, original, chosen_ids, True)
    pr = response_logps(model, original, rejected_ids, True)
    pm = response_logps(model, masked, chosen_ids, True)
    mc = torch.tensor([chosen_mask], device=pc.device, dtype=torch.bool)
    mr = torch.tensor([rejected_mask], device=pr.device, dtype=torch.bool)
    gen, gen_info = target_generation_loss(pc, pr, rc, rr, mc, mr, beta)
    cond, cond_info = target_condition_loss(pc.sum(-1), pm.sum(-1), rc.sum(-1), rm.sum(-1), beta)
    return gen + condition_weight * cond, {'target_generation': gen.detach(), 'target_condition': cond.detach(),
                                            'generation_margin': gen_info['margin'],
                                            'condition_margin': cond_info['margin']}
