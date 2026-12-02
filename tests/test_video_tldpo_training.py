from contextlib import contextmanager

import pytest
import torch

from video_tldpo.training.video_tldpo import full_video_tldpo_loss, tokenized_response


class CharacterTokenizer:
    is_fast = True

    def __call__(self, text, **kwargs):
        return {'input_ids': [ord(c) for c in text], 'offset_mapping': [(i, i + 1) for i in range(len(text))]}


def test_target_alignment_and_requires_fast_tokenizer():
    token_ids, mask = tokenized_response(CharacterTokenizer(), 'red car', [{'start': 0, 'end': 3, 'text': 'red'}])
    assert len(token_ids) == len(mask) == 7
    assert mask == [True, True, True, False, False, False, False]
    tokenizer = CharacterTokenizer()
    tokenizer.is_fast = False
    with pytest.raises(ValueError, match='fast tokenizer'):
        tokenized_response(tokenizer, 'x', [{'start': 0, 'end': 1, 'text': 'x'}])


def test_combined_loss_has_policy_gradients(monkeypatch):
    from video_tldpo.training import video_tldpo

    class Model:
        def __init__(self):
            self.weight = torch.tensor(0.2, requires_grad=True)
            self.disabled = False

        @contextmanager
        def disable_adapter(self):
            self.disabled = True
            try:
                yield
            finally:
                self.disabled = False

    def scores(model, prompt, ids, with_grad):
        assert with_grad != model.disabled
        base = torch.tensor([[prompt * x for x in ids]], dtype=torch.float32)
        return base + (model.weight * base if with_grad else 0)

    monkeypatch.setattr(video_tldpo, 'response_logps', scores)
    model = Model()
    loss, info = full_video_tldpo_loss(model, 1.0, 0.5,
                                       ([1, 2], [True, False]), ([3], [True]))
    loss.backward()
    assert torch.isfinite(loss)
    assert model.weight.grad is not None and model.weight.grad.abs() > 0
    assert set(info) == {'target_generation', 'target_condition', 'generation_margin', 'condition_margin'}
