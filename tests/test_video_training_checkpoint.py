import random
import sys
import types

import numpy as np
import pytest
import torch

from video_tldpo.training.checkpoint import config_fingerprint, load_checkpoint, save_reviewed_checkpoint


def test_checkpoint_restores_optimizer_rng_and_validates_config(tmp_path, monkeypatch):
    fake = types.ModuleType('peft')
    fake.get_peft_model_state_dict = lambda model: {'weight': model.weight.detach().clone()}
    fake.set_peft_model_state_dict = lambda model, state: model.weight.data.copy_(state['weight'])
    monkeypatch.setitem(sys.modules, 'peft', fake)
    monkeypatch.setattr(torch.cuda, 'get_rng_state_all', lambda: [])
    monkeypatch.setattr(torch.cuda, 'set_rng_state_all', lambda states: None)
    model = torch.nn.Linear(2, 1, bias=False)
    opt = torch.optim.AdamW(model.parameters())
    model(torch.ones(1, 2)).sum().backward()
    opt.step()
    saved_weight = model.weight.detach().clone()
    fp = config_fingerprint({'data': 'original', 'lr': 0.1})
    path = tmp_path / 'checkpoint.pt'
    save_reviewed_checkpoint(path, model, opt, step=3, fingerprint=fp)
    expected = (random.random(), np.random.rand(), torch.rand(1))
    model.weight.data.zero_()
    assert load_checkpoint(path, model, opt, fingerprint=fp) == 3
    actual = (random.random(), np.random.rand(), torch.rand(1))
    assert torch.equal(model.weight, saved_weight)
    assert actual[0] == expected[0] and actual[1] == expected[1]
    assert torch.equal(actual[2], expected[2])
    assert opt.state
    with pytest.raises(ValueError, match='does not match'):
        load_checkpoint(path, model, opt, fingerprint='incorrect')
    assert not (tmp_path / 'checkpoint.pt.tmp').exists()
