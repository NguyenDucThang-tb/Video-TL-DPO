"""Atomic, configuration-bound local checkpoints for reviewed-video training."""
import hashlib
import json
import os
import random
from pathlib import Path


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def config_fingerprint(config):
    payload = json.dumps(config, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
    return hashlib.sha256(payload).hexdigest()


def save_checkpoint(model, optimizer, scheduler, state, directory):
    """Preserve the existing trainer checkpoint interface."""
    import torch
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(directory / 'adapter')
    torch.save({'optimizer': optimizer.state_dict(), 'scheduler': scheduler.state_dict() if scheduler else None,
                'state': state}, directory / 'trainer.pt')
    (directory / 'config_snapshot.json').write_text(json.dumps(state, ensure_ascii=False, indent=2, default=str))


def save_reviewed_checkpoint(path, model, optimizer, *, step, fingerprint):
    import numpy as np
    import torch
    from peft import get_peft_model_state_dict
    path = Path(path)
    state = {'version': 1, 'fingerprint': fingerprint, 'step': step,
             'adapter': get_peft_model_state_dict(model), 'optimizer': optimizer.state_dict(),
             'python_rng': random.getstate(), 'numpy_rng': np.random.get_state(),
             'torch_rng': torch.get_rng_state(), 'cuda_rng': torch.cuda.get_rng_state_all()}
    temporary = path.with_name(path.name + '.tmp')
    try:
        with temporary.open('wb') as handle:
            torch.save(state, handle)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def load_checkpoint(path, model, optimizer, *, fingerprint):
    import numpy as np
    import torch
    from peft import set_peft_model_state_dict
    # Checkpoints are pickle files: load only trusted, locally generated files.
    state = torch.load(path, map_location='cpu', weights_only=False)
    if state.get('version') != 1 or state.get('fingerprint') != fingerprint:
        raise ValueError('Checkpoint configuration or training data does not match')
    if type(state.get('step')) is not int or state['step'] < 0:
        raise ValueError('Invalid checkpoint step')
    set_peft_model_state_dict(model, state['adapter'])
    optimizer.load_state_dict(state['optimizer'])
    random.setstate(state['python_rng'])
    np.random.set_state(state['numpy_rng'])
    torch.set_rng_state(state['torch_rng'])
    torch.cuda.set_rng_state_all(state['cuda_rng'])
    return state['step']
