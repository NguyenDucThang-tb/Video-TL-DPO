import re
from video_tldpo.unified import LANGUAGE_ATTENTION_PATTERNS


def test_qwen25_language_attention_patterns():
    pattern = LANGUAGE_ATTENTION_PATTERNS['qwen25']
    assert re.fullmatch(pattern, 'model.layers.0.self_attn.q_proj')
    assert re.fullmatch(pattern, 'model.language_model.layers.17.self_attn.o_proj')
    assert not re.fullmatch(pattern, 'visual.blocks.0.self_attn.q_proj')
    assert not re.fullmatch(pattern, 'model.layers.0.mlp.q_proj')
