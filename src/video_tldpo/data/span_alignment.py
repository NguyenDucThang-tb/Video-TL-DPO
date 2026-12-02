"""Strict character-to-token target alignment for response-only token IDs."""


def target_token_mask(text, offsets, spans):
    """Return one bool per token; fail rather than silently widen target content.

    Offsets are character offsets into the exact response string, not the
    multimodal prompt. Non-whitespace outside a target span cannot be included.
    """
    if not isinstance(text, str) or not isinstance(spans, list) or not spans:
        raise ValueError('Text and at least one target span are required')
    target = [False] * len(text)
    for span in spans:
        if not isinstance(span, dict):
            raise ValueError('Invalid target span')
        start, end = span.get('start'), span.get('end')
        if type(start) is not int or type(end) is not int or not 0 <= start < end <= len(text):
            raise ValueError('Invalid target span offsets')
        if text[start:end] != span.get('text'):
            raise ValueError('Target text does not match span offsets')
        for pos in range(start, end):
            target[pos] = True
    covered = [False] * len(text)
    mask = []
    for pair in offsets:
        if len(pair) != 2 or any(type(v) is not int for v in pair):
            raise ValueError('Invalid tokenizer offsets')
        start, end = pair
        if not 0 <= start <= end <= len(text):
            raise ValueError('Tokenizer offset outside response')
        selected = any(target[start:end])
        if selected:
            if any(not target[i] and not text[i].isspace() for i in range(start, end)):
                raise ValueError('Token overlaps non-target characters; target span is ambiguous')
            for pos in range(start, end):
                covered[pos] = True
        mask.append(selected)
    if not any(mask) or any(target[i] and not text[i].isspace() and not covered[i] for i in range(len(text))):
        raise ValueError('Target span is not fully covered by tokens')
    return mask
