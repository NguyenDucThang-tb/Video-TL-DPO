import pytest

from video_tldpo.data.span_alignment import target_token_mask


def test_target_alignment_allows_whitespace_in_token():
    text = 'It is blue.'
    spans = [{'start': 6, 'end': 10, 'text': 'blue'}]
    assert target_token_mask(text, [(0, 2), (2, 5), (5, 10), (10, 11)], spans) == [False, False, True, False]


def test_rejects_token_crossing_nonwhitespace_boundary():
    with pytest.raises(ValueError, match='non-target'):
        target_token_mask('redblue', [(0, 7)], [{'start': 3, 'end': 7, 'text': 'blue'}])


def test_rejects_bad_offsets_and_missing_coverage():
    with pytest.raises(ValueError, match='match'):
        target_token_mask('hello', [(0, 5)], [{'start': 0, 'end': 5, 'text': 'wrong'}])
    with pytest.raises(ValueError, match='covered'):
        target_token_mask('hello', [(0, 2)], [{'start': 0, 'end': 5, 'text': 'hello'}])
