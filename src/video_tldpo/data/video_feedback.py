"""Conservative contract for proposed video TL-DPO feedback annotations.

Temporal intervals and boxes are a project extension, not paper annotations.
They remain unverified until reviewed against the original video.
"""
import math

FEEDBACK_MODEL = "Qwen/Qwen3-VL-32B-Instruct"


def _spans(text, spans, key):
    if not isinstance(spans, list) or not spans:
        raise ValueError(key + " must contain at least one exact target span")
    for span in spans:
        if not isinstance(span, dict):
            raise ValueError("invalid " + key)
        start, end = span.get("start"), span.get("end")
        if (type(start) is not int or type(end) is not int or
                not 0 <= start < end <= len(text) or text[start:end] != span.get("text")):
            raise ValueError("invalid " + key + " character offsets")


def validate_proposal(row):
    """Validate structure only; never treat feedback as ground truth."""
    for key in ("sample_id", "pair_id", "video_path", "question", "chosen", "rejected"):
        if not isinstance(row.get(key), str) or not row[key].strip():
            raise ValueError("missing " + key)
    if row.get("split") != "train":
        raise ValueError("feedback data must be from the train split")
    if row["chosen"] == row["rejected"]:
        raise ValueError("chosen and rejected must differ")
    _spans(row["chosen"], row.get("chosen_target_spans"), "chosen_target_spans")
    _spans(row["rejected"], row.get("rejected_target_spans"), "rejected_target_spans")
    origin = row.get('annotation_origin', 'model_proposal')
    if origin == 'human_manual':
        if row.get('feedback_model') is not None:
            raise ValueError('human manual annotation must not claim a feedback model')
    elif origin != 'model_proposal' or row.get('feedback_model') != FEEDBACK_MODEL:
        raise ValueError("unexpected feedback model or annotation origin")
    if row.get("annotation_verified") is not False or row.get("condition_eligible") is not False:
        raise ValueError("model proposals must remain unverified and ineligible")
    for item in row.get("evidence", []):
        if not isinstance(item, dict):
            raise ValueError("invalid evidence")
        start, end = item.get("start_seconds"), item.get("end_seconds")
        if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v)
               for v in (start, end)) or not 0 <= start < end:
            raise ValueError("invalid evidence interval")
        box = item.get("bbox_xyxy_normalized")
        if box is not None and (not isinstance(box, list) or len(box) != 4 or
                any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for v in box) or
                not (0 <= box[0] < box[2] <= 1 and 0 <= box[1] < box[3] <= 1)):
            raise ValueError("invalid normalized evidence box")
    return row


def validate_reviewed_for_condition(row):
    """Require explicit reviewed evidence before visual masking."""
    proposal = dict(row, annotation_verified=False, condition_eligible=False)
    validate_proposal(proposal)
    if row.get("annotation_verified") is not True or row.get("condition_eligible") is not True:
        raise ValueError("target condition requires independently verified evidence")
    if not row.get("evidence"):
        raise ValueError("target condition requires evidence")
    if not isinstance(row.get("reviewer"), str) or not row["reviewer"].strip():
        raise ValueError("reviewer identity required")
    return row
