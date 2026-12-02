"""Deterministic video extension: mask reviewed temporal/spatial evidence."""
import math


def mask_reviewed_evidence(frames, timestamps_seconds, evidence):
    """Return copies of RGB PIL frames; fail if sampling misses any evidence.

    A missing box means the whole frame during that interval is evidence.
    Boxes use normalized xyxy coordinates on the unmodified decoded frame.
    """
    from PIL import ImageDraw
    if not frames or len(frames) != len(timestamps_seconds) or not evidence:
        raise ValueError("frames, matching timestamps and evidence are required")
    if any(not math.isfinite(t) or t < 0 for t in timestamps_seconds):
        raise ValueError("invalid sampled frame timestamp")
    out = [frame.convert("RGB").copy() for frame in frames]
    for item in evidence:
        start, end = item["start_seconds"], item["end_seconds"]
        matches = [i for i, timestamp in enumerate(timestamps_seconds) if start <= timestamp <= end]
        if not matches:
            raise ValueError("sampled frames do not cover evidence interval")
        for index in matches:
            frame = out[index]
            box = item.get("bbox_xyxy_normalized")
            if box is None:
                frame.paste((0, 0, 0), (0, 0, frame.width, frame.height))
            else:
                x1, y1, x2, y2 = box
                if not (0 <= x1 < x2 <= 1 and 0 <= y1 < y2 <= 1):
                    raise ValueError("invalid normalized box")
                left, top = math.floor(x1 * frame.width), math.floor(y1 * frame.height)
                right, bottom = math.ceil(x2 * frame.width), math.ceil(y2 * frame.height)
                ImageDraw.Draw(frame).rectangle((left, top, right - 1, bottom - 1), fill=(0, 0, 0))
    return out
