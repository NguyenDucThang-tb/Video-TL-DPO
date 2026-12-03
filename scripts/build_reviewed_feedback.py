#!/usr/bin/env python3
"""Export explicitly reviewed paired-audit decisions; never auto-approve."""
import argparse
import hashlib
import json
import math
from pathlib import Path

from video_tldpo.data.video_feedback import validate_proposal, validate_reviewed_for_condition
from video_tldpo.data.feedback_protocol import _unique_span


def manual_proposal(record, decision):
    rejected = record.get('policy_answer')
    if not isinstance(rejected, str) or not rejected.strip():
        raise ValueError('Manual annotation requires the original policy answer')
    original = decision.get('rejected_span')
    replacement = decision.get('replacement')
    span = _unique_span(rejected, original, 'rejected_span')
    if not isinstance(replacement, str) or not replacement.strip() or replacement == original:
        raise ValueError('Manual replacement must be nonempty and differ from rejected span')
    if not isinstance(decision.get('evidence'), list):
        raise ValueError('Manual annotation requires an evidence list')
    start, end = span['start'], span['end']
    chosen = rejected[:start] + replacement + rejected[end:]
    return validate_proposal({'sample_id': record['sample_id'], 'pair_id': record['sample_id'],
                              'split': 'train', 'video_path': record['video_path'],
                              'question': record['question'], 'rejected': rejected, 'chosen': chosen,
                              'rejected_target_spans': [span],
                              'chosen_target_spans': [{'start': start, 'end': start + len(replacement), 'text': replacement}],
                              'evidence': decision.get('evidence'), 'feedback_model': None,
                              'annotation_origin': 'human_manual',
                              'annotation_verified': False, 'condition_eligible': False})


def reviewed_rows(paired_rows, decisions):
    paired = {}
    for row in paired_rows:
        key = row.get('sample_id')
        if not isinstance(key, str) or not key or key in paired:
            raise ValueError('Missing or duplicate paired sample ID')
        paired[key] = row
    seen = set()
    for decision in decisions:
        key = decision.get('sample_id')
        if not isinstance(key, str) or not key or key in seen or key not in paired:
            raise ValueError('Missing, duplicate or unknown decision sample ID')
        seen.add(key)
        if decision.get('decision') == 'reject':
            continue
        if decision.get('decision') != 'accept':
            raise ValueError('Decision must be accept or reject')
        reviewer = decision.get('reviewer')
        if not isinstance(reviewer, str) or not reviewer.strip():
            raise ValueError('Accepted annotation requires reviewer identity')
        for field in ('video_watched', 'policy_error_confirmed', 'full_correction_confirmed', 'evidence_confirmed'):
            if decision.get(field) is not True:
                raise ValueError('Accepted annotation requires explicit ' + field)
        variant = decision.get('variant')
        if variant not in ('with_reference', 'without_reference', 'manual'):
            raise ValueError('Accepted annotation requires feedback variant')
        record = paired[key]
        if variant == 'manual':
            proposal = manual_proposal(record, decision)
        else:
            candidate = record.get(variant)
            if not isinstance(candidate, dict) or candidate.get('status') != 'ok' or not isinstance(candidate.get('proposal'), dict):
                raise ValueError('Accepted annotation requires a valid proposal')
            proposal = validate_proposal(candidate['proposal'])
        if (proposal['sample_id'] != key or proposal['video_path'] != record.get('video_path')
                or proposal['question'] != record.get('question')
                or proposal['rejected'] != record.get('policy_answer')):
            raise ValueError('Proposal and paired source differ')
        fps, indices = record.get('source_fps'), record.get('frame_indices')
        if (isinstance(fps, bool) or not isinstance(fps, (int, float)) or not math.isfinite(fps) or fps <= 0
                or not isinstance(indices, list) or not indices
                or any(type(i) is not int or i < 0 for i in indices)):
            raise ValueError('Missing valid frame sampling metadata')
        if not proposal['evidence'] or any(not any(e['start_seconds'] <= i / fps <= e['end_seconds'] for i in indices)
                                           for e in proposal['evidence']):
            raise ValueError('Each evidence interval must contain a sampled frame')
        result = dict(proposal, annotation_verified=True, condition_eligible=True,
                      reviewer=reviewer.strip(), review_variant=variant,
                      review_notes=decision.get('notes', ''))
        yield validate_reviewed_for_condition(result)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--paired', required=True, type=Path)
    p.add_argument('--decisions', required=True, type=Path)
    p.add_argument('--output', required=True, type=Path)
    args = p.parse_args()
    def read(path):
        with path.open(encoding='utf-8') as f:
            return [json.loads(line) for line in f if line.strip()]
    rows = list(reviewed_rows(read(args.paired), read(args.decisions)))
    if not rows:
        raise ValueError('No accepted annotations; nothing written')
    paired_hash = hashlib.sha256(args.paired.read_bytes()).hexdigest()
    decisions_hash = hashlib.sha256(args.decisions.read_bytes()).hexdigest()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x', encoding='utf-8') as f:
        for row in rows:
            row.update(review_source_paired_sha256=paired_hash, review_decisions_sha256=decisions_hash)
            f.write(json.dumps(row, ensure_ascii=False) + '\n')
    print(json.dumps({'reviewed': len(rows), 'output': str(args.output),
                      'paired_sha256': paired_hash, 'decisions_sha256': decisions_hash}))


if __name__ == '__main__':
    main()
