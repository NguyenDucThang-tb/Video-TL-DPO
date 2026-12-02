# CounterVid video feedback pipeline: work in progress

This pipeline adapts the image TL-DPO idea to video. The dataset split is
checked before creating inputs; the feedback model's temporal intervals and
boxes are proposals, not verified annotations. This is not a reproduced result.

## Prepare inputs

Use the Python environment containing `pyarrow`:

```bash
export PYTHONPATH="$PWD/src"
python scripts/prepare_countervid_video_tldpo.py --help
python scripts/prepare_countervid_video_tldpo.py \
  --data-root /g/data/hn98/$USER/datasets/countervid \
  --output /g/data/hn98/$USER/Video-TL-DPO/outputs/countervid_inputs
```

The output directory must not already exist. Inspect its manifest and input
records before proceeding. Both textual and visual preference examples use
their annotated context/chosen video; the visual rejected video is recorded
but is not yet used by the feedback generator or the TL-DPO loss.

## Generate on GPU

The two stages must run as separate GPU jobs in a compatible environment.
They use an existing local model directory; `--revision` is an operator-supplied
provenance label and is not verified against the checkpoint. Do not use the
validation split for either stage.

```bash
python scripts/generate_video_feedback.py --stage policy \
  --input /path/to/train_inputs.jsonl --output /path/to/policy_smoke.jsonl \
  --model /path/to/Qwen2.5-VL-7B-Instruct --revision POLICY_REVISION --limit 2

python scripts/generate_video_feedback.py --stage feedback \
  --input /path/to/policy_smoke.jsonl --output /path/to/feedback_smoke.jsonl \
  --model /path/to/Qwen3-VL-32B-Instruct --revision FEEDBACK_REVISION --limit 2
```

The feedback pass checks the Qwen3 architecture dimensions against the
32B model config, but that does not prove the weights or revision. Each line
records its generation status; invalid JSON and unalignable spans are errors,
not accepted annotations. Output paths must be new. No automatic resume is
implemented. Inspect the `error` field and raw `answer` before scaling.

## Reviewed training smoke test

`scripts/train_reviewed_video_tldpo.py` connects the two losses to Qwen2.5-VL
using a LoRA-disabled frozen reference. Every input row must be an independently
reviewed proposal accepted by `validate_reviewed_for_condition`, including a
reviewer and evidence. It fails if sampled frames do not cover an evidence
interval. These conditions are not automatically satisfied by model feedback.

```bash
python scripts/train_reviewed_video_tldpo.py \
  --input /path/to/reviewed_train.jsonl --model /path/to/Qwen2.5-VL-7B-Instruct \
  --model-revision POLICY_REVISION --output /path/to/new_smoke_output --max-steps 2
```

This is an experimental implementation and has not been tested on GPU. It uses
batch size 1, a constant learning rate, and one epoch by default, unlike the
paper's complete training protocol. The revision label is not verified. The
trainer writes an atomic `training_checkpoint.pt` every `--save-every` steps;
`--resume` restores optimizer, LoRA and RNG state and checks training configuration,
input and code hashes. Only load checkpoints from trusted sources. A killed job
can repeat steps since the last checkpoint, so `metrics.jsonl` can have duplicate
step numbers across attempts. Select the final attempt when interpreting metrics.

Once independently reviewed data is available, `pbs/countervid_reviewed_smoke.pbs`
runs one step, deliberately stops, then resumes to step two. Its required PBS
variables are `VIDEO_TLDPO_PROJECT`, `VIDEO_TLDPO_ARCHIVE`, `VIDEO_TLDPO_REVIEWED`,
`VIDEO_TLDPO_MODEL`, `VIDEO_TLDPO_MODEL_REVISION`, and `VIDEO_TLDPO_SMOKE_OUT`.
Choose a new output directory for each smoke run and a valid Qwen2.5 environment.
This is not a substitute for actual GPU validation.

## Not yet implemented or verified

- A reviewed-annotation workflow and automatic dataset-to-reviewed conversion.
- A launcher for feedback generation, generation resume, and actual GPU smoke tests.
- The VideoHallucer/EventHallusion evaluation of a trained TL-DPO adapter.

Do not label existing vanilla-DPO results or the generated proposals as a
full Video-TL-DPO training run.
