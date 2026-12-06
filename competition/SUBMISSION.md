# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-hf
- Model: Qwen/Qwen3.5-4B
- Best-use tracks: white-circle, modal, nebius
- Team lead: @liamchalcroft
- Branch of the public fork that holds the final code: vlm-env-grpo
- Writeup and demo: https://huggingface.co/spaces/liamchalcroft/brainloc-demo

## What changed and why

Qwen3.5-4B becomes a tool-using brain-lesion localiser: it reads one 2D MRI slice, inspects the pixel array with
confined Python cells, and answers with bounding boxes. We added image rows to Halo's environmental GRPO and a
localiser environment in `medimg/env`, then trained an open-teacher SFT warm start and two stages of LoRA MaxRL, first on
brain_v3b train slices and then on a pool with forged lesions on healthy IXI slices. The last stage adds a White Circle policy
reward that penalises naming a diagnosis the task does not ask for. Evaluation runs under the frozen contract in
`medimg/eval/contract.toml`, with a sealed test split and one final run per model.

## Result

mAP30 on the held-out brain_v3b test split, 1171 slices from 312 patients, in tools mode: 0.21 for the base model and
32.07 for ours. Each is the mean of 3 sampling seeds at temperature 0.6, top-p 0.95 and top-k 20 on one H200; training
seed 3.

- brain_v3b test, mAP50: 0.11 to 17.56
- brain_v3b test, lesion-free IXI slices with any box: 4.8% to 8.7%; the base model answers on 3% of slices
- NOVA, external, 906 slices, tools, mAP30: 0.02 to 26.24; mAP50: 0.0 to 11.46
- NOVA, no tools, mAP30: 1.52 to 16.75
- General-capability screen, percent: IFEval strict 75.0 to 71.0, IFEval loose 76.0 to 73.0, MMLU 82.0 to 80.0,
  GSM8K 92.0 to 90.0, AI2D 82.0 to 90.0, BFCL simple 92.0 to 90.0; no difference's interval excludes zero

## How to reproduce

```bash
python3 -m medimg.eval.reproduce --model ${MODEL:-liamchalcroft/brainloc-qwen3.5-4b} --split test --out /tmp/brainloc-eval
```

One H200, about 30 minutes, as root in the public Halo image with the checkout at `/workspace` and no credential. One
run covers the three sampling seeds. `MODEL=Qwen/Qwen3.5-4B@851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a` scores the base
model; `--split nova` scores NOVA from its official repository; `--paired-with <an earlier --out>` adds the
patient-clustered paired bootstrap.

## What it builds on

Qwen/Qwen3.5-4B; Halo; teacher outputs from zai-org/GLM-5.3-Flash and Qwen/Qwen3.8-27B through Nebius Token Factory;
public brain MRI data from MSD Task01, IXI, ISLES 2022, MSLesSeg, ReMIND, SOOP and ARC; NOVA, c-i-ber/Nova, for
evaluation only.

## Limits

2D slices only, trained on axial slices. The larger tool dependence after RL rests on one training run; two repeats of
the stage-1 recipe, on different GPUs, did not show it. The White Circle term's effect on localisation depends on the
training seed: NOVA mAP30 moves +5.67 at seed 3 and -4.92 at seed 4. Its reduction of diagnosis statements replicated
at both seeds, and a one-sentence prompt instruction reduced them further. A supervised detector trained on the same
slices and MedGemma 2 26B-A4B localise better. Small lesions are often missed: test recall at IoU 0.30 is 3.3% for
lesions under 0.5% of the frame. Not a medical device.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @liamchalcroft, 2026-12-01
