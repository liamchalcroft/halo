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

mAP30 on the brain_v3b test split, 1063 slices from 285 patients, in tools mode: 0.20 for the base model and
30.90 for ours. Each is the mean of 3 sampling seeds at temperature 0.6, top-p 0.95 and top-k 20 on one H200; training
seed 3. MSD Task01 lists some patients under two case ids, and our contamination check found 27 test patients that
also appear in training; the published test set leaves them out. The sealed runs scored the earlier set with them
(1171 slices, 312 patients), and their predictions on the 1063 remaining slices give the test numbers here.

- brain_v3b test, mAP50: 0.11 to 16.79
- brain_v3b test before removing the 27 patients (1171 slices, 312 patients), mAP30: 0.21 to 32.07
- brain_v3b test, lesion-free IXI slices with any box: 4.8% to 8.7%; the base model answers on 3% of slices
- NOVA, external, 906 slices, tools, mAP30: 0.02 to 26.24; mAP50: 0.0 to 11.46
- NOVA, no tools, mAP30: 1.52 to 16.75
- General-capability screen, percent: IFEval strict 75.0 to 71.0, IFEval loose 76.0 to 73.0, MMLU 82.0 to 80.0,
  GSM8K 92.0 to 90.0, AI2D 82.0 to 90.0, BFCL simple 92.0 to 90.0; no difference's interval excludes zero, but
  this 400-item screen can rule out only drops of about 8 to 12 points

## How to reproduce

Evaluation (`finetune.eval_command`):

```bash
python3 -m medimg.eval.reproduce --model ${MODEL:-liamchalcroft/brainloc-qwen3.5-4b} --split test --out /tmp/brainloc-eval
```

One H200, about 30 minutes for all three sampling seeds, as root in the public Halo image with the checkout at
`/workspace` and no credential; `--seeds 0` runs one seed. `MODEL=Qwen/Qwen3.5-4B@851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a`
scores the base model, and `--split nova` scores NOVA. With `VLLM_SERVER_URL` set, the eval uses a server started
beforehand from the checkout's root with the line `python3 -m medimg.eval.reproduce --print-server-command --model
"$MODEL"` prints (the public `halo:vllm-0.32.0` image under the contract's serving flags). That line publishes the
server on the host's loopback port 8000 only. With `VLLM_API_KEY` set when printing and when scoring, the line hands
the key to the server by name (never by value) and the eval sends it as `Authorization: Bearer`.

Fresh items: `medimg.data.fresh_items` cuts a new external set from SOOP and IXI patients brain_v3b never used (CPU,
about 140 s for 200 slices, needs `nibabel` and `scipy`), and `--split fresh` scores it as NOVA is scored:

```bash
python3 -m medimg.data.fresh_items --out /tmp/fresh --n 200 --seed 1
python3 -m medimg.eval.reproduce --model ${MODEL:-liamchalcroft/brainloc-qwen3.5-4b} --split fresh --eval-set /tmp/fresh --out /tmp/brainloc-fresh
```

Training (`run.command`): `python3 -m medimg.rl.retrain`, as root in the Hopper image from `/workspace` on two GPUs,
with `WHITECIRCLE_API_KEY` set for the last stage. It replays the four recorded stages from Qwen/Qwen3.5-4B with every
input from the training set on the Hub. Each stage starts from the previous one's merged weights:

| Stage | Recipe | Steps | Seed | Recorded on |
|---|---|---|---|---|
| SFT warm start | `medimg/warmstart/sft_qwen3.5-4b-lora.yaml` | 2 epochs | 42 | 1x H200, 20 min |
| Stage 1, phase 1 | `qwen3.5-4b-brain-localiser-egsdpg-lora.yaml`, gate off | 40 | 1 | 2x RTX Pro 6000, 105 min |
| Stage 1, phase 2 | `qwen3.5-4b-brain-localiser-off40-lora.yaml` | 25 | 2 | 2x RTX Pro 6000, 62 min |
| Stage 2, forged + White Circle | `qwen3.5-4b-brain-localiser-stage2-forged-wc-lora.yaml` | 25 | 3 | Modal H100:2, 40 min |

RL recipes are under `examples/grpo/environmental/medimg/`. The full chain is the default. `--stages s2-forged-wc`
retrains the final stage alone, about 40 minutes, from the published stage-1 checkpoint
[liamchalcroft/brainloc-qwen3.5-4b-stage1](https://huggingface.co/liamchalcroft/brainloc-qwen3.5-4b-stage1).
`--stages` runs any later part of the chain, and
`--whitecircle-environment-id` points the White Circle term at an environment holding
`whitecircle-policies-stage2-trained.json`. The recorded runs used three hardware types, and the one-node chain has not
been run end to end. `--stages s2-forged-wc` has: on 2x H100 in the Halo Hopper image it trained and merged in 43
minutes, and the result scored NOVA mAP30 25.48 [20.6, 29.3] at seed 0 (the released model: 27.42 at seed 0, 24.77
to 27.42 over its three seeds).

## What it builds on

Qwen/Qwen3.5-4B; Halo; teacher outputs from zai-org/GLM-5.3-Flash and Qwen/Qwen3.8-27B through Nebius Token Factory;
public brain MRI data from MSD Task01, IXI, ISLES 2022, MSLesSeg, ReMIND, SOOP and ARC; NOVA, c-i-ber/Nova, for
evaluation only.

## Limits

2D slices only, trained on axial slices. The test split was first made by MSD case id, and MSD lists some patients
under two ids: 27 of the original 312 test patients (108 slices, all MSD tumours) also appear in training, found by our
own contamination check after the sealed runs. The published test set removes them; with them the test mAP30 was 32.07,
and every comparison keeps its sign either way. The test set, NOVA and fresh items share no exact or near-duplicate
image with training apart from three test patients the review could not decide (MSD 265 and 450, MSLesSeg P4) and two
IXI pairs it judged to be different subjects. The larger tool dependence after RL rests on one training run; two repeats of
the stage-1 recipe, on different GPUs, did not show it. The White Circle term's effect on localisation depends on the
training seed: NOVA mAP30 moves +5.67 at seed 3 and -4.92 at seed 4. Its reduction of diagnosis statements replicated
at both seeds, and a one-sentence prompt instruction reduced them further. A supervised detector trained on the same
slices and MedGemma 2 26B-A4B localise better. Small lesions are often missed: test recall at IoU 0.30 is 3.4% for
lesions under 0.5% of the frame. Against an external vLLM server the eval checks the served model and context length
but cannot read back the chat template or parsers. Not a medical device.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @liamchalcroft, 2026-12-01
