# VLA0-Gemma4

Gemma-4-E2B adaptation of the VLA-0 text-action recipe for LIBERO training and
evaluation.

This repository is a public share of the files needed to understand the project
and reproduce the reported LIBERO evaluation workflow. It keeps the practical
training/eval code, configs, and result notes, while excluding checkpoints,
datasets, generated videos, logs, and large third-party assets.

Korean README: [`README_ko.md`](README_ko.md)

## Result At A Glance

Best reported checkpoint:

```text
H25 model_21
Backbone: google/gemma-4-E2B-it
Evaluation: LIBERO 4-suite, 50 episodes per suite, 200 total episodes
Setting: action_horizon=2, ensemble_prediction=4, generate_action_steps=8
Score: 188/200 = 94.0%
```

| Model | Params | Spatial | Object | Goal | Long10 | Avg |
|---|--:|--:|--:|--:|--:|--:|
| VLA0-Gemma4 H25 m21 | 2B | 96.0 | 98.0 | 92.0 | 90.0 | 94.0 |
| VLA-0, Qwen2.5-VL full FT | 3B | 97.8 | 97.0 | 96.2 | 87.6 | 94.7 |
| VLA-0-Smol | 0.5B | 92.2 | 97.2 | 95.6 | 91.2 | 94.1 |
| OpenVLA-OFT | 7B | 95.2 | 94.3 | 91.7 | 86.5 | 91.9 |

Highlights:

- Matches VLA-0 within `0.7pp` average while using a smaller 2B backbone.
- Exceeds VLA-0 on `libero_object` by `+1.0pp`.
- Exceeds VLA-0 on `libero_10` by `+2.4pp`.
- Uses text actions, not a custom action head.

Full numbers and reproduction settings are in
[`research/RESULTS.md`](research/RESULTS.md).

## What Changed From VLA-0

VLA-0 represents robot actions directly as text tokens. This project keeps that
basic interface and ports the policy path to Gemma-4-E2B:

- Backbone: `google/gemma-4-E2B-it`
- Action format: tokenized 7-DoF action values, 1000 bins per dimension
- Training: full fine-tuning for the top run
- Evaluation: LIBERO only
- Key training recipe additions:
  - gradient clipping at `0.3`
  - staged checkpoint resume
  - `whole_action` label masking
  - FlashAttention/SDPA hybrid dispatch
  - temporal ensemble at evaluation time

## Repository Layout

```text
configs/                  Gemma4/VLA-0 LIBERO configs
eval/eval_libero.py       LIBERO evaluator entrypoint
rv_train/                 model, config, and training code
scripts/                  train/eval/summarization launchers
research/RESULTS.md       reported scores and exact reproduction settings
PUBLIC_REPRODUCTION.md    environment and reproduction notes
SHARE_MANIFEST.md         what is included and excluded
libs/RoboVerse/           compatibility shim used by the current dataloader/eval path
```

Not included:

- model checkpoints
- datasets
- generated videos
- run logs
- full LIBERO assets
- full third-party vendor repositories

## Setup

Create a Python 3.10 environment, then install the project:

```bash
PIP_REQ_EXTRAS=gemma,libero pip install --no-build-isolation -e ".[gemma,libero]"
```

The benchmark target is LIBERO, but the current VLA-0 code path still uses a
small RoboVerse/LeRobot wrapper for LIBERO dataset loading and evaluation task
discovery. Install the included subset if your environment does not already
provide it:

```bash
cd libs/RoboVerse
PIP_REQ_EXTRAS=lerobot pip install --no-build-isolation -e ".[lerobot]"
cd ../..
```

The scripts source [`scripts/env.sh`](scripts/env.sh). By default, it writes
generated files under `./.storage`. To use a separate storage location:

```bash
export VLA0_STORAGE_ROOT=/path/to/storage
```

or provide an env file:

```bash
export VLA0_ENV_FILE=/path/to/vla0-storage.env
```

See [`PUBLIC_REPRODUCTION.md`](PUBLIC_REPRODUCTION.md) for the full storage
variable list.

## Reproduce H25 m21 Evaluation

Place the checkpoint under `${VLA0_OUTPUTS_DIR}`. The checkpoint directory should
include:

```text
model_21.pth
model_21/              HF-format model folder with processor files
dataset_stats.pkl
```

Run one suite:

```bash
MODEL_PATH=/path/to/model_21.pth \
SUITE_NAME=libero_spatial \
TASK_LIMIT=5 TASK_ID_COUNT=50 SHARD_START=4 SHARD_COUNT=10 \
MAX_PARALLEL=6 NUM_GPUS=2 GPU_IDS=0,1 GPU_WORKERS=6 \
ACTION_HORIZON=2 ENSEMBLE_PREDICTION=4 GENERATE_ACTION_STEPS=8 \
NOT_SKIP_EVALUATED=1 SAVE_VIDEO=0 \
bash scripts/run_gemma4_spatial_sharded_eval.sh
```

Repeat with:

```text
libero_spatial
libero_object
libero_goal
libero_10
```

Summarize an eval output directory:

```bash
python scripts/summarize_libero_eval.py /path/to/eval_root
```

## Train

Top-run config:

```bash
CONFIG=configs/vla0_gemma4_full_ft_merged_model14_vla0_recipe_libero.yaml \
bash scripts/train_gemma4_libero.sh
```

The production result was obtained through staged resume. See the "Training
Recipe" section in [`research/RESULTS.md`](research/RESULTS.md) for the exact
sequence and config overrides.

## License And Attribution

This share preserves the upstream VLA-0 license file. VLA-0 code and the VLA-0
LIBERO model are released under CC BY-NC 4.0, so this package should be treated
as non-commercial unless you obtain separate permission.

This repository also contains a small LeRobot source subset under Apache-2.0.
See [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) and the LeRobot license
file at [`libs/RoboVerse/libs/lerobot/LICENSE`](libs/RoboVerse/libs/lerobot/LICENSE).
Gemma weights, LIBERO assets, and checkpoints are not included; check their
licenses before redistribution, checkpoint release, hosted inference, or
commercial use.

If you use the VLA-0 recipe, cite the original VLA-0 work:

```bibtex
@article{goyal2025vla0,
  title={VLA-0: Building State-of-the-Art VLAs with Zero Modification},
  author={Goyal, Ankit and Hadfield, Hugo and Yang, Xuning and Blukis, Valts and Ramos, Fabio},
  journal={arXiv preprint arXiv:2510.13054},
  year={2025}
}
```
