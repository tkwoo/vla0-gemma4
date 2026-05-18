# VLA0-Gemma4 Results

This file summarizes the public, reportable LIBERO results for the Gemma-4-E2B
adaptation of the VLA-0 text-action recipe.

## Headline

Best checkpoint:

```text
Run: H25 model_21
Backbone: google/gemma-4-E2B-it
Model size: 2B
Training: full fine-tuning
Evaluation: LIBERO 4-suite, 50 episodes per suite
Eval setting: AH=2, ENS=4, generate_action_steps=8
Total: 188/200 = 94.0%
```

| Suite | H25 m21 | VLA-0 baseline | Gap |
|---|--:|--:|--:|
| libero_spatial | 48/50 = 96.0 | 97.8 | -1.8pp |
| libero_object | 49/50 = 98.0 | 97.0 | +1.0pp |
| libero_goal | 46/50 = 92.0 | 96.2 | -4.2pp |
| libero_10 | 45/50 = 90.0 | 87.6 | +2.4pp |
| Total | 188/200 = 94.0 | 94.7 | -0.7pp |

Interpretation:

- The 2B Gemma-4 model nearly matches the 3B Qwen2.5-VL VLA-0 baseline.
- It exceeds VLA-0 on `libero_object` and `libero_10`.
- `libero_goal` remains the largest gap.

## Published Baseline Comparison

| Model | Params | Spatial | Object | Goal | Long10 | Avg |
|---|--:|--:|--:|--:|--:|--:|
| VLA0-Gemma4 H25 m21 | 2B | 96.0 | 98.0 | 92.0 | 90.0 | 94.0 |
| VLA-0, Qwen2.5-VL full FT | 3B | 97.8 | 97.0 | 96.2 | 87.6 | 94.7 |
| VLA-0-Smol, SmolVLM2 | 0.5B | 92.2 | 97.2 | 95.6 | 91.2 | 94.1 |
| pi0.5-KI | 3.3B | 97.2 | 96.6 | 94.6 | 85.8 | 93.3 |
| OpenVLA-OFT | 7B | 95.2 | 94.3 | 91.7 | 86.5 | 91.9 |
| SmolVLA | 2.25B | 94.0 | 93.0 | 91.0 | 77.0 | 88.8 |
| SmolVLA | 0.25B | 93.0 | 87.0 | 88.0 | 63.0 | 82.8 |
| Diffusion Policy | 0.15B | 92.5 | 78.3 | 68.3 | 50.5 | 72.4 |
| pi0-FAST | 3B | 63.0 | 87.0 | 89.0 | 48.0 | 71.8 |

Notes:

- Baseline numbers are copied from the local research notes used during this
  project. Verify against the original papers before citing externally.
- Evaluation protocols can differ across papers. Treat this table as a working
  comparison, not a canonical leaderboard.

## Production Checkpoint

Expected checkpoint layout:

```text
${VLA0_OUTPUTS_DIR}/vla0_gemma4_h25_resume_m18_wholeaction_libero_.../
  model_21.pth
  model_21/
    config.json
    *.safetensors
    tokenizer / processor files
  dataset_stats.pkl
```

The checkpoint itself is not included in this share.

## Evaluation Reproduction

Use `scripts/run_gemma4_spatial_sharded_eval.sh`. Despite the script name, it
accepts any LIBERO suite via `SUITE_NAME`.

One-suite example:

```bash
MODEL_PATH=/path/to/model_21.pth \
SUITE_NAME=libero_spatial \
TASK_LIMIT=5 TASK_ID_COUNT=50 SHARD_START=4 SHARD_COUNT=10 \
MAX_PARALLEL=6 NUM_GPUS=2 GPU_IDS=0,1 GPU_WORKERS=6 \
ACTION_HORIZON=2 ENSEMBLE_PREDICTION=4 GENERATE_ACTION_STEPS=8 \
NOT_SKIP_EVALUATED=1 SAVE_VIDEO=0 \
bash scripts/run_gemma4_spatial_sharded_eval.sh
```

Repeat for:

```text
libero_spatial
libero_object
libero_goal
libero_10
```

Recommended H25 m21 setting:

| Parameter | Value |
|---|---|
| `ACTION_HORIZON` | `2` |
| `ENSEMBLE_PREDICTION` | `4` |
| `GENERATE_ACTION_STEPS` | `8` |
| `TASK_LIMIT` | `5` |
| `TASK_ID_COUNT` | `50` |
| `SHARD_START` | `4` |
| `SHARD_COUNT` | `10` |
| `SAVE_VIDEO` | `0` for fast scoring, `1` for inspection |

Summarize results:

```bash
python scripts/summarize_libero_eval.py /path/to/eval_root
```

## Training Recipe

Top-run config:

```bash
CONFIG=configs/vla0_gemma4_full_ft_merged_model14_vla0_recipe_libero.yaml
```

The final checkpoint was produced by staged full fine-tuning:

```text
H18  : NE=4, no grad clipping                  -> m1  = 26%
H21  : resume H18 m1, grad_clip=0.3            -> m7  = 60.0% 50ep
H21b : resume H21 m7, continue to NE=16        -> m11 = 72.5% cheap
H21c : resume H21b m11, whole_action masking   -> m15 = 84.0% 50ep
H24  : resume H21c m15, continue to NE=25      -> m18 = 91.0% with ENS
H25  : resume H24 m18, continue to NE=25       -> m21 = 94.0% with ENS
```

H25 command pattern:

```bash
CONFIG=configs/vla0_gemma4_full_ft_merged_model14_vla0_recipe_libero.yaml \
EXP_CFG_OPTS="EXP.EXP_ID vla0_gemma4_h25_resume_m18_wholeaction_libero \
  TRAIN.num_epochs 25 \
  EXP_EXTRA.save_ckp 1 \
  DATALOADER.batch_size 4 \
  TRAIN.grad_accum_steps 2 \
  TRAIN.lr 5e-6 \
  TRAIN.clip_grad_norm 0.3 \
  MODEL.GEMMA.use_flash_attention_2 True \
  MODEL.GEMMA.action_mask_aug_type whole_action" \
bash scripts/train_gemma4_libero.sh \
  --resume --model-only-resume --model-path /path/to/model_18.pth
```

Key recipe choices:

- Full fine-tuning, not LoRA, for the top run.
- Effective batch size 64 in the original run: per-rank batch 4,
  gradient accumulation 2, and 8 data-parallel ranks.
- `whole_action` masking labels an entire 7-bin action step as a unit.
- `clip_grad_norm=0.3` stabilized later full fine-tuning.
- Temporal ensemble at eval time gave a large gain for late-stage checkpoints.

## Checkpoint Trajectory

| Checkpoint | Spatial | Object | Goal | Long10 | Total | Note |
|---|--:|--:|--:|--:|--:|---|
| H14 LoRA baseline | 52 | 40 | 68 | 36 | 49.0 | early LoRA baseline |
| H21 m7 | 56 | 58 | 68 | 58 | 60.0 | grad clipping introduced |
| H21b m8 | 66 | 82 | 62 | 44 | 63.5 | continued full FT |
| H21c m13 | 80 | 94 | 88 | 66 | 82.0 | strong cheap result, weaker 50ep |
| H21c m15 | 80 | 92 | 82 | 82 | 84.0 | best non-ensemble baseline |
| H24 m16 | 70 | 96 | 80 | 88 | 83.5 | first long10 > VLA-0 |
| H24 m18 + ENS=4 | 94 | 92 | 88 | 90 | 91.0 | previous top |
| H25 m20 + ENS=4 | 96 | 96 | 94 | 78 | 91.0 | strong except long10 |
| H25 m21 + ENS=4 | 96 | 98 | 92 | 90 | 94.0 | production top |
| H25 m22 + ENS=4 | 92 | 88 | 90 | 86 | 89.0 | regression after m21 |

The m21 peak is isolated: m20 and m22 are both lower. The 200-episode eval makes
the score meaningful, but exact reproduction still depends on checkpoint,
simulator, and dependency versions.

## Temporal Ensemble

The best evaluation setting was:

```text
ACTION_HORIZON=2
ENSEMBLE_PREDICTION=4
GENERATE_ACTION_STEPS=8
```

Observed pattern:

- AH=2 without ensemble can introduce jitter because the model replans too often.
- ENS=4 smooths recent action chunks and improved late-stage checkpoints.
- ENS=8 did not improve over ENS=4 for H24 m18.
- Weight averaging via SWA was worse than temporal action averaging in these runs.

## Failed Or Abandoned Directions

| Direction | Outcome |
|---|---|
| LoRA continuation | plateaued well below full fine-tuning |
| Very low LR full-FT resume | regressed |
| Anti-neutral auxiliary penalty | too strong in tested setting |
| State token prompt | caused DDP/NCCL instability in the tested implementation |
| Extra resume from H21c m13 | regressed below H21c m15 |
| SWA over nearby checkpoints | profile shifts, no net gain over m18/m21 |

## Practical Caveats

- The top result requires a real checkpoint; this public share does not include
  weights.
- LIBERO evaluation is sensitive to simulator and dependency versions.
- `SAVE_VIDEO=0` is faster and was used for scoring. Use `SAVE_VIDEO=1` when
  inspecting failure cases.
- The included `libs/` tree is a minimal source subset, not a full vendor mirror.
