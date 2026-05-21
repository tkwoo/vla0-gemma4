# VLA0-Gemma4 Results

This file summarizes the public, reportable LIBERO results for the Gemma-4-E2B
adaptation of the VLA-0 text-action recipe.

## Headline

Best checkpoint (production winner):

```text
Run: H29 model_26
Backbone: google/gemma-4-E2B-it
Model size: 2B
Training: full fine-tuning, resumed from H25 m21 with lr 2e-6 (0.4x)
Evaluation: LIBERO 4-suite, 50 episodes per suite
Eval setting: AH=2, ENS=4, generate_action_steps=8
Total (shards 4-13): 190/200 = 95.0%
Cross-validation (shards 0-3, 80 ep): 74/80 = 92.5%
```

50-episode breakdown:

| Suite | H29 m26 | H25 m21 (prev) | VLA-0 baseline | Gap vs VLA-0 |
|---|--:|--:|--:|--:|
| libero_spatial | 49/50 = 98.0 | 96.0 | 97.8 | +0.2pp |
| libero_object | 50/50 = 100.0 | 98.0 | 97.0 | +3.0pp |
| libero_goal | 45/50 = 90.0 | 92.0 | 96.2 | -6.2pp |
| libero_10 | 46/50 = 92.0 | 90.0 | 87.6 | +4.4pp |
| Total | 190/200 = 95.0 | 94.0 | 94.7 | +0.3pp |

Cross-validation on a different episode pool (`shards 0-3`, 80 episodes):

| Suite | H29 m26 | H29 m25 (alt) |
|---|--:|--:|
| libero_spatial | 20/20 = 100.0 | 19/20 = 95.0 |
| libero_object | 17/20 = 85.0 | 18/20 = 90.0 |
| libero_goal | 18/20 = 90.0 | 18/20 = 90.0 |
| libero_10 | 19/20 = 95.0 | 18/20 = 90.0 |
| Total | 74/80 = 92.5 | 73/80 = 91.25 |

Interpretation:

- The 2B Gemma-4 model exceeds the 3B Qwen2.5-VL VLA-0 baseline by `+0.3pp` average.
- `libero_object` is perfect (`50/50`) on the primary 50-episode pool.
- `libero_10` exceeds VLA-0 by `+4.4pp`, the largest positive gap.
- `libero_goal` remains the only suite below VLA-0.
- Cross-validation on `shards 0-3` (80 ep) confirms generalization: 92.5% total, `spatial`
  reaches a perfect 20/20 on this different pool. m26 was preferred over the alternative
  m25 (`91.25%` cross-val) for production.

## Published Baseline Comparison

| Model | Params | Spatial | Object | Goal | Long10 | Avg |
|---|--:|--:|--:|--:|--:|--:|
| **VLA0-Gemma4 H29 m26** | **2B** | **98.0** | **100.0** | **90.0** | **92.0** | **95.0** |
| VLA0-Gemma4 H25 m21 (predecessor) | 2B | 96.0 | 98.0 | 92.0 | 90.0 | 94.0 |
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
${VLA0_OUTPUTS_DIR}/vla0_gemma4_h29_resume_m21_lowLR2e6_libero_.../
  model_26.pth
  model_26/
    config.json
    *.safetensors
    tokenizer / processor files
  dataset_stats.pkl
```

The H25 m21 predecessor lives in a sibling directory:

```text
${VLA0_OUTPUTS_DIR}/vla0_gemma4_h25_resume_m18_wholeaction_libero_.../
  model_21.pth
  ...
```

The checkpoints themselves are not included in this share.

## Evaluation Reproduction

Use `scripts/run_gemma4_spatial_sharded_eval.sh`. Despite the script name, it
accepts any LIBERO suite via `SUITE_NAME`.

One-suite example (production winner: H29 m26):

```bash
MODEL_PATH=/path/to/model_26.pth \
SUITE_NAME=libero_spatial \
TASK_LIMIT=5 TASK_ID_COUNT=50 SHARD_START=4 SHARD_COUNT=10 \
MAX_PARALLEL=6 NUM_GPUS=2 GPU_IDS=0,1 GPU_WORKERS=6 \
ACTION_HORIZON=2 ENSEMBLE_PREDICTION=4 GENERATE_ACTION_STEPS=8 \
NOT_SKIP_EVALUATED=1 SAVE_VIDEO=0 \
bash scripts/run_gemma4_spatial_sharded_eval.sh
```

For cross-validation on a different episode pool, change `SHARD_START=0 SHARD_COUNT=4`
(keep `TASK_ID_COUNT=50`).

Repeat for:

```text
libero_spatial
libero_object
libero_goal
libero_10
```

Recommended H29 m26 setting (identical to H25 m21):

| Parameter | Value |
|---|---|
| `ACTION_HORIZON` | `2` |
| `ENSEMBLE_PREDICTION` | `4` |
| `GENERATE_ACTION_STEPS` | `8` |
| `TASK_LIMIT` | `5` |
| `TASK_ID_COUNT` | `50` |
| `SHARD_START` | `4` (primary), `0` (cross-val) |
| `SHARD_COUNT` | `10` (primary), `4` (cross-val) |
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
H18  : NE=4,  no grad clipping                 -> m1  = 26%
H21  : resume H18 m1,  grad_clip=0.3           -> m7  = 60.0% 50ep
H21b : resume H21 m7,  continue to NE=16       -> m11 = 72.5% cheap
H21c : resume H21b m11, whole_action masking   -> m15 = 84.0% 50ep
H24  : resume H21c m15, continue to NE=25      -> m18 = 91.0% with ENS
H25  : resume H24 m18, continue to NE=25       -> m21 = 94.0% with ENS
H29  : resume H25 m21, lr 2e-6 (0.4x), NE=27   -> m26 = 95.0% with ENS
```

H25 command pattern (predecessor):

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

H29 command pattern (production winner — soft-lr polish on top of m21):

```bash
CONFIG=configs/vla0_gemma4_full_ft_merged_model14_vla0_recipe_libero.yaml \
EXP_CFG_OPTS="EXP.EXP_ID vla0_gemma4_h29_resume_m21_lowLR2e6_libero \
  TRAIN.num_epochs 27 \
  EXP_EXTRA.save_ckp 1 \
  DATALOADER.batch_size 4 \
  TRAIN.grad_accum_steps 2 \
  TRAIN.lr 2e-6 \
  TRAIN.clip_grad_norm 0.3 \
  MODEL.GEMMA.use_flash_attention_2 True \
  MODEL.GEMMA.action_mask_aug_type whole_action" \
bash scripts/train_gemma4_libero.sh \
  --resume --model-only-resume --model-path /path/to/model_21.pth
```

Key insight for the H29 step: an earlier attempt at the same `lr 5e-6` used for m21
(internal name H26) plateaued at ~91% across multiple additional epochs — the
learning rate destabilized m21's strong features. Dropping to `lr 2e-6` (0.4×)
preserved those features while still polishing boundary behavior. The `+1pp` gain
came mostly from `libero_object` and `libero_10`.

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
| H24 m18 + ENS=4 | 94 | 92 | 88 | 90 | 91.0 | intermediate top |
| H25 m20 + ENS=4 | 96 | 96 | 94 | 78 | 91.0 | strong except long10 |
| H25 m21 + ENS=4 | 96 | 98 | 92 | 90 | 94.0 | predecessor production top |
| H25 m22 + ENS=4 | 92 | 88 | 90 | 86 | 89.0 | regression after m21 (motivated lower-LR retry) |
| H29 m22 + ENS=4 | 96 | 100 | 90 | 82 | 92.0 | H29 resume from m21, lr 2e-6, +1 epoch |
| H29 m23 + ENS=4 | 96 | 98 | 90 | 90 | 93.5 | within 0.5pp of m21 |
| H29 m24 + ENS=4 | 96 | 98 | 88 | 88 | 92.5 | small dip mid-trajectory |
| **H29 m25 + ENS=4** | 98 | 96 | 94 | 92 | 95.0 | first checkpoint over m21 |
| **H29 m26 + ENS=4** | 98 | 100 | 90 | 92 | 95.0 | production winner (preferred over m25 via xvalid) |

H29 m25 and m26 are tied on the 50-episode pool but diverge per-suite. Cross-validation
on `shards 0-3` (80 ep) breaks the tie in favor of m26 (`92.5%` vs `91.25%`), with m26
reaching a perfect `20/20` on `libero_spatial`.

The 200-episode eval makes a single ckpt's score meaningful, but exact reproduction
still depends on checkpoint, simulator, and dependency versions.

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
| Same-LR resume from m21 (`lr 5e-6`, internal H26) | plateaued at ~91% across m22-m27 — destabilizes m21 features |
| Cosine LR decay resume from m21 | `range(old_epoch+1, NE)` empty when NE<old_epoch; aborted before any training |
| Anti-neutral auxiliary penalty | too strong in tested setting |
| State token prompt (VLA-0-Smol style) | caused DDP/NCCL BROADCAST timeout, including with fixed-width encoding |
| Extra resume from H21c m13 | regressed below H21c m15 |
| SWA over nearby checkpoints | profile shifts, no net gain over m18/m21 |

The `lr 5e-6` resume failure (H26) was the direct motivation for the H29 lower-LR retry
that produced m26. Same code, same data, same checkpoint — only the learning rate
changed (`5e-6 -> 2e-6`).

## Practical Caveats

- The top result requires a real checkpoint; this public share does not include
  weights.
- LIBERO evaluation is sensitive to simulator and dependency versions.
- `SAVE_VIDEO=0` is faster and was used for scoring. Use `SAVE_VIDEO=1` when
  inspecting failure cases.
- The included `libs/` tree is a minimal source subset, not a full vendor mirror.
