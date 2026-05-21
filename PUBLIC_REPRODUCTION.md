# vla0-gemma4 Public Reproduction Notes

This share contains the minimal files needed to understand the project and
reproduce the reported LIBERO evaluation workflow.

## Project

`vla0-gemma4` adapts the VLA-0 text-action recipe from a Qwen2.5-VL backbone to
`google/gemma-4-E2B-it` for LIBERO-only training and evaluation.

Key result summary:

- See `research/RESULTS.md`.
- Current headline in that file: H29 `model_26.pth`, AH=2, ENS=4, V=1,
  `190/200 = 95.0%` across the LIBERO 4-suite evaluation (50ep, shards 4-13).
  Cross-validation on shards 0-3 (80ep): `74/80 = 92.5%`.
- H29 m26 was produced by resuming the previous production top (H25 m21, `94.0%`)
  with `TRAIN.lr=2e-6` (0.4× of m21's lr) for 5 additional epochs.

## Storage

The scripts source `scripts/env.sh`.

By default, generated files go under:

```bash
./.storage
```

To use your own storage locations, either export variables directly or provide
an env file:

```bash
export VLA0_ENV_FILE=/path/to/vla0-storage.env
```

The useful variables are:

```bash
VLA0_STORAGE_ROOT=/path/to/storage
HF_HOME=${VLA0_STORAGE_ROOT}/huggingface
VLA0_DATASETS_DIR=${VLA0_STORAGE_ROOT}/datasets
VLA0_MODELS_DIR=${VLA0_STORAGE_ROOT}/models
VLA0_OUTPUTS_DIR=${VLA0_STORAGE_ROOT}/outputs
VLA0_LOGS_DIR=${VLA0_STORAGE_ROOT}/logs
LIBERO_DATASET_DIR=${VLA0_DATASETS_DIR}/HuggingFaceVLA/libero
LIBERO_CONFIG_PATH=${VLA0_STORAGE_ROOT}/libero-config
```

## Environment

Install the package with Gemma and LIBERO extras:

```bash
PIP_REQ_EXTRAS=gemma,libero pip install --no-build-isolation -e ".[gemma,libero]"
```

The included evaluation/training launchers also add these source trees to
`PYTHONPATH`. The benchmark target is LIBERO; RoboVerse/LeRobot is kept only
because the current VLA-0 dataloader and eval wrapper import it.

```bash
libs/RoboVerse
libs/RoboVerse/libs/lerobot
libs/LIBERO
```

`libs/LIBERO` is intentionally not vendored in this share because it is large;
the top-level `setup.py` can clone/install it when the `libero` extra is used.

## Reproduce Evaluation

Place the checkpoint and its sibling files under `${VLA0_OUTPUTS_DIR}`. A
checkpoint directory should include the `.pth`, the matching HF-format model
folder, and `dataset_stats.pkl`, as described in `research/RESULTS.md`.

Example for one suite:

```bash
MODEL_PATH=/path/to/model_26.pth \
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

Then summarize the generated eval output:

```bash
python scripts/summarize_libero_eval.py /path/to/eval_root
```

## Train

The production recipe is documented in `research/RESULTS.md`. The main training
launcher is:

```bash
CONFIG=configs/vla0_gemma4_full_ft_merged_model14_vla0_recipe_libero.yaml \
bash scripts/train_gemma4_libero.sh
```

Use `EXP_CFG_OPTS` to reproduce the staged resume settings from the results
file.
