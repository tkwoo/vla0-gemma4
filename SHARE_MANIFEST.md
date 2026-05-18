# Share Manifest

Included:

- `README.md`, `README_ko.md`, `PUBLIC_REPRODUCTION.md`, `LICENSE`, `THIRD_PARTY_NOTICES.md`: project description, use notes, and license notices.
- `research/RESULTS.md`: headline performance, checkpoint recipe, and eval commands.
- `configs/`: Gemma4/VLA-0 LIBERO configs used by training and evaluation.
- `rv_train/`: model, config, and training code.
- `eval/eval_libero.py`: LIBERO evaluator entrypoint.
- `scripts/`: training, sharded evaluation, smoke evaluation, and result summarization scripts.
- `libs/RoboVerse/roboverse`: minimal compatibility package used by the current VLA-0 LIBERO dataloader/eval path.
- `libs/RoboVerse/libs/lerobot/lerobot`: minimal LeRobot source package needed by that compatibility path.
- `libs/RoboVerse/libs/lerobot/LICENSE`: Apache-2.0 license for the included LeRobot subset.
- `setup.py`, `Makefile`: setup helpers copied from the working project.

Excluded:

- `.git/`, caches, `*.egg-info`, `__pycache__`.
- Generated checkpoints, datasets, logs, videos, and model weights.
- Full `libs/LIBERO` assets and full third-party vendor trees.
- `docker/`: removed because the copied Dockerfile did not match the verified Gemma4/LIBERO environment.
- Internal runbooks, infrastructure notes, long autoresearch state logs, and handoff files.
