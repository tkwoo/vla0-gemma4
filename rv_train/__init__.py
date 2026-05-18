# Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# Licensed under the CC BY-NC 4.0 license [see LICENSE for details].


def _install_datasets_list_compat():
    """Compat shim: map the datasets>=4.0 'List' feature to 'Sequence'.

    The HuggingFaceVLA/libero parquet shards (and their cached dataset_info.json)
    encode `state`/`actions` with `_type: List`, which only exists in datasets>=4.
    The shared uv env pins datasets 3.5.0 (PROGRAM.md hard rule forbids touching
    it from a sub-agent), so train-time `load_dataset("parquet", ...)` raises:
      ValueError: Feature type 'List' not found.
    Aliasing 'List' to `datasets.Sequence` is safe here because the dataset only
    uses fixed-length 1-D lists (state length=8, actions length=7), which is
    exactly what `Sequence(feature=..., length=N)` represents.
    """
    try:
        from datasets.features import features as _features_mod

        if "List" not in _features_mod._FEATURE_TYPES:
            _features_mod._FEATURE_TYPES["List"] = _features_mod.Sequence
    except Exception:
        # If datasets is missing or its internal layout changed, surface the
        # error at first real use rather than at import time.
        pass


_install_datasets_list_compat()
