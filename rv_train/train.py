# Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# Licensed under the CC BY-NC 4.0 license [see LICENSE for details].

import argparse
import gc
import os
import pickle as pkl
import pprint
import random
import shutil
from contextlib import nullcontext, redirect_stdout
from datetime import datetime
from time import time

import numpy as np
import roboverse
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import tqdm
from PIL import Image
from torch import autocast
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.optim import lr_scheduler
from torch.utils.data import DataLoader, Dataset
from torch.utils.data._utils.collate import default_collate
from torch.utils.data.distributed import DistributedSampler
from transformers import AutoProcessor

from rv_train import models
from rv_train.configs import get_cfg_defaults
from rv_train.models.gemma.model import format_data as format_gemma_data
from rv_train.utils import train_utils as utils

DEVICE = ""

START_TIME = time()


def save_checkpoint(name, epoch, model, optimizer, lr_sched, cfg, log_dir):
    """
    Saves all information required for resuming training in the experiment
    folder.
    """
    # take care of DDP
    if isinstance(model, DDP):
        model_module = model.module
    else:
        model_module = model

    # take care of model saving for models that have save_pretrained method
    if hasattr(model_module, "save_pretrained"):
        model_state = None
        print("WARNING: model has save_pretrained method, not saving model state")
        model_module.save_pretrained(f"{log_dir}/model_{name}")
    else:
        model_state = model_module.state_dict()

    # Prepare checkpoint data
    checkpoint_data = {
        "cfg": vars(cfg),
        "epoch": epoch,
        "model_state": model_state,
        "optimizer_state": optimizer.state_dict(),
        "lr_sched_state": lr_sched.state_dict() if lr_sched is not None else None,
    }

    pth_path = f"{log_dir}/model_{name}.pth"
    torch.save(checkpoint_data, pth_path)

    # save the dataset stats
    if cfg.EXP.MODEL in ["qwen", "gemma", "dp", "qwen_dp"]:
        with open(f"{log_dir}/dataset_stats.pkl", "wb") as f:
            pkl.dump(model_module.original_dataset_stats, f)

    print(f"Checkpoint saved to {pth_path}.")


def load_model(model, model_path, cfg):
    """
    Loads a pretrained model from a given path.
    :param model: model to load
    :param model_path: path to the pretrained model
    :param cfg: config object
    """
    print(f"Recovering model and checkpoint from {model_path}")
    checkpoint = torch.load(model_path, map_location="cpu", weights_only=False)

    # take care of DDP
    if isinstance(model, DDP):
        model_module = model.module
    else:
        model_module = model

    # take care of model loading for models that have load_pretrained method
    if hasattr(model_module, "from_pretrained"):
        print("WARNING: model has from_pretrained method")
        assert model_path[-4:] == ".pth"
        print(f"Loading from {model_path[:-4]}")
        model_module.from_pretrained(model_path[:-4])
    else:
        model_module.load_state_dict(checkpoint["model_state"])

    # load the dataset stats
    if cfg.EXP.MODEL in ["qwen", "gemma", "dp", "qwen_dp"]:
        log_dir = "/".join(model_path.split("/")[:-1])
        with open(f"{log_dir}/dataset_stats.pkl", "rb") as f:
            original_dataset_stats = pkl.load(f)
            model_module.set_dataset_stats(original_dataset_stats)

    return model, checkpoint


def load_model_opt_sched(
    model,
    optimizer,
    lr_sched,
    model_path,
    cfg,
    to_load_model=True,
    only_load_model=False,
):
    """
    Loads a pretrained model from a given path.
    :param model: model to load
    :param optimizer: optimizer to load
    :param lr_sched: learning rate scheduler to load
    :param model_path: path to the pretrained model
    :param cfg: config object
    :param to_load_model: whether to load the model from the checkpoint or not
    """
    if to_load_model:
        model, checkpoint = load_model(model, model_path, cfg)
    else:
        checkpoint = torch.load(model_path, map_location="cpu", weights_only=False)

    if not only_load_model:
        optimizer.load_state_dict(checkpoint["optimizer_state"])
        if lr_sched is not None:
            lr_sched.load_state_dict(checkpoint["lr_sched_state"])

    epoch = checkpoint["epoch"]

    # clean GPU memory
    torch.cuda.empty_cache()
    gc.collect()
    return model, epoch, optimizer, lr_sched


def get_pretrained_model(model_path, device, torch_compile=False):
    """
    Loads a pretrained model from a given path.
    :param model_path: path to the pretrained model
    :param device: device to load the model on, supports only single GPU for now
    :return: model, cfg
    """
    model_folder = "/".join(model_path.split("/")[:-1])
    cfg_path = model_folder + "/config.yaml"
    cfg = get_cfg(cfg_path, cfg_opts="")
    model_cfg = cfg
    if cfg.EXP.MODEL == "gemma" and cfg.MODEL.GEMMA.use_lora:
        # Eval immediately calls GemmaActor.from_pretrained(), which reloads the
        # base model and attaches the saved adapter. Avoid attaching a fresh
        # LoRA adapter during this throwaway construction path.
        model_cfg = cfg.clone()
        model_cfg.defrost()
        model_cfg.MODEL.GEMMA.lora_config = ""
        model_cfg.freeze()

    print(f"[eval-load] build model from cfg={cfg_path}", flush=True)
    model = get_model(
        model_cfg, calculate_dataset_stats=False
    )  # don't calculate dataset stats for pretrained model, its loaded from a checkpoint
    print(f"[eval-load] move model to device={device}", flush=True)
    model.to(device)
    print("[eval-load] build optimizer placeholder", flush=True)
    optimizer, lr_sched = get_optimizer(cfg, model, num_gpus=1)

    print(f"[eval-load] load checkpoint {model_path}", flush=True)
    model, _, _, _ = load_model_opt_sched(
        model=model,
        optimizer=optimizer,
        lr_sched=lr_sched,
        model_path=model_path,
        cfg=cfg,
        only_load_model=True,
    )
    print("[eval-load] checkpoint loaded", flush=True)

    if torch_compile:
        print(
            "Compiling model with torch.compile, this will put the model in eval mode and may take a while..."
        )
        model.eval()
        model = torch.compile(model)
        if hasattr(model, "model"):
            if hasattr(model.model, "generate"):
                print("Compiling model.model.generate with torch.compile")
                model.model.generate = torch.compile(model.model.generate)

    return model, cfg


def get_cfg(cfg_path, cfg_opts):
    cfg = get_cfg_defaults()
    if cfg_path != "":
        cfg.merge_from_file(cfg_path)

    if cfg_opts != "":
        cfg.merge_from_list(cfg_opts.split(" "))
        cfg.EXP.EXP_ID += f"_{utils.short_name(cfg_opts)}"
    cfg.freeze()

    print(cfg)
    return cfg


def register_legacy_dataset_features():
    # Older cached LeRobot parquet metadata stores fixed-length arrays as
    # {"_type": "List"}. datasets 3.5+ uses Sequence for the same schema.
    try:
        from datasets.features import features as hf_features

        hf_features._FEATURE_TYPES.setdefault("List", hf_features.Sequence)
    except Exception as exc:
        print(f"WARNING: failed to register legacy dataset features: {exc}")


def get_inp(cfg, data_batch):
    """
    Constructs the input for the model using the batched data.
    :param cfg: config object
    :param data_batch: contains the batched data provided by the dataloader
    """

    inp = data_batch
    return inp


def get_model(cfg, calculate_dataset_stats=True):
    """
    Returns model based on the config
    """
    if cfg.EXP.MODEL == "qwen":
        model = models.QwenActor(**cfg.MODEL.QWEN)
    elif cfg.EXP.MODEL == "gemma":
        model = models.GemmaActor(**cfg.MODEL.GEMMA)
    else:
        assert False, f"Invalid model: {cfg.EXP.MODEL}"

    if calculate_dataset_stats and cfg.EXP.MODEL in ["qwen", "gemma"]:
        temp_dataset = get_dataloader(split="train", cfg=cfg, get_dataset=True)
        model.set_dataset_stats(temp_dataset.stats)
        del temp_dataset

    return model


def default_batch_proc(data_batch, device):
    for x in data_batch:
        if isinstance(data_batch[x], dict):
            for y in data_batch[x]:
                data_batch[x][y] = data_batch[x][y].to(device).float()
        else:
            if isinstance(data_batch[x], torch.Tensor):
                data_batch[x] = data_batch[x].to(device).float()
            else:
                data_batch[x] = data_batch[x]
    return data_batch


def vlm_batch_proc(data_batch, device):
    # Qwen/Gemma processors consume CPU-side images/text and move processed
    # model inputs to the target device inside the model forward.
    return data_batch


_GEMMA_COLLATE_PROCESSORS = {}


def _get_gemma_collate_processor(model_id, padding_side):
    key = (model_id, padding_side)
    if key not in _GEMMA_COLLATE_PROCESSORS:
        processor = AutoProcessor.from_pretrained(model_id)
        processor.tokenizer.padding_side = padding_side
        _GEMMA_COLLATE_PROCESSORS[key] = processor
    return _GEMMA_COLLATE_PROCESSORS[key]


def _gemma_action_text(actions, dataset_stats, num_bins_actions):
    min_act = torch.as_tensor(dataset_stats["out_ori_act"]["min"], dtype=actions.dtype)
    max_act = torch.as_tensor(dataset_stats["out_ori_act"]["max"], dtype=actions.dtype)
    actions = (actions - min_act) / (max_act - min_act)
    actions *= num_bins_actions
    actions = torch.round(actions).long().reshape(actions.shape[0], -1)
    return [" ".join(map(str, row.tolist())) for row in actions]


def _gemma_pil_images(rgb, tiled_rgb_imgs):
    all_imgs = []
    for sample_rgb in rgb:
        imgs = []
        for j in range(sample_rgb.shape[0]):
            for k in range(sample_rgb.shape[1]):
                imgs.append(sample_rgb[j][k])
        if tiled_rgb_imgs:
            imgs = [torch.cat(imgs, dim=1)]
        all_imgs.append(
            [Image.fromarray(img.cpu().numpy().astype(np.uint8)) for img in imgs]
        )
    return all_imgs


class GemmaCollator:
    def __init__(self, cfg, dataset_stats):
        gemma_cfg = cfg.MODEL.GEMMA
        self.model_id = gemma_cfg.gemma_model_id
        self.tiled_rgb_imgs = gemma_cfg.tiled_rgb_imgs
        self.num_bins_actions = gemma_cfg.num_bins_actions
        self.dataset_stats = dataset_stats
        self.system_message = (
            "Analyze the input image and predict robot actions for the next "
            f"{gemma_cfg.horizon} timesteps. Each action has "
            f"{gemma_cfg.original_action_dim} dimensions. Output a single sequence of "
            f"{gemma_cfg.horizon * gemma_cfg.original_action_dim} integers "
            f"(0-{gemma_cfg.num_bins_actions} each), representing the "
            f"{gemma_cfg.horizon} timesteps sequentially. Provide only space separated numbers. "
            "Nothing else."
        )

    def __call__(self, samples):
        batch = default_collate(samples)
        processor = _get_gemma_collate_processor(self.model_id, "right")
        imgs = _gemma_pil_images(batch["rgb"], self.tiled_rgb_imgs)
        action_txt = _gemma_action_text(
            batch["out_ori_act"], self.dataset_stats, self.num_bins_actions
        )
        examples = [
            format_gemma_data(
                system_message=self.system_message,
                image=imgs[i],
                instr=batch["instr"][i],
                action_txt=action_txt[i],
            )
            for i in range(len(imgs))
        ]
        texts = [
            processor.apply_chat_template(
                example, tokenize=False, enable_thinking=False
            )
            for example in examples
        ]
        model_inputs = processor(
            text=texts, images=imgs, return_tensors="pt", padding=True
        )

        sysuser_lens = []
        for i, example in enumerate(examples):
            generation_prompt_text = processor.apply_chat_template(
                example[:-1],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            generation_prompt_inputs = processor(
                text=[generation_prompt_text],
                images=[imgs[i]],
                return_tensors="pt",
                padding=True,
            )
            sysuser_lens.append(generation_prompt_inputs["input_ids"].shape[1])

        return {
            "model_inputs": dict(model_inputs),
            "sysuser_lens": torch.tensor(sysuser_lens, dtype=torch.long),
            "action_txt": action_txt,
            "instr": batch["instr"],
            "out_ori_act": batch["out_ori_act"],
        }


class TaskOversampleDataset(Dataset):
    def __init__(self, dataset, indices, repeat):
        self.dataset = dataset
        self.indices = list(range(len(dataset)))
        extra_repeats = max(0, int(repeat) - 1)
        self.indices.extend(indices * extra_repeats)
        self.stats = dataset.stats
        self.datasets = getattr(dataset, "datasets", None)
        if hasattr(dataset, "batch_proc"):
            self.batch_proc = dataset.batch_proc

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        return self.dataset[self.indices[idx]]


def _int_value(value):
    if hasattr(value, "item"):
        return int(value.item())
    return int(value)


def _task_oversample_names(cfg):
    names = getattr(cfg.DATALOADER, "task_oversample_names", "")
    return [name.strip() for name in names.split(",") if name.strip()]


def _find_lerobot_task_indices(dataset, task_names):
    if not hasattr(dataset, "datasets") or "lerobot" not in dataset.datasets:
        raise ValueError(
            "Task oversampling currently requires a single lerobot dataset."
        )

    lerobot = dataset.datasets["lerobot"].dataset
    task_to_index = lerobot.meta.task_to_task_index
    task_indices = lerobot.hf_dataset["task_index"]

    selected_task_indices = []
    for task_name in task_names:
        candidates = [task_name, task_name.replace("_", " ")]
        match = next(
            (candidate for candidate in candidates if candidate in task_to_index), None
        )
        if match is None:
            available = ", ".join(sorted(task_to_index)[:20])
            raise ValueError(
                f"Task oversample name not found: {task_name}. "
                f"Available examples: {available}"
            )
        selected_task_indices.append(task_to_index[match])

    selected_task_indices = set(selected_task_indices)
    return [
        idx
        for idx, value in enumerate(task_indices)
        if _int_value(value) in selected_task_indices
    ]


def maybe_apply_task_oversampling(dataset, cfg, split):
    if split != "train":
        return dataset

    task_names = _task_oversample_names(cfg)
    repeat = int(getattr(cfg.DATALOADER, "task_oversample_repeat", 1))
    if not task_names or repeat <= 1:
        return dataset

    indices = _find_lerobot_task_indices(dataset, task_names)
    if not indices:
        raise ValueError(f"No samples matched task_oversample_names={task_names}")

    wrapped = TaskOversampleDataset(dataset, indices, repeat)
    print(
        "Task oversampling enabled: "
        f"tasks={task_names}, matched={len(indices)}, repeat={repeat}, "
        f"dataset_len={len(dataset)} -> {len(wrapped)}"
    )
    return wrapped


def get_dataloader(split, cfg, get_dataset=False, rank=0, world_size=1):
    """
    Returns dataloader based on the config and split
    :param get_dataset: whether to return the dataset or the dataloader
    """
    num_workers = cfg.DATALOADER.num_workers
    batch_size = cfg.DATALOADER.batch_size
    dataset_args = {"split": split}

    if cfg.EXP.DATASET == "roboverse":
        print("WARNING: split is ignored for roboverse dataset.")
        dataset_args = dict(**cfg.DATALOADER.ROBOVERSE)
        dataset = roboverse.get_unified_dataset(**dataset_args)
    else:
        raise NotImplementedError

    if cfg.EXP.MODEL in ["qwen", "gemma"]:
        dataset.batch_proc = vlm_batch_proc
    elif "batch_proc" not in dir(dataset):
        dataset.batch_proc = default_batch_proc

    dataset = maybe_apply_task_oversampling(dataset, cfg, split)

    if get_dataset:
        return dataset
    else:
        sampler = None
        shuffle = split == "train"
        if world_size > 1:
            sampler = DistributedSampler(
                dataset,
                num_replicas=world_size,
                rank=rank,
                shuffle=shuffle,
                drop_last=(split == "train"),
            )
            shuffle = False
        collate_fn = None
        if cfg.EXP.MODEL == "gemma":
            collate_fn = GemmaCollator(cfg, dataset.stats)
        return DataLoader(
            dataset,
            batch_size,
            num_workers=num_workers,
            shuffle=shuffle,
            sampler=sampler,
            drop_last=(split == "train"),
            pin_memory=(torch.cuda.is_available()) and (not num_workers),
            persistent_workers=(num_workers > 0),
            collate_fn=collate_fn,
        )


def check_grad(model, loss):
    bad_grad = False
    if loss.ne(loss).any():
        bad_grad = True
        print("WARNING: nan in the loss")
    else:
        for x in model.parameters():
            if x.grad is not None:
                if x.grad.ne(x.grad).any():
                    print("WARNING: nan in a gradient")
                    bad_grad = True
                    break
                if ((x.grad == float("inf")) | (x.grad == float("-inf"))).any():
                    print("WARNING: inf in a gradient")
                    bad_grad = True
                    break
    return bad_grad


def _is_mm_vision_param(name):
    return any(
        pattern in name
        for pattern in (
            "vision_tower",
            "embed_vision",
            "per_layer_input_gate",
            "per_layer_projection",
            "per_layer_model_projection",
        )
    )


def _get_param_groups(cfg, model, num_gpus):
    base_lr = cfg.TRAIN.lr * num_gpus
    mm_vision_lr = getattr(cfg.TRAIN, "mm_vision_lr", 0.0) * num_gpus
    if not (cfg.EXP.MODEL == "gemma" and mm_vision_lr > 0):
        return model.parameters()

    base_params = []
    mm_vision_params = []
    base_count = 0
    mm_vision_count = 0
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if _is_mm_vision_param(name):
            mm_vision_params.append(param)
            mm_vision_count += param.numel()
        else:
            base_params.append(param)
            base_count += param.numel()

    param_groups = []
    if base_params:
        param_groups.append(
            {
                "params": base_params,
                "lr": base_lr,
                "configured_lr": base_lr,
                "name": "base_lora",
            }
        )
    if mm_vision_params:
        param_groups.append(
            {
                "params": mm_vision_params,
                "lr": mm_vision_lr,
                "configured_lr": mm_vision_lr,
                "name": "mm_vision_lora",
            }
        )

    print(
        "Optimizer parameter groups: "
        f"base_lora={base_count:,} lr={base_lr}, "
        f"mm_vision_lora={mm_vision_count:,} lr={mm_vision_lr}"
    )
    return param_groups


def get_optimizer(cfg, model, num_gpus=1):
    """
    Returns optimizer and learning rate scheduler based on the config
    :param cfg: config object
    :param model: model to optimize
    :param num_gpus: number of GPUs to optimize the model on, required for scaling the learning rate
    """
    param_groups = _get_param_groups(cfg, model, num_gpus)
    if cfg.EXP.OPTIMIZER == "adam":
        optimizer = torch.optim.Adam(
            param_groups, lr=cfg.TRAIN.lr * num_gpus, weight_decay=cfg.TRAIN.l2
        )
    elif cfg.EXP.OPTIMIZER == "adamw":
        optimizer = torch.optim.AdamW(
            param_groups, lr=cfg.TRAIN.lr * num_gpus, weight_decay=cfg.TRAIN.l2
        )
    elif cfg.EXP.OPTIMIZER == "adamw_safe":
        optimizer = torch.optim.AdamW(
            param_groups,
            lr=cfg.TRAIN.lr * num_gpus,
            weight_decay=cfg.TRAIN.l2,
            foreach=False,
            fused=False,
        )
    elif cfg.EXP.OPTIMIZER == "sgd":
        optimizer = torch.optim.SGD(
            param_groups, lr=cfg.TRAIN.lr * num_gpus, weight_decay=cfg.TRAIN.l2
        )
    elif cfg.EXP.OPTIMIZER == "adam_bnb":
        import bitsandbytes as bnb

        optimizer = bnb.optim.Adam(
            param_groups, lr=cfg.TRAIN.lr * num_gpus, weight_decay=cfg.TRAIN.l2
        )
    elif cfg.EXP.OPTIMIZER == "adamw_bnb":
        import bitsandbytes as bnb

        optimizer = bnb.optim.AdamW(
            param_groups, lr=cfg.TRAIN.lr * num_gpus, weight_decay=cfg.TRAIN.l2
        )
    elif cfg.EXP.OPTIMIZER == "adamw_bnb_fp8":
        import bitsandbytes as bnb

        optimizer = bnb.optim.AdamW8bit(
            param_groups, lr=cfg.TRAIN.lr * num_gpus, weight_decay=cfg.TRAIN.l2
        )
    else:
        raise NotImplementedError

    if cfg.EXP.LR_SCHED == "none":
        lr_sched = None
    elif cfg.EXP.LR_SCHED == "cosine_anneal":
        lr_sched = lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=cfg.TRAIN.num_epochs, eta_min=cfg.LR_SCHED.lr_clip
        )
    else:
        raise NotImplementedError

    return optimizer, lr_sched


def reset_optimizer_lr(optimizer, lr):
    """
    Apply the config LR after loading a checkpoint optimizer state.

    PyTorch restores the LR stored in the checkpoint when
    optimizer.load_state_dict is called. For controlled resume experiments we
    want command-line config overrides such as TRAIN.lr to take effect.
    """
    old_lrs = sorted({param_group["lr"] for param_group in optimizer.param_groups})
    for param_group in optimizer.param_groups:
        param_group["lr"] = param_group.get("configured_lr", lr)
    return old_lrs


def train(
    cfg,
    loader,
    model,
    optimizer,
    device=0,
    check_grad_fn=False,  # Rename this parameter
    fn_check_time_limit_and_relaunch=None,
    rank=0,
):
    """
    Training for one epoch
    """

    model.train()
    perf = utils.PerfTrackTrain(cfg)

    time_for = 0
    time_bac = 0
    time_dl = 0
    time4 = time()
    total_batches = len(loader)
    grad_accum_steps = max(1, int(getattr(cfg.TRAIN, "grad_accum_steps", 1)))
    optimizer.zero_grad()
    for i, data_batch in tqdm.tqdm(enumerate(loader), dynamic_ncols=True):
        data_batch = loader.dataset.batch_proc(data_batch, device)
        inp = get_inp(cfg, data_batch)
        is_update_step = ((i + 1) % grad_accum_steps == 0) or ((i + 1) == total_batches)
        sync_context = (
            model.no_sync()
            if isinstance(model, DDP) and not is_update_step
            else nullcontext()
        )

        time1 = time()
        with sync_context:
            with autocast(
                device_type="cuda", dtype=torch.bfloat16, enabled=cfg.EXP.AMP
            ):
                out = model(**inp, get_loss=True)
            raw_loss = out["loss"]
            loss = raw_loss / grad_accum_steps
            loss.backward()
        perf.update_all(data_batch=data_batch, out=out, loss=raw_loss)

        time2 = time()
        if is_update_step:
            if cfg.TRAIN.clip_grad_norm != 0:
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), cfg.TRAIN.clip_grad_norm, foreach=False
                )

            if check_grad_fn and check_grad(model, loss):  # Use the renamed parameter
                print("WARNING: avoiding step as bad gradient")
            else:
                optimizer.step()
            optimizer.zero_grad()

        time3 = time()
        time_dl += time1 - time4
        time_for += time2 - time1
        time_bac += time3 - time2
        time4 = time()

        if fn_check_time_limit_and_relaunch is not None:
            # checking every 300 batches ~ 5 minutes
            if (i + 1) % 300 == 0:
                fn_check_time_limit_and_relaunch(perf.agg_loss())

        # uncomment for intermediate printing
        # if i % 10 == 0:
        #     print(f"Iteration {i} time taken: {time_for:.2f}s, {time_bac:.2f}s, {time_dl:.2f}s")

    print(
        f"Avg_loss: {perf.agg_loss():.4f}, "
        f"Forward: {time_for:.2f}s, Backward: {time_bac:.2f}s, "
        f"Data Load: {time_dl:.2f}s, "
        f"Memory Usage: {utils.get_gpu_memory_map()}"
    )

    return perf.agg(), perf.agg_loss()


def print_model_stats(model):
    """Print model statistics including parameter counts."""
    # Get model module if using DDP
    model_module = model.module if isinstance(model, DDP) else model

    # Count total parameters
    total_params = sum(p.numel() for p in model_module.parameters())

    # Count trainable parameters
    trainable_params = sum(
        p.numel() for p in model_module.parameters() if p.requires_grad
    )

    # Count non-trainable parameters
    non_trainable_params = total_params - trainable_params

    print("=" * 50)
    print("Model Statistics:")
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    print(f"Non-trainable parameters: {non_trainable_params:,}")
    print("=" * 50)


def get_log_dir(cfg, logdir_with_time=False):
    runs_root = os.environ.get("VLA0_RUNS_DIR", "./runs")
    if logdir_with_time:
        log_dir = (
            f"{runs_root}/{cfg.EXP.EXP_ID}/{str(datetime.now())[:-7].replace(' ', '-')}"
        )
    else:
        log_dir = f"{runs_root}/{cfg.EXP.EXP_ID}"
    return log_dir


def entry_train(
    rank,
    cfg,
    logdir_with_time=False,
    resume=False,
    model_only_resume=False,
    model_path="",
    devices=[0],
    port=12345,
):
    """
    Training and evaluating a network based on the specified config.
    """

    device = devices[rank]
    device = f"cuda:{device}"
    ddp = len(devices) > 1
    utils.setup(rank, world_size=len(devices), port=port)
    torch.cuda.set_device(device)
    if ddp:
        print(f"Running on rank {rank}")

    # random.seed(cfg.EXP.SEED + rank)
    # np.random.seed(cfg.EXP.SEED + rank)
    # torch.manual_seed(cfg.EXP.SEED + rank)

    loader_train = get_dataloader(
        split="train",
        cfg=cfg,
        rank=rank,
        world_size=len(devices) if ddp else 1,
    )
    model = get_model(cfg)
    model.to(device)

    to_load_model = True
    if (
        hasattr(model, "load_param_before_ddp")
        and model.load_param_before_ddp
        and resume
    ):
        to_load_model = False
        model, _ = load_model(model, model_path, cfg)
        model.to(device)

    if ddp:
        # Set find_unused_parameters=False when using gradient checkpointing
        # to avoid synchronization issues and deadlocks
        using_grad_checkpoint = False
        if cfg.EXP.MODEL in ["qwen", "gemma", "qwen_dp"]:
            model_config = (
                cfg.MODEL.QWEN
                if cfg.EXP.MODEL == "qwen"
                else cfg.MODEL.GEMMA
                if cfg.EXP.MODEL == "gemma"
                else cfg.MODEL.QWEN_DP
            )
            using_grad_checkpoint = getattr(model_config, "grad_checkpoint", False)

        find_unused_params = not using_grad_checkpoint
        if cfg.EXP.MODEL in ["qwen", "gemma"] and getattr(
            model_config, "use_lora", False
        ):
            find_unused_params = False
        if rank == 0:
            print(
                f"DDP configuration: grad_checkpoint={using_grad_checkpoint}, find_unused_parameters={find_unused_params}"
            )
        model = DDP(
            model, device_ids=[device], find_unused_parameters=find_unused_params
        )
    if rank == 0:
        print(model)

    optimizer, lr_sched = get_optimizer(cfg, model, num_gpus=len(devices))
    if resume:
        if model_only_resume and rank == 0:
            print(
                "Loading model weights from checkpoint only; optimizer and "
                "scheduler are initialized from the current config."
            )
        model, old_epoch, optimizer, lr_sched = load_model_opt_sched(
            model=model,
            optimizer=optimizer,
            lr_sched=lr_sched,
            model_path=model_path,
            cfg=cfg,
            to_load_model=to_load_model,
            only_load_model=model_only_resume,
        )
        if cfg.EXP.LR_SCHED == "none":
            target_lr = cfg.TRAIN.lr * len(devices)
            old_lrs = reset_optimizer_lr(optimizer, target_lr)
            if rank == 0 and old_lrs != [target_lr]:
                print("Reset optimizer lr after resume: " f"{old_lrs} -> {[target_lr]}")
    else:
        assert model_path == "", model_path
        old_epoch = -1

    if rank == 0:
        print_model_stats(model)

    dist.barrier()

    if rank == 0:
        log_dir = get_log_dir(cfg, logdir_with_time)
        print(f"Log directory: {log_dir}")
        if not os.path.exists(log_dir):
            os.makedirs(log_dir)
        with open(f"{log_dir}/config.yaml", "w") as f:
            with redirect_stdout(f):
                print(cfg.dump())

        # tb is initialized only for rank 0
        tb = utils.TensorboardManager(log_dir)
    else:
        # log_dir and tb should not be used for any rank other than rank 0
        log_dir = ""
        tb = None

    for epoch in range(old_epoch + 1, cfg.TRAIN.num_epochs):
        fn_check_time_limit_and_relaunch = None

        # print epoch number
        if rank == 0:
            print(f"Training for epoch {epoch} / {cfg.TRAIN.num_epochs}")
        if hasattr(loader_train.sampler, "set_epoch"):
            loader_train.sampler.set_epoch(epoch)

        # train
        train_perf, train_loss = train(
            cfg=cfg,
            loader=loader_train,
            model=model,
            optimizer=optimizer,
            device=device,
            fn_check_time_limit_and_relaunch=fn_check_time_limit_and_relaunch,
            rank=rank,
        )

        # update tensorboard
        if rank == 0:
            _lr = (
                lr_sched.optimizer.param_groups[0]["lr"]
                if lr_sched
                else optimizer.param_groups[0]["lr"]
            )
            pprint.pprint(f"Performance: {train_perf}", width=80)
            tb.update("train", epoch, train_perf)
            tb.update(
                "train",
                epoch,
                {"loss": train_loss, "lr": _lr},
            )

        # save checkpoint
        if rank == 0:
            if not (cfg.EXP_EXTRA.save_ckp == 0) and (
                epoch % cfg.EXP_EXTRA.save_ckp == 0
            ):
                save_checkpoint(
                    f"{epoch}",
                    epoch,
                    model,
                    optimizer,
                    lr_sched,
                    cfg,
                    log_dir,
                )

            if cfg.EXP_EXTRA.save_last_ckpt:
                # change name of last checkpoint to second_last so that it is not overwritten by the new last checkpoint.
                # this second last checkpoint will be used to resume training if the training is relaunched because of loss increase
                if os.path.exists(log_dir + "/model_last.pth"):
                    # remove second last checkpoint if it exists
                    if os.path.exists(log_dir + "/model_second_last.pth"):
                        os.remove(log_dir + "/model_second_last.pth")
                    os.rename(
                        log_dir + "/model_last.pth", log_dir + "/model_second_last.pth"
                    )
                if os.path.exists(log_dir + "/model_last"):
                    # remove second last checkpoint if it exists
                    if os.path.exists(log_dir + "/model_second_last"):
                        shutil.rmtree(log_dir + "/model_second_last")
                    os.rename(log_dir + "/model_last", log_dir + "/model_second_last")
                save_checkpoint(
                    "last",
                    epoch,
                    model,
                    optimizer,
                    lr_sched,
                    cfg,
                    log_dir,
                )

        # update learning rate
        if cfg.EXP.LR_SCHED in ["none"]:
            print(f"Current lr: {optimizer.param_groups[0]['lr']}")
        elif cfg.EXP.LR_SCHED in ["cosine_anneal"]:
            lr_sched.step()
            print(f"Current lr: {lr_sched.optimizer.param_groups[0]['lr']}")
        else:
            raise NotImplementedError

    if rank == 0:
        print("Saving the final model")
        save_checkpoint(
            "final",
            cfg.TRAIN.num_epochs - 1,
            model,
            optimizer,
            lr_sched,
            cfg,
            log_dir,
        )

    if rank == 0:
        # close tensorboard
        tb.close()


if __name__ == "__main__":
    register_legacy_dataset_features()
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if DEVICE.type == "cpu":
        print("WARNING: Using CPU")

    parser = argparse.ArgumentParser()
    parser.set_defaults(entry=lambda cmd_args: parser.print_help())
    parser.add_argument("--entry", type=str, default="train")
    parser.add_argument("--exp-config", type=str, default="")
    parser.add_argument("--exp-cfg-opts", type=str, default="")
    parser.add_argument("--model-path", type=str, default="")
    parser.add_argument("--logdir-with-time", action="store_true", default=False)
    parser.add_argument("--resume", action="store_true", default=False)
    parser.add_argument("--model-only-resume", action="store_true", default=False)
    parser.add_argument("--devices", type=str, default="0")

    cmd_args = parser.parse_args()

    if cmd_args.entry == "train":
        assert (
            not cmd_args.logdir_with_time
        ), "Temporarily disable logdir_with_time as it is not handled properly when autoresuming and auto-relaunching with loss increase. It is fine for one time launch or manual relaunching."
        _cfg = get_cfg(cmd_args.exp_config, cmd_args.exp_cfg_opts)
        if cmd_args.resume:
            if cmd_args.model_path == "":
                print(
                    "WARNING: No model path provided, resuming from latest checkpoint"
                )
                log_dir = get_log_dir(_cfg, cmd_args.logdir_with_time)
                cmd_args.model_path = os.path.join(log_dir, "model_last.pth")
            print(f"Resuming from {cmd_args.model_path}")
        else:
            assert cmd_args.model_path == ""
            assert (
                not cmd_args.model_only_resume
            ), "--model-only-resume requires --resume"

        devices = cmd_args.devices.split(",")
        devices = [int(x) for x in devices]
        port = (random.randint(0, 3000) % 3000) + 27000
        mp.spawn(
            entry_train,
            args=(
                _cfg,
                cmd_args.logdir_with_time,
                cmd_args.resume,
                cmd_args.model_only_resume,
                cmd_args.model_path,
                devices,
                port,
            ),
            nprocs=len(devices),
            join=True,
        )

    else:
        assert False
