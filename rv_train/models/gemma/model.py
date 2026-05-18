# Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# Licensed under the CC BY-NC 4.0 license [see LICENSE for details].

import gc
import json
import os
import random
import re
import warnings
from typing import List

import numpy as np
import PIL
import torch
import torch.nn.functional as F
from PIL import Image
from torch import nn
from transformers import (AutoConfig, AutoModelForMultimodalLM, AutoProcessor,
                          LogitsProcessor)

import rv_train.constants as C
from rv_train.utils.train_utils import ForkedPdb as debug  # noqa: F401


class NumberSpaceOnlyProcessor(LogitsProcessor):
    """
    Logits processor that constrains generation to only numbers (0-9), spaces, and end-of-text tokens.
    """

    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        # Get token IDs for allowed tokens
        self.allowed_tokens = set()

        # Add numbers 0-9
        for i in range(10):
            token_id = tokenizer.encode(str(i), add_special_tokens=False)[0]
            self.allowed_tokens.add(token_id)
        # Add space token
        space_token_id = tokenizer.encode(" ", add_special_tokens=False)[0]
        self.allowed_tokens.add(space_token_id)

        # Add end of text token
        if tokenizer.eos_token_id is not None:
            self.allowed_tokens.add(tokenizer.eos_token_id)

    def __call__(self, input_ids, scores):
        # Set logits to negative infinity for all tokens except allowed ones
        mask = torch.full_like(scores, float("-inf"))
        for token_id in self.allowed_tokens:
            mask[:, token_id] = 0
        return scores + mask


class ActionGrammarLogitsProcessor(LogitsProcessor):
    """
    Constrain action generation to N space-separated integers in [0, num_bins].
    """

    def __init__(self, tokenizer, num_actions, num_bins_actions, prompt_lengths):
        self.tokenizer = tokenizer
        self.num_actions = num_actions
        self.num_bins_actions = num_bins_actions
        self.prompt_lengths = [int(x) for x in prompt_lengths]
        self.digit_token_ids = {
            str(i): tokenizer.encode(str(i), add_special_tokens=False)[0]
            for i in range(10)
        }
        self.id_to_char = {v: k for k, v in self.digit_token_ids.items()}
        self.space_token_id = tokenizer.encode(" ", add_special_tokens=False)[0]
        self.id_to_char[self.space_token_id] = " "
        self.eos_token_id = tokenizer.eos_token_id
        self.pad_token_id = tokenizer.pad_token_id

        self.valid_numbers = {str(i) for i in range(num_bins_actions + 1)}
        self.valid_prefixes = set()
        for number in self.valid_numbers:
            for end in range(1, len(number) + 1):
                self.valid_prefixes.add(number[:end])

    def __call__(self, input_ids, scores):
        mask = torch.full_like(scores, float("-inf"))
        for row_idx in range(input_ids.shape[0]):
            allowed = self._allowed_token_ids(input_ids[row_idx], row_idx)
            mask[row_idx, list(allowed)] = 0
        return scores + mask

    def _allowed_token_ids(self, row_input_ids, row_idx):
        prompt_len = self.prompt_lengths[min(row_idx, len(self.prompt_lengths) - 1)]
        generated_ids = row_input_ids[prompt_len:].detach().cpu().tolist()
        text = self._decode_generated_chars(generated_ids)
        completed, current = self._action_state(text)

        if completed >= self.num_actions:
            return {self.eos_token_id}

        allowed = set()
        if current == "":
            for digit, token_id in self.digit_token_ids.items():
                if digit in self.valid_prefixes:
                    allowed.add(token_id)
            return allowed

        if current in self.valid_numbers:
            if completed == self.num_actions - 1:
                allowed.add(self.eos_token_id)
            else:
                allowed.add(self.space_token_id)

        for digit, token_id in self.digit_token_ids.items():
            if current + digit in self.valid_prefixes:
                allowed.add(token_id)

        if not allowed:
            allowed.update(self.digit_token_ids.values())
        return allowed

    def _decode_generated_chars(self, generated_ids):
        chars = []
        for token_id in generated_ids:
            if token_id == self.eos_token_id:
                break
            if self.pad_token_id is not None and token_id == self.pad_token_id:
                continue
            char = self.id_to_char.get(token_id)
            if char is not None:
                chars.append(char)
        return "".join(chars)

    def _action_state(self, text):
        completed = 0
        current = ""
        for char in text:
            if char == " ":
                if current in self.valid_numbers:
                    completed += 1
                    current = ""
                else:
                    return completed, current
            else:
                current += char
        return completed, current


def format_data(system_message, image, instr, action_txt):
    """
    Convert the data into the format required by the model
    :param system_message: str, the system message
    :param image: list of PIL images, the image to be processed
    :param instr: str, the instruction
    :param action_txt: str, the action text
    :return: list of dicts, the format required by the model
    """
    return [
        {
            "role": "system",
            "content": [{"type": "text", "text": system_message}],
        },
        {
            "role": "user",
            "content": [{"type": "image", "image": _image} for _image in image]
            + [{"type": "text", "text": instr}],
        },
        {
            "role": "assistant",
            "content": [{"type": "text", "text": action_txt}],
        },
    ]


class GemmaActor(nn.Module):
    def __init__(
        self,
        gemma_model_id,
        action_type,
        original_action_dim,
        horizon,
        history,
        use_lora=True,
        use_qlora=True,
        num_cam=1,
        lora_config="",
        lora_rank=8,
        rgb_input=False,
        rgb_img_size=(84, 84),
        add_vision_id=False,
        tiled_rgb_imgs=False,
        num_bins_actions=1000,
        use_flash_attention_2=False,
        system_message_version=1,
        action_mask_aug=0,
        action_mask_aug_per=0.1,
        attention_dropout=0.0,
        anti_neutral_weight=0.0,
        action_mask_aug_type="character",
        use_state_token=False,
        num_bins_state=100,
    ):
        """
        :param gemma_model_id: str, the id of the gemma model to use
        :param action_type: str, the type of action to use, either ORIGINAL or EE
        :param original_action_dim: int, the dimension of the original action
        :param horizon: int, the horizon of the action
        :param history: int, the history of the action
        :param use_qlora: bool, whether to use qlora for parameter efficient fine-tuning
        :param num_cam: int, the number of cameras for rgb input
        :param lora_config: str, the lora configuration to use, either empty string or "default"
        :param lora_rank: int, the rank of the lora to use, only used if lora_config is "default"
        :param rgb_input: bool, whether to use rgb image input
        :param rgb_img_size: tuple, the size of the rgb image input (height, width)
        :param add_vision_id: kept for config compatibility; Gemma4 chat templates do not use Qwen vision ids.
        :param tiled_rgb_imgs: bool, whether to tile the rgb images into a single image instead feeding them separately
        :param num_bins_actions: int, the number of bins in which each action dimension is discretized
        :param use_flash_attention_2: bool, whether to use flash attention 2 for faster training and inference
        :param attention_dropout: float, the dropout rate for the attention layer in the gemma model. Only tested when use_lora is False.
        """
        super(GemmaActor, self).__init__()

        # current assumptions
        if use_qlora:
            assert use_lora, "use_lora must be True if use_qlora is True"
        if attention_dropout > 0.0:
            assert (
                not use_lora
            ), "attention_dropout is only supported when use_lora is False"
        assert lora_config in ["", "default", "broad", "mm_vision"]
        if history > 1 or num_cam > 1:
            assert (
                tiled_rgb_imgs
            ), "Gemma4 path currently expects multi-camera/history inputs to be tiled into one image."

        # assert not use_flash_attention_2, "use_flash_attention_2 is not supported yet, it requires tokenizer.pad=left which we have not fully implemented/understood"

        # for Gemma model, we need to load the parameters before DDP
        # in case we want to load the model from a checkpoint
        self.load_param_before_ddp = True

        self.gemma_model_id = gemma_model_id
        self.action_type = action_type
        self.original_action_dim = original_action_dim
        self.horizon = horizon
        self.history = history
        self.use_lora = use_lora
        self.use_qlora = use_qlora
        self.num_cam = num_cam
        self.lora_config = lora_config
        self.lora_rank = lora_rank
        self.rgb_input = rgb_input
        self.rgb_img_size = rgb_img_size
        self.add_vision_id = add_vision_id
        self.tiled_rgb_imgs = tiled_rgb_imgs
        self.num_bins_actions = num_bins_actions
        self.use_flash_attention_2 = use_flash_attention_2
        self.action_mask_aug_per = action_mask_aug_per
        self.attention_dropout = attention_dropout
        self.anti_neutral_weight = anti_neutral_weight
        assert action_mask_aug_type in (
            "character",
            "whole_action",
        ), f"unknown action_mask_aug_type: {action_mask_aug_type}"
        self.action_mask_aug_type = action_mask_aug_type
        self.use_state_token = use_state_token
        self.num_bins_state = num_bins_state

        self.model = self.load_gemma_model(
            gemma_model_id=self.gemma_model_id,
            use_lora=self.use_lora,
            use_qlora=self.use_qlora,
            lora_config=self.lora_config,
            lora_rank=self.lora_rank,
            use_flash_attention_2=self.use_flash_attention_2,
            attention_dropout=self.attention_dropout,
        )

        # Enable gradient checkpointing for full-FT memory budget. Comment in
        # PROGRAM-rule "do not block memory headroom" still applies; this only
        # touches our own gemma wrapper, not the upstream HF Gemma class.
        # We toggle on only for non-LoRA training because LoRA already keeps
        # frozen layers cheap and grad_checkpoint can disturb that flow.
        if not self.use_lora:
            try:
                self.model.gradient_checkpointing_enable(
                    gradient_checkpointing_kwargs={"use_reentrant": False}
                )
            except Exception:
                # Older transformers signatures take no kwargs.
                try:
                    self.model.gradient_checkpointing_enable()
                except Exception:
                    pass

        self.loss_fn = nn.CrossEntropyLoss(ignore_index=-100)

        self.min_pixel = self.max_pixel = self.rgb_img_size[0] * self.rgb_img_size[1]
        if self.rgb_input and self.tiled_rgb_imgs:
            self.min_pixel *= self.history * self.num_cam
            self.max_pixel *= self.history * self.num_cam

        self.processor = self.load_gemma_model_processor(
            gemma_model_id=gemma_model_id,
            min_pixel=self.min_pixel,
            max_pixel=self.max_pixel,
            padding_side="right",
        )
        self.logits_processor = NumberSpaceOnlyProcessor(self.processor.tokenizer)

        # Precompute neutral-action token sequence for anti-neutral aux loss.
        # The neutral action is [500,500,500,421,500,495,0] (= "stay still + gripper open").
        # Char-token 1:1 in Gemma4 tokenizer (verified: each digit / space is one token).
        _neutral_text = "500 500 500 421 500 495 0"
        _neutral_ids = self.processor.tokenizer.encode(
            _neutral_text, add_special_tokens=False
        )
        # Length 25: [5,0,0, ' ', 5,0,0, ' ', 5,0,0, ' ', 4,2,1, ' ', 5,0,0, ' ', 4,9,5, ' ', 0]
        self.register_buffer(
            "_neutral_step_token_ids",
            torch.tensor(_neutral_ids, dtype=torch.long),
            persistent=False,
        )
        self._neutral_step_len = len(_neutral_ids)

        print(
            "WARNING: Using hardcoded dataset stats for DP3. This should be replaced with loading from a file."
        )

        if action_type == C.ORIGINAL:
            self.act_dim = original_action_dim
        elif action_type == C.EE:
            self.act_dim = 7
        else:
            assert False

        self.system_message = f"Analyze the input image and predict robot actions for the next {self.horizon} timesteps. Each action has {self.act_dim} dimensions. Output a single sequence of {self.horizon * self.act_dim} integers (0-{self.num_bins_actions} each), representing the {self.horizon} timesteps sequentially. Provide only space separated numbers. Nothing else."

        # todo: need better way to determine it
        self.num_tokens = 1024
        self.original_dataset_stats = None  # original dataset stats has the same format as the one provided by the dataset
        self.dataset_stats = (
            None  # dataset stats is in the format specific to the model
        )

        self._sysuser_len = None

        self.cache_sysuser_len = False

    def set_dataset_stats(self, dataset_stats):
        """
        Set the dataset stats for the model
        :param dataset_stats: dict, the dataset stats
        """
        if dataset_stats == {}:
            warnings.warn(
                "Dataset stats is empty likely because the system does not have the data used to compute the stats. Ignore this is you are loading a pretrained model."
            )
            return

        self.original_dataset_stats = dataset_stats
        if self.action_type == C.ORIGINAL:
            self.dataset_stats = dataset_stats["out_ori_act"]
        else:
            raise NotImplementedError(f"Action type {self.action_type} not implemented")

    @staticmethod
    def load_gemma_model(
        gemma_model_id,
        use_lora,
        use_qlora,
        lora_config,
        lora_rank,
        use_flash_attention_2,
        attention_dropout,
    ):
        if use_lora:
            from peft import get_peft_model

        peft_lora_config = GemmaActor.build_peft_lora_config(
            lora_config=lora_config,
            lora_rank=lora_rank,
        )

        # Gemma Init
        bnb_config = None
        if use_lora and use_qlora:
            from transformers import BitsAndBytesConfig

            bnb_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_use_double_quant=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_type=torch.bfloat16,
            )

        extra_kwargs = {}
        if use_flash_attention_2:
            # Gemma-4-E2B is a hybrid: sliding layers have head_dim=256
            # (flash_attn 2 supported), full/global layers have head_dim=512
            # (flash_attn 2 NOT supported, ≤256 limit). transformers 5.7
            # accepts a dict here to dispatch per layer_type.
            extra_kwargs["attn_implementation"] = {
                "sliding_attention": "flash_attention_2",
                "full_attention": "sdpa",
            }

        if attention_dropout > 0.0:
            config = AutoConfig.from_pretrained(gemma_model_id)
            config.attention_dropout = attention_dropout
            extra_kwargs["config"] = config

        model = AutoModelForMultimodalLM.from_pretrained(
            gemma_model_id,
            # device_map={"": "cuda:0"},  # Use the explicit map
            quantization_config=bnb_config,
            dtype=torch.bfloat16,
            **extra_kwargs,
        )

        if use_lora and (peft_lora_config is not None):
            model = get_peft_model(model, peft_lora_config)

        return model

    @staticmethod
    def build_peft_lora_config(lora_config, lora_rank):
        if lora_config == "":
            return None
        if lora_config not in ["default", "broad", "mm_vision"]:
            raise ValueError(f"Invalid lora_config: {lora_config}")

        from peft import LoraConfig

        if lora_config == "default":
            target_modules = r".*language_model.*\.(q_proj|v_proj)$"
        elif lora_config == "broad":
            target_modules = (
                r".*language_model.*\."
                r"(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)$"
            )
        else:
            # Extend the language LoRA recipe into Gemma4's multimodal bridge
            # and vision tower. Vision tower projections are wrapped by
            # Gemma4ClippableLinear, so the actual Linear target ends in
            # `.linear`.
            target_modules = (
                r".*language_model.*\."
                r"(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)$|"
                r".*language_model.*\."
                r"(per_layer_input_gate|per_layer_projection|per_layer_model_projection)$|"
                r".*embed_vision\.embedding_projection$|"
                r".*vision_tower.*\."
                r"(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)\.linear$"
            )

        return LoraConfig(
            lora_alpha=16,
            lora_dropout=0.05,
            r=lora_rank,
            bias="none",
            target_modules=target_modules,
            task_type="CAUSAL_LM",
        )

    @staticmethod
    def load_gemma_model_processor(
        gemma_model_id,
        min_pixel,
        max_pixel,
        padding_side,
    ):
        if padding_side is not None:
            processor = AutoProcessor.from_pretrained(gemma_model_id)
            processor.tokenizer.padding_side = padding_side
        else:
            processor = AutoProcessor.from_pretrained(gemma_model_id)

        return processor

    def get_min_max_act(self, instruction):
        """
        Get the min and max action for the instruction.
        :param instruction: str, the instruction for the current episode. This is needed for libero bounds 99% as the action space is different for different instructions.
        :return: torch.Tensor, the min and max action.
        """
        assert instruction is not None, "instruction is needed for libero bounds 99%"
        min_act = []
        max_act = []
        for _instruction in instruction:
            _suite = self.instruction_to_suite[_instruction]
            min_act.append(torch.tensor(self.dataset_stats[_suite]["min"]))
            max_act.append(torch.tensor(self.dataset_stats[_suite]["max"]))
        min_act = torch.stack(min_act, dim=0)
        max_act = torch.stack(max_act, dim=0)
        return min_act, max_act

    def get_text_action(self, actions, instruction=None):
        """
        Get the text action from the actions.
        :param actions: torch.Tensor, the actions to convert to text.
        :param instruction: str, the instruction for the current episode. This is needed for libero bounds 99% as the action space is different for different instructions.
        :return: List[str], the text action.
        """
        # TODO: implement this for ee action space
        if (
            (not hasattr(self, "_min_act"))
            or (not hasattr(self, "_max_act"))
            or (self._min_act.device != actions.device)
            or (self._max_act.device != actions.device)
        ):
            # safer to recompute the min and max action for each device
            min_act = torch.tensor(self.dataset_stats["min"], device=actions.device)
            max_act = torch.tensor(self.dataset_stats["max"], device=actions.device)
            self._min_act = min_act
            self._max_act = max_act
        else:
            # use the cached min and max action
            min_act = self._min_act
            max_act = self._max_act

        assert torch.all(min_act <= actions) and torch.all(
            actions <= max_act
        ), f"Action is out of range: {actions}"

        actions = (actions - min_act) / (max_act - min_act)
        actions *= self.num_bins_actions
        actions = torch.round(actions).long()
        actions = actions.reshape(actions.shape[0], -1)
        action_txt = [" ".join(map(str, x.tolist())) for x in actions]

        return action_txt

    def get_action_from_text_action(self, action_txt, instruction=None):
        """
        Get the action from the text action.
        :param action_txt: List[str], the text action.
        :param instruction: str, the instruction for the current episode. This is needed for libero bounds 99% as the action space is different for different instructions.
        """
        # TODO: implement this for ee action space
        bs = len(action_txt)
        min_act = torch.tensor(self.dataset_stats["min"])
        max_act = torch.tensor(self.dataset_stats["max"])

        try:
            parsed_actions = [self._parse_action_numbers(x) for x in action_txt]
            target_len = self.horizon * self.act_dim
            normalized_actions = []
            for parsed_action in parsed_actions:
                if len(parsed_action) == 0:
                    raise ValueError("No action numbers found")
                if len(parsed_action) < target_len:
                    parsed_action = parsed_action + [parsed_action[-1]] * (
                        target_len - len(parsed_action)
                    )
                normalized_actions.append(parsed_action[:target_len])

            action = torch.tensor(normalized_actions, dtype=torch.float32)
            action = action.reshape(bs, self.horizon, self.act_dim)
            # if action.shape[1] < self.horizon, pad the action with the last action
            if action.shape[1] < self.horizon:
                action = torch.cat(
                    [
                        action,
                        action[:, -1:].repeat(1, self.horizon - action.shape[1], 1),
                    ],
                    dim=1,
                )
            if action.shape[1] > self.horizon:
                action = action[:, : self.horizon]
            action = ((action / self.num_bins_actions) * (max_act - min_act)) + min_act
        except Exception as e:
            print(f"Error in parsing action text: {e}")
            print([x[:240] for x in action_txt])
            action = ((min_act + max_act) / 2).repeat(bs, self.horizon, 1)

        return action

    def _validate_action_text(self, action_txt, expected_count):
        """
        Strictly validate generated action text before parser fallback.
        """
        if not isinstance(action_txt, str):
            return {
                "valid": False,
                "reason": "not_string",
                "count": 0,
                "expected_count": expected_count,
            }
        if action_txt == "":
            return {
                "valid": False,
                "reason": "empty",
                "count": 0,
                "expected_count": expected_count,
            }
        if action_txt != action_txt.strip(" "):
            return {
                "valid": False,
                "reason": "edge_space",
                "count": 0,
                "expected_count": expected_count,
            }
        if re.search(r"[^0-9 ]", action_txt):
            return {
                "valid": False,
                "reason": "invalid_char",
                "count": 0,
                "expected_count": expected_count,
            }

        tokens = action_txt.split(" ")
        if any(token == "" for token in tokens):
            return {
                "valid": False,
                "reason": "empty_token",
                "count": len(tokens),
                "expected_count": expected_count,
            }
        if len(tokens) != expected_count:
            return {
                "valid": False,
                "reason": "bad_count",
                "count": len(tokens),
                "expected_count": expected_count,
            }

        for index, token in enumerate(tokens):
            if len(token) > 1 and token.startswith("0"):
                return {
                    "valid": False,
                    "reason": "leading_zero",
                    "count": len(tokens),
                    "expected_count": expected_count,
                    "index": index,
                    "token": token,
                }
            value = int(token)
            if value > self.num_bins_actions:
                return {
                    "valid": False,
                    "reason": "out_of_range",
                    "count": len(tokens),
                    "expected_count": expected_count,
                    "index": index,
                    "token": token,
                }

        return {
            "valid": True,
            "reason": "ok",
            "count": len(tokens),
            "expected_count": expected_count,
        }

    def _parse_action_numbers(self, action_txt):
        """
        Parse generated action text into integer action bins.

        Gemma can omit spaces and emit compact digit runs such as
        ``500500301...1000000``. Recover those as mostly 3-digit bins, single
        zero bins, and the explicit 4-digit ``1000`` boundary value.
        """
        parsed = []
        for token in re.findall(r"\d+", action_txt.strip()):
            if len(token) <= 4 and (len(token) == 1 or not token.startswith("0")):
                value = int(token)
                if value <= self.num_bins_actions:
                    parsed.append(value)
                    continue
            parsed.extend(self._split_compact_action_digits(token))
        return [min(max(value, 0), self.num_bins_actions) for value in parsed]

    def _split_compact_action_digits(self, digits):
        values = []
        i = 0
        max_token = str(self.num_bins_actions)
        while i < len(digits):
            if digits[i] == "0":
                values.append(0)
                i += 1
            elif digits.startswith(max_token, i):
                values.append(self.num_bins_actions)
                i += len(max_token)
            elif i + 3 <= len(digits):
                values.append(int(digits[i : i + 3]))
                i += 3
            else:
                values.append(int(digits[i:]))
                break
        return values

    def check_inputs(
        self,
        pc,
        rgb_pc,
        instr,
        rgb,
        ori_act,
        ee_pos,
        ee_rot,
        ee_gri,
        out_ee_pos,
        out_ee_rot,
        out_ee_gri,
        out_ori_act,
        get_loss,
        get_action,
        get_one_step_action,
        last_action_txt,
    ):
        assert (
            self.dataset_stats is not None
        ), "dataset_stats must be set before calling forward"
        assert isinstance(instr, list)

        assert not (get_loss and get_action)
        assert get_loss or get_action
        if get_one_step_action:
            assert get_action
            assert isinstance(last_action_txt, str)
            assert len(instr) == 1, "one_step_action is only supported for batch size 1"
        if self.rgb_input:
            assert rgb is not None
            assert rgb.shape[1:] == (
                self.history,
                self.num_cam,
                *self.rgb_img_size,
                3,
            ), f"rgb.shape: {rgb.shape}, self.history: {self.history}, self.num_cam: {self.num_cam}, self.rgb_img_size: {self.rgb_img_size}"
            # some room for numerical errors
            # 0, 2, 255 are valid values
            assert (rgb.min() >= -1e-2) and (
                1.99 <= rgb.max() <= 255.01
            ), f"rgb.min(): {rgb.min()}, rgb.max(): {rgb.max()}"
        else:
            assert rgb is None

        assert pc is None
        assert rgb_pc is None

    def get_imgs(
        self,
        bs,
        pc,
        rgb_pc,
        rgb,
    ):
        """
        Get the images for the given inputs
        :param bs: int, the batch size
        :param pc: torch.Tensor, the point cloud
        :param rgb_pc: torch.Tensor, the rgb point cloud
        :param rgb: torch.Tensor, the rgb image
        :return: list of list of PIL images
        """
        imgs = [[] for _ in range(bs)]

        if self.rgb_input:
            for i, _rgb in enumerate(rgb):
                _imgs = []
                for j in range(self.history):
                    for k in range(self.num_cam):
                        _imgs.append(_rgb[j][k])
                if self.tiled_rgb_imgs:
                    _imgs = [self.tile_images(_imgs)]
                _imgs = [
                    Image.fromarray(x.cpu().numpy().astype(np.uint8)) for x in _imgs
                ]
                imgs[i].extend(_imgs)

        return imgs

    def get_gemma_inputs(
        self,
        bs: int,
        imgs: List[List[PIL.Image.Image]],
        instr: List[str],
        action_txt: List[str],
        drop_assistant: bool = False,
        add_generation_prompt: bool = False,
    ):
        """
        Get the Gemma inputs for the given inputs
        :param bs: int, the batch size
        :param imgs: list of list of PIL images
        :param instr: list of strings
        :param action_txt: list of strings
        :param drop_assistant: bool, whether to drop the assistant portion.
        :param add_generation_prompt: bool, whether to add the generation prompt assistant\n.
        """

        examples = [
            format_data(
                system_message=self.system_message,
                image=imgs[i],
                instr=instr[i],
                action_txt=action_txt[i],
            )
            for i in range(bs)
        ]
        if drop_assistant:
            # drop the assistant portion so the model must generate it
            examples = [e[:2] for e in examples]

        texts = [
            self.processor.apply_chat_template(
                example,
                tokenize=False,
                add_generation_prompt=add_generation_prompt,
                enable_thinking=False,
            )
            # when add_generation_prompt is True, it will add the prompt
            # `assistant\n` to the end of the input text
            for example in examples
        ]
        image_inputs = imgs

        model_inputs = self.processor(
            text=texts, images=image_inputs, return_tensors="pt", padding=True
        )
        for key in model_inputs:
            model_inputs[key] = model_inputs[key].to(
                next(self.model.parameters()).device
            )
        return model_inputs, examples

    def forward(
        self,
        pc=None,
        rgb_pc=None,
        instr=None,
        rgb=None,
        ori_act=None,
        ee_pos=None,
        ee_rot=None,
        ee_gri=None,
        out_ee_pos=None,
        out_ee_rot=None,
        out_ee_gri=None,
        out_ori_act=None,
        proprio=None,
        get_loss=True,
        get_action=False,
        generate_temperature=0.1,
        get_one_step_action=False,
        last_action_txt="",
        model_inputs=None,
        sysuser_lens=None,
        action_txt=None,
    ):
        """
        Forward pass for the Gemma model

        Parameters
        ----------
        pc : optional
            Point cloud data
        rgb_pc : optional
            RGB point cloud data
        instr : optional
            Instructions
        rgb : optional
            RGB images
        ori_act : optional
            Original actions
        ee_pos : optional
            End effector position
        ee_rot : optional
            End effector rotation
        ee_gri : optional
            End effector gripper state
        out_ee_pos : optional
            Output end effector position
        out_ee_rot : optional
            Output end effector rotation
        out_ee_gri : optional
            Output end effector gripper state
        out_ori_act : optional
            Output original actions
        get_loss : bool, default=True
            Whether to calculate and return loss
        get_action : bool, default=False
            Whether to get actions
        generate_temperature : float, default=0.1
            Temperature for generation
        get_one_step_action : bool, default=False
            Whether to run the model forward for only one step of action at a time. If True,
            we complete the last_action_txt to next action string sufficient to decode the
            action for one next step. If False, we complete the last_action_txt to next
            action string sufficient to decode the action for all the next steps.
        last_action_txt : str, default=""
            The last action text to complete to get the next action text. This is only
            used when get_one_step_action is True.

        Returns
        -------
        dict or tuple
            Model outputs (should specify exact return structure)

        Raises
        ------
        Exception
            Any exceptions that can be raised (if applicable)
        """
        if model_inputs is not None:
            assert get_loss, "preprocessed model_inputs are only used for training"
            assert not get_action
            assert sysuser_lens is not None
            assert action_txt is not None
            bs = len(action_txt)
            model_inputs = {
                key: value.to(next(self.model.parameters()).device)
                if isinstance(value, torch.Tensor)
                else value
                for key, value in model_inputs.items()
            }
        else:
            self.check_inputs(
                pc=pc,
                rgb_pc=rgb_pc,
                instr=instr,
                rgb=rgb,
                ori_act=ori_act,
                ee_pos=ee_pos,
                ee_rot=ee_rot,
                ee_gri=ee_gri,
                out_ee_pos=out_ee_pos,
                out_ee_rot=out_ee_rot,
                out_ee_gri=out_ee_gri,
                out_ori_act=out_ori_act,
                get_loss=get_loss,
                get_action=get_action,
                get_one_step_action=get_one_step_action,
                last_action_txt=last_action_txt,
            )

            bs = len(instr)

            # imgs is list of list of PIL images
            imgs = self.get_imgs(
                bs=bs,
                pc=pc,
                rgb_pc=rgb_pc,
                rgb=rgb,
            )

            # TODO: implement this for ee action space
            if out_ori_act is None:
                assert not get_loss
                action_txt = [[]] * bs
            else:
                action_txt = self.get_text_action(out_ori_act, instruction=instr)

            # Optional: prepend discretized state to instruction so the model
            # can condition on the current robot pose (vla0-smol style).
            # Requires dataloader IMAGE.return_proprio = True so `proprio`
            # arrives in the forward kwargs.
            if self.use_state_token and proprio is not None:
                # proprio shape: (B, history, state_dim) — take last (current).
                if proprio.dim() == 3:
                    cur_state = proprio[:, -1, :]  # (B, state_dim)
                else:
                    cur_state = proprio  # (B, state_dim)
                # Clamp to known LIBERO range and discretize to num_bins_state.
                cur_state = torch.clamp(cur_state, -2.0, 2.0)
                bins = (
                    (cur_state + 2.0) / 4.0 * (self.num_bins_state - 1)
                ).long()
                bins = torch.clamp(bins, 0, self.num_bins_state - 1)
                bins_list = bins.detach().cpu().tolist()
                instr = [
                    f"{instr[i]} State: " + " ".join(str(b) for b in bins_list[i])
                    for i in range(bs)
                ]

            model_inputs, examples = self.get_gemma_inputs(
                bs=bs,
                imgs=imgs,
                instr=instr,
                action_txt=action_txt,
                drop_assistant=get_action,  # when getting action, we drop the assistant portion
                add_generation_prompt=get_action,  # when getting action, we add the generation prompt assistant\n so that the model need not generate it
            )

        if get_loss:
            labels = model_inputs["input_ids"].clone()
            # mask system message and image token IDs in the labels
            for i in range(bs):
                if sysuser_lens is not None:
                    sysuser_len = int(sysuser_lens[i])
                elif (self._sysuser_len is None) or (not self.cache_sysuser_len):
                    example = examples[i]
                    sysuser_conv = example[:-1]
                    generation_prompt_text = self.processor.apply_chat_template(
                        sysuser_conv,
                        tokenize=False,
                        add_generation_prompt=True,
                        enable_thinking=False,
                    )

                    generation_prompt_inputs = self.processor(
                        text=[generation_prompt_text],
                        images=[imgs[i]],
                        return_tensors="pt",
                        padding=True,
                    )

                    sysuser_len = generation_prompt_inputs["input_ids"].shape[1]
                    self._sysuser_len = sysuser_len
                else:
                    sysuser_len = self._sysuser_len
                # TIP: to decode the input use:
                # when padding is right: self.processor.decode(model_inputs["input_ids"][0][0:sysuser_len])
                # when padding is left: self.processor.decode(model_inputs["input_ids"][0][num_pad_tokens: num_pad_tokens + sysuser_len])
                pad_token_id = self.processor.tokenizer.pad_token_id
                if pad_token_id is None:
                    pad_token_id = self.processor.tokenizer.eos_token_id

                if self.processor.tokenizer.padding_side == "right":
                    labels[i, :sysuser_len] = -100
                elif self.processor.tokenizer.padding_side == "left":
                    num_pad_tokens = sum(labels[i] == pad_token_id).item()
                    labels[i, num_pad_tokens : num_pad_tokens + sysuser_len] = -100
                else:
                    raise ValueError(
                        f"Unknown padding side: {self.processor.tokenizer.padding_side}"
                    )

                assert (
                    not self.processor.tokenizer.padding_side == "left"
                ), "current implementation only supports right padding"
                # for debugging, compare
                # self.processor.decode(model_inputs["input_ids"][i][model_inputs["attention_mask"][i] == 1])
                # with self.processor.decode(model_inputs["input_ids"][i])
                _action_txt = action_txt[i]
                # 10% of sample has no augmentation
                if random.random() < 0.1:
                    _action_mask_aug_per = 0.0
                else:
                    _action_mask_aug_per = random.uniform(0.0, self.action_mask_aug_per)
                if self.action_mask_aug_type == "whole_action":
                    # VLA-0-Smol style: mask the entire 7-bin step ("X X X X X X X")
                    # as one unit, rather than individual digits. Char-token 1:1
                    # holds for Gemma4 so we can walk the action_txt characters
                    # and group them into per-step spans.
                    step_dim = self.original_action_dim  # 7 for LIBERO
                    gt_bins = _action_txt.split()
                    num_steps = len(gt_bins) // step_dim
                    n_mask_steps = int(num_steps * _action_mask_aug_per)
                    mask_step_idx_set = set(
                        random.sample(range(num_steps), n_mask_steps)
                    )
                    mask_indices = []
                    char_offset = 0
                    for s in range(num_steps):
                        # Reconstruct the text span for this step. We always
                        # append a trailing separator (space) except after the
                        # final step's last token, but the masking only covers
                        # the bin digits themselves, not the separators.
                        step_bins = gt_bins[s * step_dim : (s + 1) * step_dim]
                        bin_span_lens = [len(b) for b in step_bins]
                        # number of internal separators (between bins) = step_dim - 1
                        internal_seps = step_dim - 1
                        step_text_len = sum(bin_span_lens) + internal_seps
                        if s in mask_step_idx_set:
                            # mask every character in this step's span (digits +
                            # internal separators)
                            mask_indices.extend(
                                range(char_offset, char_offset + step_text_len)
                            )
                        # advance past this step + trailing separator (space)
                        char_offset += step_text_len + 1
                else:
                    # default: character-level random masking
                    mask_len = int(len(_action_txt) * _action_mask_aug_per)
                    mask_indices = random.sample(range(len(_action_txt)), mask_len)
                mask_indices = [
                    x + sysuser_len for x in mask_indices
                ]  # add sysuser_len to the mask indices to get the correct indices of these tokens
                labels[
                    i, mask_indices
                ] = -100  # these elements will not be used for loss calculation
                model_inputs["input_ids"][
                    i, mask_indices
                ] = 30  # replace the input ids with '?' token id

            labels[labels == pad_token_id] = -100

            outputs = self.model(**model_inputs)
            logits = outputs.logits  # (batch_size, seq_len, vocab_size)

            # copied from modeling_gemma2_5_vl.py to compute the loss
            # Upcast to float if we need to compute the loss to avoid potential precision issues
            logits = logits.float()
            # Shift so that tokens < n predict n
            shift_logits = logits[..., :-1, :].contiguous()  # [B, T-1, V]
            shift_labels = labels[..., 1:].contiguous()  # [B, T-1]
            shift_labels = shift_labels.to(shift_logits.device)
            # Flatten the tokens
            flat_logits = shift_logits.view(-1, shift_logits.size(-1))
            flat_labels = shift_labels.view(-1)
            loss = self.loss_fn(flat_logits, flat_labels)

            # Anti-neutral auxiliary loss: penalize emission of the neutral
            # action [500,500,500,421,500,495,0] at action token positions when
            # the GT differs. The neutral step is 25 tokens (char-token 1:1);
            # we cycle that 25-token pattern modulo the action-token index per
            # sample, which is a good approximation because most GT steps in
            # LIBERO have all bins ∈ [100,999] (= 25-token steps).
            if (
                self.anti_neutral_weight > 0
                and self._neutral_step_token_ids.numel() > 0
            ):
                action_mask = shift_labels != -100  # [B, T-1]
                # 0-indexed position among action tokens, per-sample (resets at row).
                # cumsum then subtract 1 so first action token gets index 0.
                action_idx = action_mask.long().cumsum(dim=-1) - 1
                pos_in_step = action_idx.clamp(min=0) % self._neutral_step_len
                neutral_at_pos = self._neutral_step_token_ids.to(shift_labels.device)[
                    pos_in_step
                ]  # [B, T-1]

                log_probs = F.log_softmax(shift_logits, dim=-1)
                neutral_logp = log_probs.gather(
                    -1, neutral_at_pos.unsqueeze(-1)
                ).squeeze(-1)
                neutral_prob = neutral_logp.exp()

                gt_is_neutral = shift_labels == neutral_at_pos
                penalty_mask = action_mask & ~gt_is_neutral
                denom = penalty_mask.float().sum().clamp(min=1.0)
                penalty = (neutral_prob * penalty_mask.float()).sum() / denom
                loss = loss + self.anti_neutral_weight * penalty

            return {"loss": loss}

        if get_action:
            sample_args = {}
            if generate_temperature > 0:
                sample_args["temperature"] = generate_temperature
            else:
                sample_args[
                    "do_sample"
                ] = False  # greedy search, this makes the generation deterministic

            if get_one_step_action:
                # we calculate the max number of tokens to generate for one step of action
                # +1 is for the space token
                max_new_tokens = self.act_dim * (len(str(self.num_bins_actions)) + 1)
                expected_action_count = (
                    len(self._parse_action_numbers(last_action_txt)) + self.act_dim
                )
                if last_action_txt != "":
                    last_action_txt_ids = self.processor.tokenizer(
                        last_action_txt, return_tensors="pt"
                    )["input_ids"].to(model_inputs["input_ids"].device)
                    model_inputs["input_ids"] = torch.cat(
                        [model_inputs["input_ids"], last_action_txt_ids], dim=1
                    )
                    model_inputs["attention_mask"] = torch.cat(
                        [
                            model_inputs["attention_mask"],
                            torch.ones_like(last_action_txt_ids),
                        ],
                        dim=1,
                    )
            else:
                generate_action_steps = int(
                    os.environ.get("VLA0_GENERATE_ACTION_STEPS", self.horizon)
                )
                generate_action_steps = max(1, min(generate_action_steps, self.horizon))
                max_new_tokens = (
                    generate_action_steps
                    * self.act_dim
                    * (len(str(self.num_bins_actions)) + 1)
                )
                expected_action_count = generate_action_steps * self.act_dim

            logits_processors = [self.logits_processor]
            if not get_one_step_action:
                prompt_lengths = model_inputs["attention_mask"].sum(dim=1).tolist()
                logits_processors = [
                    ActionGrammarLogitsProcessor(
                        tokenizer=self.processor.tokenizer,
                        num_actions=expected_action_count,
                        num_bins_actions=self.num_bins_actions,
                        prompt_lengths=prompt_lengths,
                    )
                ]

            generated_ids = self.model.generate(
                **model_inputs,
                logits_processor=logits_processors,
                max_new_tokens=max_new_tokens,
                **sample_args,
            )

            input_ids = model_inputs["input_ids"]
            generated_ids_trimmed = [
                out_ids[len(in_ids) :]
                for in_ids, out_ids in zip(input_ids, generated_ids)
            ]
            generated_action_txt = self.processor.batch_decode(
                generated_ids_trimmed,
                skip_special_tokens=True,
                clean_up_tokenization_spaces=False,
            )

            if get_one_step_action:
                # TODO: Only supports batch size 1
                generated_action_txt = [last_action_txt + generated_action_txt[0]]

            action_text_validation = [
                self._validate_action_text(text, expected_action_count)
                for text in generated_action_txt
            ]

            out_ori_act = self.get_action_from_text_action(
                generated_action_txt, instruction=instr
            )

            if get_one_step_action:
                out_ori_act = out_ori_act[:, -1:]

            return {
                "gt_action_text": action_txt,
                "pred_action_txt": generated_action_txt,
                "pred_action_text_valid": [
                    validation["valid"] for validation in action_text_validation
                ],
                "pred_action_text_validation": action_text_validation,
                "gt_out_ori_act": out_ori_act,
                "out_ori_act": out_ori_act,
            }

    def save_pretrained(self, path):
        self.model.save_pretrained(path)
        self.processor.save_pretrained(path)

    def from_pretrained(self, path, is_trainable=True):
        _device = next(self.parameters()).device
        # This way works
        del self.model
        torch.cuda.empty_cache()
        gc.collect()

        if self.use_lora:
            from peft import PeftModel

            base_model = self.load_gemma_model(
                gemma_model_id=self.gemma_model_id,
                use_lora=self.use_lora,
                use_qlora=self.use_qlora,
                lora_config="",  # None regarless of lora config as lora is added later using PeftModel
                lora_rank=self.lora_rank,  # Doesn't matter here as lora_config is None
                use_flash_attention_2=self.use_flash_attention_2,
                attention_dropout=self.attention_dropout,
            )

            peft_lora_config = self.build_peft_lora_config(
                lora_config=self.lora_config,
                lora_rank=self.lora_rank,
            )
            saved_target_modules = None
            adapter_config_path = os.path.join(path, "adapter_config.json")
            if os.path.exists(adapter_config_path):
                with open(adapter_config_path, "r") as f:
                    saved_target_modules = json.load(f).get("target_modules")

            current_target_modules = (
                peft_lora_config.target_modules
                if peft_lora_config is not None
                else saved_target_modules
            )
            load_kwargs = {}
            if peft_lora_config is not None:
                load_kwargs["config"] = peft_lora_config

            if (
                saved_target_modules is not None
                and current_target_modules != saved_target_modules
            ):
                print(
                    "Expanding Gemma4 PEFT target_modules from checkpoint "
                    f"{saved_target_modules} to current {current_target_modules}. "
                    "Existing adapter weights are loaded; newly added LoRA "
                    "weights keep their PEFT initialization."
                )
                with warnings.catch_warnings():
                    warnings.filterwarnings(
                        "ignore",
                        message=r"Found missing adapter keys while loading the checkpoint:.*",
                    )
                    self.model = PeftModel.from_pretrained(
                        base_model,
                        path,
                        is_trainable=is_trainable,
                        **load_kwargs,
                    )
            else:
                self.model = PeftModel.from_pretrained(
                    base_model,
                    path,
                    is_trainable=is_trainable,
                    **load_kwargs,
                )
            print("Loading Gemma4 PEFT model from", path)
        else:
            extra_kwargs = {}
            if self.use_flash_attention_2:
                # Hybrid Gemma-4 head_dim dispatch (see __init__ site for details).
                extra_kwargs["attn_implementation"] = {
                    "sliding_attention": "flash_attention_2",
                    "full_attention": "sdpa",
                }
            if self.attention_dropout > 0.0:
                config = AutoConfig.from_pretrained(path)
                config.attention_dropout = self.attention_dropout
                extra_kwargs["config"] = config
            self.model = AutoModelForMultimodalLM.from_pretrained(
                path,
                # device_map={"": "cuda:0"},
                dtype=torch.bfloat16,
                **extra_kwargs,
            )
            print("Loading Gemma4 full model from", path)
            try:
                self.model.gradient_checkpointing_enable(
                    gradient_checkpointing_kwargs={"use_reentrant": False}
                )
            except Exception:
                try:
                    self.model.gradient_checkpointing_enable()
                except Exception:
                    pass

        self.processor = AutoProcessor.from_pretrained(path)
        self.processor.tokenizer.padding_side = "right"

        print("Loading Gemma4 processor from", path)

        GemmaActor.to(self, _device)

    def to(self, device):
        super().to(device)
        # if device is interger like 0 or "0", convert to cuda:0
        if isinstance(device, int) or (isinstance(device, str) and device.isnumeric()):
            device = f"cuda:{device}"
        if hasattr(self, "renderer"):
            self.renderer.renderer.device = device
            self.renderer.cameras.to(device)

    def tile_images(self, images):
        """
        Tile a images into a single image
        :param images: Tensor of shape (bs, H, W, 3) or list of tensors of shape (H, W, 3)
        :return: Tensor of shape (bs, H, W, 3)
        """
        for img in images:
            assert len(img.shape) == 3, f"img.shape: {img.shape}"
            assert img.shape[2] == 3, f"img.shape: {img.shape}"

        widths, heights = zip(*(im.shape[:-1] for im in images))
        total_width = sum(widths)
        max_height = max(heights)
        dst = torch.zeros((max_height, total_width, 3), device=images[0].device)
        current_x = 0
        for i, img in enumerate(images):
            dst[: img.shape[0], current_x : current_x + img.shape[1], :] = img
            current_x += img.shape[1]
        return dst
