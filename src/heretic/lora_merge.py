# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

"""Merge PEFT-format LoRA tensors directly into a Hugging Face model.

PEFT can only attach LoRA adapters to modules (``nn.Linear`` and friends), and
it locates them by exact module name. Adapters produced by the EXL3 backend
break both assumptions:

* ExLlamaV3 *unfuses* MoE experts during conversion: every expert becomes its
  own Linear (``...experts.<I>.down_proj``), whereas Transformers stores the
  experts of most MoE architectures as a single 3D parameter
  (``...experts.down_proj`` with shape ``(experts, out, in)``). Such adapters
  have no module to attach to and PEFT silently drops them.
* ExLlamaV3 slices very wide MLP projections (``...down_proj.slice.<M>``).
* The quantized model's tensor names can carry a different prefix than the
  Hugging Face base model (e.g. a Gemma backbone nested inside a custom
  wrapper model).

This module therefore applies ``W += B @ A`` itself: it re-fuses per-expert
adapters into the fused parameter, reassembles slices, and falls back to
matching on the ``layers.<N>.…`` tail of the name when the prefix differs.

IMPORTANT: This file must stay self-contained (standard library, torch and
lazily imported transformers, safetensors and huggingface_hub only).
``Exl3Model.save_adapter`` embeds its source verbatim into the standalone
``merge.py`` shipped with adapters.
"""

import collections
import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
from torch import Tensor

_ADAPTER_KEY_REGEX = re.compile(
    r"^(?:base_model\.model\.)?(.+)\.lora_([AB])(?:\.[^.]+)?\.weight$"
)
_SLICE_REGEX = re.compile(r"^(.+)\.slice\.(\d+)$")
_UNFUSED_EXPERT_REGEX = re.compile(r"^(.+)\.(\d+)\.([^.]+)$")
_LAYER_TAIL_REGEX = re.compile(r"(?:^|\.)(layers\.\d+\..+)$")


@dataclass
class MergeReport:
    # Adapters added to an ordinary 2D weight (including slices).
    merged_linear: int = 0
    # Per-expert adapters re-fused into a 3D expert parameter.
    merged_fused: int = 0
    # Adapter module names that could not be applied, with the reason.
    unmatched: dict[str, str] = field(default_factory=dict)

    @property
    def merged(self) -> int:
        return self.merged_linear + self.merged_fused


def select_model_class(model: str) -> Any:
    """Choose the Auto class that can load ``model``.

    Multimodal models need AutoModelForImageTextToText, text-only models
    AutoModelForCausalLM. Models that ship custom code and register it only
    for AutoModel (e.g. a wrapper around a Gemma backbone) need AutoModel.
    """
    from transformers import (
        AutoModel,
        AutoModelForCausalLM,
        AutoModelForImageTextToText,
        PretrainedConfig,
    )

    config = PretrainedConfig.get_config_dict(model)[0]

    if "vision_config" in config:
        name, model_class = "AutoModelForImageTextToText", AutoModelForImageTextToText
    else:
        name, model_class = "AutoModelForCausalLM", AutoModelForCausalLM

    auto_map = config.get("auto_map") or {}
    if "AutoModel" in auto_map and name not in auto_map:
        return AutoModel

    return model_class


def _collect_adapters(state: dict[str, Tensor]) -> dict[str, dict[str, Tensor]]:
    adapters: dict[str, dict[str, Tensor]] = {}
    for key, tensor in state.items():
        match = _ADAPTER_KEY_REGEX.match(key)
        if match is not None:
            adapters.setdefault(match.group(1), {})[match.group(2)] = tensor
    return adapters


def _common_suffix_length(a: str, b: str) -> int:
    a_parts, b_parts = a.split("."), b.split(".")
    length = 0
    while (
        length < min(len(a_parts), len(b_parts))
        and a_parts[-1 - length] == b_parts[-1 - length]
    ):
        length += 1
    return length


def _find(name: str, weights: dict[str, Tensor], accept: Any) -> str | None:
    """Find the weight called ``name``, tolerating a different name prefix."""
    if name in weights:
        return name if accept(weights[name]) else None

    match = _LAYER_TAIL_REGEX.search(name)
    if match is None:
        return None
    tail = match.group(1)

    candidates = [
        candidate
        for candidate, weight in weights.items()
        if (candidate == tail or candidate.endswith("." + tail)) and accept(weight)
    ]
    if len(candidates) > 1:
        # Prefer the candidate that shares the most trailing name segments,
        # e.g. "...language_model.layers.0..." over "...vision_tower.layers.0...".
        best = max(_common_suffix_length(name, candidate) for candidate in candidates)
        candidates = [
            candidate
            for candidate in candidates
            if _common_suffix_length(name, candidate) == best
        ]
    return candidates[0] if len(candidates) == 1 else None


def _add_delta(target: Tensor, delta: Tensor) -> None:
    # Add in float32 and round once, rather than rounding the (small) delta
    # to the weight's dtype before adding it.
    target.copy_((target.float() + delta.to(target.device)).to(target.dtype))


@torch.no_grad()
def merge_lora_state_dict(
    model: Any,
    state: dict[str, Tensor],
    scale: float = 1.0,
) -> MergeReport:
    """Add ``scale * B @ A`` to the weights of ``model``, in place.

    ``state`` uses PEFT's layout: ``[base_model.model.]<module>.lora_A.weight``
    with shape ``(rank, in_features)`` and ``<module>.lora_B.weight`` with
    shape ``(out_features, rank)``. ``scale`` is ``lora_alpha / r``.
    """
    report = MergeReport()

    weights: dict[str, Tensor] = {}
    for name, parameter in model.named_parameters():
        if parameter.dim() == 2 and name.endswith(".weight"):
            weights[name[: -len(".weight")]] = parameter
        elif parameter.dim() == 3:
            weights[name] = parameter

    # Column offsets of sliced projections: slices are consecutive ranges of
    # the input features, in slice order.
    slice_offsets: dict[str, int] = {}
    slice_widths: dict[str, list[tuple[int, int]]] = {}
    adapters = _collect_adapters(state)
    for module_name, pair in adapters.items():
        match = _SLICE_REGEX.match(module_name)
        if match is not None and "A" in pair:
            slice_widths.setdefault(match.group(1), []).append(
                (int(match.group(2)), pair["A"].shape[1])
            )
    for base_name, widths in slice_widths.items():
        offset = 0
        for index, width in sorted(widths):
            slice_offsets[f"{base_name}.slice.{index}"] = offset
            offset += width

    for module_name, pair in adapters.items():
        if "A" not in pair or "B" not in pair:
            report.unmatched[module_name] = "incomplete lora_A/lora_B pair"
            continue

        lora_a, lora_b = pair["A"].float(), pair["B"].float()
        if not lora_a.any() or not lora_b.any():
            # An all-zero adapter (e.g. a never-routed expert) changes nothing.
            continue

        delta = (lora_b @ lora_a) * scale
        out_features, in_features = delta.shape

        target_name = module_name
        offset = 0
        slice_match = _SLICE_REGEX.match(module_name)
        if slice_match is not None:
            target_name = slice_match.group(1)
            offset = slice_offsets[module_name]

        # 1. An ordinary linear weight.
        def accept_linear(weight: Tensor) -> bool:
            return (
                weight.dim() == 2
                and weight.shape[0] == out_features
                and (
                    weight.shape[1] >= offset + in_features
                    if slice_match is not None
                    else weight.shape[1] == in_features
                )
            )

        name = _find(target_name, weights, accept_linear)
        if name is not None:
            _add_delta(weights[name][:, offset : offset + in_features], delta)
            report.merged_linear += 1
            continue

        # 2. One expert of a fused expert parameter.
        expert_match = _UNFUSED_EXPERT_REGEX.match(target_name)
        if expert_match is not None and slice_match is None:
            fused_name = f"{expert_match.group(1)}.{expert_match.group(3)}"
            expert_index = int(expert_match.group(2))

            def accept_fused(weight: Tensor) -> bool:
                return (
                    weight.dim() == 3
                    and expert_index < weight.shape[0]
                    and tuple(weight.shape[1:])
                    in ((out_features, in_features), (in_features, out_features))
                )

            name = _find(fused_name, weights, accept_fused)
            if name is not None:
                fused = weights[name]
                if out_features != in_features:
                    transposed = tuple(fused.shape[1:]) == (in_features, out_features)
                else:
                    # Square experts: ask the owning module (Transformers'
                    # experts interface records the layout there).
                    owner = model.get_submodule(name.rpartition(".")[0])
                    transposed = bool(getattr(owner, "is_transposed", False))
                _add_delta(fused[expert_index], delta.T if transposed else delta)
                report.merged_fused += 1
                continue

        report.unmatched[module_name] = (
            f"no weight of shape ({out_features}, {in_features}) with a matching name"
        )

    return report


# The safetensors names of the dtypes that restore_checkpoint_dtypes handles.
_SAFETENSORS_FLOAT_DTYPES = {
    "F64": torch.float64,
    "F32": torch.float32,
    "F16": torch.float16,
    "BF16": torch.bfloat16,
}


def checkpoint_safetensors_files(
    model_path: str,
    revision: str | None = None,
) -> list[Path]:
    """
    Returns the safetensors files of the model at model_path: a local folder,
    or a Hugging Face repository in the local cache (from_pretrained has
    already downloaded it, so this never goes online). Returns an empty list
    if there are none.
    """
    folder = Path(model_path).expanduser()

    def locate(filename: str) -> Path | None:
        if folder.is_dir():
            path = folder / filename
            return path if path.is_file() else None
        from huggingface_hub import try_to_load_from_cache

        try:
            cached = try_to_load_from_cache(model_path, filename, revision=revision)
        except Exception:  # Not a repository name either.
            return None
        return Path(cached) if isinstance(cached, str) else None

    index = locate("model.safetensors.index.json")
    if index is None:
        single = locate("model.safetensors")
        return [] if single is None else [single]

    weight_map = json.loads(index.read_text(encoding="utf-8"))["weight_map"]
    files = [locate(name) for name in sorted(set(weight_map.values()))]
    return [file for file in files if file is not None]


def _loaded_tensor_name(
    model: torch.nn.Module,
    name: str,
    tensors: dict[str, Tensor],
) -> str | None:
    """
    Returns the name that Transformers gave the checkpoint tensor called name
    when it loaded model, if it renamed it (text-only Qwen3.5 models, for
    example, drop the language_model prefix), or None.
    """
    conversions = getattr(model, "_weight_conversions", None)
    if not conversions:
        return None

    try:
        # Private Transformers API. If it changes, renamed tensors are only
        # reported as unmatched.
        from transformers.core_model_loading import (
            WeightConverter,
            WeightRenaming,
            rename_source_key,
        )

        loaded_name, converter_pattern = rename_source_key(
            name,
            [c for c in conversions if isinstance(c, WeightRenaming)],
            [c for c in conversions if isinstance(c, WeightConverter)],
            getattr(model, "base_model_prefix", None),
            tensors,
        )
    except Exception:
        return None

    # A tensor that a converter combines with others (such as one expert of a
    # fused MoE weight) has no counterpart of its own.
    if converter_pattern is not None or loaded_name == name:
        return None
    return loaded_name


def restore_checkpoint_dtypes(
    model: torch.nn.Module,
    checkpoint_files: list[Path],
) -> tuple[list[tuple[Tensor, Tensor]], list[str]]:
    """
    Puts back, in model, the dtype of each tensor that the checkpoint stores
    in a wider dtype than most of its tensors.

    Transformers loads every floating-point tensor in one dtype (with
    dtype="auto", the one config.json names), so such tensors, like the
    float32 linear_attn.A_log and linear_attn.norm.weight of the otherwise
    bfloat16 Qwen3.5, would be saved rounded. A tensor that still equals its
    rounded checkpoint value gets the checkpoint value back exactly; one that
    was changed is cast to the checkpoint's dtype. A checkpoint that is wide
    throughout (all float32, loaded in bfloat16 to fit) is left alone: the
    export keeps the dtype it was loaded in, as before.

    Returns the (tensor, previous data) pairs of the tensors that changed, so
    the change can be undone, and the names of the wider checkpoint tensors
    that the model has no tensor for (it dropped them, or Transformers renamed
    them in a way this can't follow). Undoes its changes if it fails.
    """
    from safetensors import safe_open

    # Find the wider tensors from the file headers alone.
    entries: list[tuple[Path, str, torch.dtype]] = []
    elements: collections.Counter[torch.dtype] = collections.Counter()
    for checkpoint_file in checkpoint_files:
        with safe_open(checkpoint_file, framework="pt") as checkpoint:
            for name in checkpoint.keys():
                tensor_slice = checkpoint.get_slice(name)
                dtype = _SAFETENSORS_FLOAT_DTYPES.get(tensor_slice.get_dtype())
                if dtype is not None:
                    entries.append((checkpoint_file, name, dtype))
                    elements[dtype] += math.prod(tensor_slice.get_shape())

    if not elements:
        return [], []
    main_dtype = elements.most_common(1)[0][0]
    wider: dict[Path, list[tuple[str, torch.dtype]]] = {}
    for checkpoint_file, name, dtype in entries:
        if dtype.itemsize > main_dtype.itemsize:
            wider.setdefault(checkpoint_file, []).append((name, dtype))

    tensors = model.state_dict(keep_vars=True)
    previous: list[tuple[Tensor, Tensor]] = []
    unmatched: list[str] = []

    try:
        for checkpoint_file, names in wider.items():
            with safe_open(checkpoint_file, framework="pt") as checkpoint:
                for name, dtype in names:
                    tensor = tensors.get(name)
                    if tensor is None:
                        loaded_name = _loaded_tensor_name(model, name, tensors)
                        if loaded_name is not None:
                            tensor = tensors.get(loaded_name)
                    if tensor is None:
                        unmatched.append(name)
                        continue

                    # Tensors that accelerate offloads are on the meta device
                    # and can't be changed here.
                    if (
                        not tensor.is_floating_point()
                        or tensor.device.type == "meta"
                        or dtype.itemsize <= tensor.dtype.itemsize
                    ):
                        continue

                    original = checkpoint.get_tensor(name)
                    if original.shape != tensor.shape:
                        continue

                    data = tensor.data
                    if torch.equal(data.cpu(), original.to(data.dtype)):
                        restored = original
                    else:
                        restored = data.to(dtype)
                    tensor.data = restored.to(data.device)
                    previous.append((tensor, data))
    except BaseException:
        undo_checkpoint_dtypes(previous)
        raise

    return previous, unmatched


def undo_checkpoint_dtypes(previous: list[tuple[Tensor, Tensor]]) -> None:
    """Undoes what restore_checkpoint_dtypes changed."""
    for tensor, data in reversed(previous):
        tensor.data = data
