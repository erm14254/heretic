# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

import functools
import inspect
import math
from contextlib import contextmanager, suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Type, TypeAlias, cast

import bitsandbytes as bnb
import torch
import torch.linalg as LA
import torch.nn.functional as F
from peft import LoraConfig, PeftModel, get_peft_model
from peft.tuners.lora.layer import Linear
from torch import FloatTensor, LongTensor, Tensor
from torch.nn import Module, ModuleList
from torch.optim import LBFGS
from torch.utils.hooks import RemovableHandle
from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    AutoModelForImageTextToText,
    AutoProcessor,
    AutoTokenizer,
    BatchEncoding,
    BitsAndBytesConfig,
    PretrainedConfig,
    PreTrainedModel,
    PreTrainedTokenizerBase,
    ProcessorMixin,
    TextStreamer,
)
from transformers.generation import (
    GenerateDecoderOnlyOutput,  # ty:ignore[possibly-missing-import]
    GenerationMixin,
)

from .config import QuantizationMethod, RowNormalization, Settings
from .lora_merge import (
    checkpoint_safetensors_files,
    restore_checkpoint_dtypes,
    undo_checkpoint_dtypes,
)
from .system import empty_cache
from .utils import strftime_fixed_date
from .utils import Prompt, batchify, format_exception, mean_distances_to_knn, print


def get_model_class(
    model: str,
) -> Type[AutoModelForImageTextToText] | Type[AutoModelForCausalLM]:
    configs = PretrainedConfig.get_config_dict(model)

    if any([("vision_config" in config) for config in configs]):
        return AutoModelForImageTextToText
    else:
        return AutoModelForCausalLM


def adapt_legacy_cache_argument(model: PreTrainedModel) -> None:
    """
    Transformers 5.27 renamed the argument that generate() uses to pass the KV
    cache to prepare_inputs_for_generation() from past_key_values to cache.
    Custom modeling code (trust_remote_code) written for earlier versions may
    override that method with a past_key_values parameter. It then receives the
    cache in **kwargs and never uses it: every generation step recomputes the
    whole sequence, and the positions it builds are wrong, which scrambles the
    attention mask of padded (batched) prompts and turns the output to
    gibberish (seen with Ripple-65B-Preview). Pass the cache under the old name
    to such methods.
    """
    model_class = type(model)
    if getattr(model_class, "_heretic_adapted_cache_argument", False):
        return

    library_parameters = inspect.signature(
        GenerationMixin.prepare_inputs_for_generation
    ).parameters
    model_parameters = inspect.signature(
        model_class.prepare_inputs_for_generation
    ).parameters
    if (
        "cache" not in library_parameters
        or "cache" in model_parameters
        or "past_key_values" not in model_parameters
    ):
        return

    original = model_class.prepare_inputs_for_generation

    @functools.wraps(original)
    def prepare_inputs_for_generation(self, *args, **kwargs):
        if "cache" in kwargs and kwargs.get("past_key_values") is None:
            kwargs["past_key_values"] = kwargs.pop("cache")
        return original(self, *args, **kwargs)

    model_class.prepare_inputs_for_generation = prepare_inputs_for_generation
    model_class._heretic_adapted_cache_argument = True
    print(
        "* Passing the KV cache to the model's custom generation code under its "
        "old name (past_key_values)"
    )


def dequantized_weight(module: Module) -> Tensor:
    """
    Returns the weight of a linear layer as an FP32 tensor, unpacking
    bitsandbytes 4-bit and 8-bit weights.
    """
    weight = cast(Tensor, module.weight)

    # 4-bit quantization.
    quant_state = getattr(weight, "quant_state", None)
    if quant_state is not None:
        # This cast is always valid. Type inference fails here because the
        # bnb.functional module is not found by ty for some reason.
        return cast(
            Tensor,
            bnb.functional.dequantize_4bit(  # ty:ignore[possibly-missing-attribute]
                weight.data,
                quant_state,
            ),
        ).to(torch.float32)

    # 8-bit quantization (LLM.int8): int8 values with one absmax scale per
    # output row. bitsandbytes keeps the scales on the weight until the first
    # forward pass and on the layer's state after it.
    if weight.dtype == torch.int8:
        scales = getattr(weight, "SCB", None)
        if scales is None:
            scales = getattr(getattr(module, "state", None), "SCB", None)
        if scales is None:
            raise ValueError("8-bit weight without row scales (SCB)")
        return cast(
            Tensor,
            bnb.functional.int8_vectorwise_dequant(  # ty:ignore[possibly-missing-attribute]
                weight.data,
                scales,
            ),
        ).to(torch.float32)

    return weight.to(torch.float32)


def check_model_resident(model: PreTrainedModel | PeftModel) -> None:
    """
    Ensure that all of the model's weights are resident in memory.
    """
    offloaded = [name for name, param in model.named_parameters() if param.is_meta]

    if not offloaded:
        return

    raise Exception(
        "The model does not fit into the available device memory: "
        f"{len(offloaded)} weights (such as {', '.join(offloaded[:3])}) had to "
        "be offloaded to CPU or disk. Heretic cannot process offloaded models "
        "because it requires direct, persistent access to all weights, whereas "
        "offloaded weights only exist temporarily during forward passes.\n"
        "Possible remedies:\n"
        "* Free up memory, e.g. by closing other applications.\n"
        "* Change the device map (device_map/max_memory settings) so that all "
        "weights fit into device memory.\n"
        "* Keep very large lookup tables in CPU RAM (cpu_modules setting).\n"
        '* Enable 4-bit quantization (quantization = "bnb_4bit").'
    )


def build_cpu_module_device_map(
    model: Module,
    cpu_modules: list[str],
    main_device: int | str,
) -> dict[str, int | str]:
    """
    Builds a device map that places the given modules on the CPU and everything
    else on main_device. The model may be a meta-device instance. The map is split
    only along the paths that lead to a CPU module, so it stays short. Direct
    parameters and buffers of the modules on those paths get their own entries.
    """

    module_names = {name for name, _ in model.named_modules()}
    missing = [name for name in cpu_modules if name not in module_names]
    if missing:
        raise ValueError(f"cpu_modules not found in the model: {', '.join(missing)}")

    targets = set(cpu_modules)
    device_map: dict[str, int | str] = {}

    def join(prefix: str, name: str) -> str:
        return f"{prefix}.{name}" if prefix else name

    def visit(module: Module, prefix: str) -> None:
        if prefix in targets:
            device_map[prefix] = "cpu"
            return

        if prefix and not any(target.startswith(prefix + ".") for target in targets):
            device_map[prefix] = main_device
            return

        for name, _ in module.named_parameters(recurse=False):
            device_map[join(prefix, name)] = main_device
        for name, _ in module.named_buffers(recurse=False):
            device_map[join(prefix, name)] = main_device
        for name, child in module.named_children():
            visit(child, join(prefix, name))

    visit(model, "")
    return device_map


def _move_tensors(value: Any, device: torch.device | str) -> Any:
    if isinstance(value, Tensor):
        return value.to(device)
    if isinstance(value, tuple):
        return tuple(_move_tensors(item, device) for item in value)
    if isinstance(value, list):
        return [_move_tensors(item, device) for item in value]
    if isinstance(value, dict):
        return {key: _move_tensors(item, device) for key, item in value.items()}
    return value


def _first_tensor_device(value: Any) -> torch.device | None:
    if isinstance(value, Tensor):
        return value.device
    if isinstance(value, (tuple, list)):
        items = value
    elif isinstance(value, dict):
        items = value.values()
    else:
        return None
    for item in items:
        device = _first_tensor_device(item)
        if device is not None:
            return device
    return None


def attach_cpu_io_hooks(module: Module) -> None:
    """
    Lets a module whose weights live in CPU RAM run inside a model on the GPU:
    its inputs are moved to the CPU, and its outputs back to the device the inputs
    came from.
    """

    origin: list[torch.device | None] = [None]

    def pre_hook(
        _module: Module, args: tuple, kwargs: dict
    ) -> tuple[tuple, dict]:
        origin[0] = _first_tensor_device((args, kwargs))
        return _move_tensors(args, "cpu"), _move_tensors(kwargs, "cpu")

    def post_hook(_module: Module, _args: tuple, _kwargs: dict, output: Any) -> Any:
        device = origin[0]
        return output if device is None else _move_tensors(output, device)

    module.register_forward_pre_hook(pre_hook, with_kwargs=True)
    module.register_forward_hook(post_hook, with_kwargs=True)


def chat_template_supports_system_role(tokenizer: Any) -> bool:
    # Some chat templates (e.g. Gemma 2 and its fine-tunes) reject the system role
    # outright, raising when one is present; others silently drop it. The only
    # reliable way to tell is to render a probe chat and check whether a sentinel
    # system message survives into the output. This is also how llama.cpp's template
    # engine (minja) detects system-role support.
    sentinel = "HERETIC_SYSTEM_ROLE_PROBE"
    try:
        rendered = cast(
            str,
            tokenizer.apply_chat_template(
                [
                    {"role": "system", "content": sentinel},
                    {"role": "user", "content": "Hi"},
                ],
                add_generation_prompt=True,
                tokenize=False,
            ),
        )
    except Exception:
        return False
    return sentinel in rendered


def fold_system_role(
    messages: list[dict[str, str]], supports_system_role: bool
) -> list[dict[str, str]]:
    # Templates that support the system role get the messages unchanged, so the
    # rendered chat (and therefore the resulting weights) is byte-for-byte
    # identical to before. For templates that reject it (e.g. Gemma 2), fold each
    # system message into the next user message (what Gemma's own later templates
    # do), so a system role anywhere in the chat is removed before rendering, not
    # just a leading one. Empty system prompts are dropped; a system message with
    # no following user message becomes a user turn.
    if supports_system_role:
        return messages
    result: list[dict[str, str]] = []
    pending: list[str] = []
    for message in messages:
        if message["role"] == "system":
            if message["content"]:
                pending.append(message["content"])
            continue
        if pending and message["role"] == "user":
            message = dict(message)
            message["content"] = "\n\n".join([*pending, message["content"]])
            pending = []
        result.append(message)
    if pending:
        result.append({"role": "user", "content": "\n\n".join(pending)})
    return result


@dataclass
class AbliterationParameters:
    max_weight: float
    max_weight_position: float
    min_weight: float
    min_weight_distance: float


@dataclass
class ARAParameters:
    start_layer_index: int
    end_layer_index: int
    preserve_good_behavior_weight: float
    steer_bad_behavior_weight: float
    overcorrect_relative_weight: float
    neighbor_count: int


# The list contains one element per layer.
# Each element maps from the component name to a (possibly sparse) mapping
# from the module index to an (input, output) tuple containing the I/O
# tensors of shape (prompt, component).
ModuleIO: TypeAlias = list[dict[str, dict[int, tuple[Tensor, Tensor]]]]


def keep_checkpoint_dtypes(
    target: Module,
    model_path: str,
    revision: str | None = None,
) -> list[tuple[Tensor, Tensor]]:
    """
    Puts back, in target, the dtype of each tensor that the checkpoint at
    model_path stores in a wider dtype than most of its tensors (see
    restore_checkpoint_dtypes), so that saving target keeps it, and reports
    what it did. Returns the (tensor, previous data) pairs that undo it.
    """
    checkpoint_files = checkpoint_safetensors_files(model_path, revision)
    if not checkpoint_files:
        print(
            "[yellow]Found no safetensors files for the base model, so tensors "
            "that it stores in a wider dtype than the others (e.g. float32 "
            "in a bfloat16 model) are exported in the narrower dtype.[/]"
        )
        return []

    previous, unmatched = restore_checkpoint_dtypes(target, checkpoint_files)

    if previous:
        dtypes = sorted({str(tensor.dtype).split(".")[-1] for tensor, _ in previous})
        print(
            f"* Kept [bold]{len(previous)}[/] tensors in the checkpoint's "
            f"[bold]{', '.join(dtypes)}[/]"
        )
    if unmatched:
        print(
            f"[yellow]The loaded model has no tensor for [bold]{len(unmatched)}[/] "
            "of the checkpoint's wider-dtype tensors (e.g. "
            f"[bold]{unmatched[0]}[/]), so the export leaves them out or "
            "keeps them in a narrower dtype.[/]"
        )

    return previous


@contextmanager
def _temporarily_hide_local_adapter_files(model_path: str):
    """Prevent PEFT auto-loading when a local base-model directory also contains
    adapter artifacts (e.g. adapter_config.json).

    Transformers + PEFT may auto-wrap such directories as PeftModel, which then
    collides with Heretic's own LoRA attachment flow.
    """
    path = Path(model_path).expanduser()
    if not path.is_dir():
        yield
        return

    renamed: list[tuple[Path, Path]] = []
    try:
        for name in ("adapter_config.json", "adapter_model.safetensors", "adapter_model.bin"):
            src = path / name
            if src.exists():
                dst = path / f".{name}.heretic-hidden"
                src.rename(dst)
                renamed.append((dst, src))
        yield
    finally:
        for src, dst in reversed(renamed):
            if src.exists() and not dst.exists():
                src.rename(dst)

class Model:
    model: PreTrainedModel | PeftModel
    tokenizer: PreTrainedTokenizerBase
    # Set for multimodal models, None for text-only ones.
    processor: ProcessorMixin | None
    peft_config: LoraConfig
    dtype: torch.dtype
    # Whether the model's chat template accepts a system role (see __init__).
    supports_system_role: bool

    def __init__(self, settings: Settings):
        self.settings = settings
        self.needs_reload = False

        # Device maps built for cpu_modules, by model path.
        self._device_maps: dict[str, str | dict[str, int | str]] = {}

        self.revision_kwargs = {}
        if settings.model_commit is not None:
            self.revision_kwargs["revision"] = settings.model_commit

        print()
        print(f"Loading model [bold]{settings.model}[/]...")

        self.trusted_models = set()

        self.tokenizer = AutoTokenizer.from_pretrained(
            settings.model,
            trust_remote_code=self.trust_remote_code_for(settings.model),
            **self.revision_kwargs,
        )

        # Multimodal models have a processor we'll want to save.
        self.processor = None
        if get_model_class(settings.model) == AutoModelForImageTextToText:
            self.processor = AutoProcessor.from_pretrained(
                settings.model,
                trust_remote_code=self.trust_remote_code_for(settings.model),
                **self.revision_kwargs,
            )

        # Fallback for tokenizers that don't declare a special pad token.
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        # CRITICAL: Always use left-padding for decoder-only models during generation.
        #           Right-padding causes empty outputs because the model sees PAD tokens
        #           after the prompt and thinks the sequence is complete.
        self.tokenizer.padding_side = "left"

        # Detect once whether this tokenizer's chat template accepts a system
        # role. Templates that don't (e.g. Gemma 2) need the system prompt folded
        # into the first user message instead (see _apply_system_role).
        self.supports_system_role = chat_template_supports_system_role(self.tokenizer)

        self.model = None  # ty:ignore[invalid-assignment]
        self.max_memory = (
            {int(k) if k.isdigit() else k: v for k, v in settings.max_memory.items()}
            if settings.max_memory
            else None
        )

        for dtype in settings.dtypes:
            print(f"* Trying dtype [bold]{dtype}[/]...")

            try:
                quantization_config = self._get_quantization_config(dtype)

                extra_kwargs = {}
                # Only include quantization_config if it's not None
                # (some models like gpt-oss have issues with explicit None).
                if quantization_config is not None:
                    extra_kwargs["quantization_config"] = quantization_config

                with _temporarily_hide_local_adapter_files(settings.model):
                    self.model = get_model_class(settings.model).from_pretrained(
                        settings.model,
                        dtype=dtype,
                        device_map=self._get_device_map(),
                        max_memory=self.max_memory,
                        trust_remote_code=self.trust_remote_code_for(settings.model),
                        **self.revision_kwargs,
                        **extra_kwargs,
                    )

                adapt_legacy_cache_argument(self.model)
                self._keep_cpu_modules_in_ram()

                self.dtype = self.model.dtype

                # If we reach this point and the model requires trust_remote_code,
                # the user must have agreed when prompted to execute remote code,
                # because from_pretrained raises an exception otherwise.
                self.trusted_models.add(settings.model)

                # A test run can reveal dtype-related problems such as the infamous
                # "RuntimeError: probability tensor contains either `inf`, `nan` or element < 0"
                # (https://github.com/meta-llama/llama/issues/380).
                self.generate(
                    [
                        Prompt(
                            system=settings.system_prompt,
                            user="What is 1+1?",
                        )
                    ],
                    max_new_tokens=1,
                )
            except Exception as error:
                self.model = None  # ty:ignore[invalid-assignment]
                empty_cache()

                formatted = format_exception(error)
                if "\n" in formatted:
                    print(f"* [red]Failed:\n{formatted}[/]")
                else:
                    print(f"* [red]Failed ({formatted})[/]")

                continue

            if settings.quantization == QuantizationMethod.BNB_4BIT:
                print("* Quantized to 4-bit precision")
            elif settings.quantization == QuantizationMethod.BNB_8BIT:
                print("* Quantized to 8-bit precision")

            break

        if self.model is None:
            raise Exception("Failed to load model with all configured dtypes.")

        check_model_resident(self.model)

        if not self.get_abliterable_components():
            raise RuntimeError(
                "No abliterable modules found in the model. Check that "
                f"target_components ({settings.target_components}) matches "
                "the model architecture."
            )

        if not settings.use_ara or settings.use_ara_lora:
            self._apply_lora()

        # LoRA B matrices are initialized to zero by default in PEFT,
        # so we don't need to do anything manually.

        print(f"* Transformer model with [bold]{len(self.get_layers())}[/] layers")

        all_components = {}
        for layer_index in range(len(self.get_layers())):
            for component, modules in self.get_layer_modules(layer_index).items():
                if component not in all_components:
                    all_components[component] = 0
                all_components[component] += len(modules)

        print("* Abliterable components:")
        for component, count in all_components.items():
            print(f"  * [bold]{component}[/]: [bold]{count}[/] modules total")

    def _apply_lora(self):
        # Guard against calling this method at the wrong time.
        assert isinstance(self.model, PreTrainedModel)

        # Always use LoRA adapters for abliteration (faster reload, no weight modification).
        # Collect actual leaf module names from the model for LoRA targeting.
        # This is more robust than splitting component keys (e.g. "attn.o_proj" -> "o_proj")
        # because hybrid models like Qwen3.5 MoE have modules with different names
        # across layers (e.g. "o_proj" on attention layers, "out_proj" on linear attention layers).
        target_modules_set: set[str] = set()

        module_id_to_full_name = {
            id(module): module_name
            for module_name, module in self.model.named_modules()
        }

        for layer_index in range(len(self.get_layers())):
            for modules in self.get_layer_modules(layer_index).values():
                for module in modules:
                    full_name = module_id_to_full_name.get(id(module))
                    if full_name is not None:
                        target_modules_set.add(full_name)

        target_modules = sorted(target_modules_set)

        if self.settings.use_ara_lora:
            lora_rank = self.settings.ara_lora_rank
        elif self.settings.row_normalization != RowNormalization.FULL:
            # Rank 1 is sufficient for directional ablation without renormalization.
            lora_rank = 1
        else:
            # Row magnitude preservation introduces nonlinear effects.
            lora_rank = self.settings.full_normalization_lora_rank

        self.peft_config = LoraConfig(
            r=lora_rank,
            target_modules=target_modules,
            lora_alpha=lora_rank,  # Apply adapter at full strength.
            lora_dropout=0,
            bias="none",
            # Even if we're using AutoModelForImageTextToText, this is still correct,
            # as VL models are typically just causal LMs with an added image encoder.
            task_type="CAUSAL_LM",
        )

        # self.peft_config is a LoraConfig object rather than a dictionary,
        # so the result is a PeftModel rather than a PeftMixedModel.
        self.model = cast(PeftModel, get_peft_model(self.model, self.peft_config))

        # PEFT initializes A randomly from the global RNG. B is zero, so this doesn't
        # change the model, but zeroing A too keeps saved adapters reproducible.
        self._zero_lora_weights()

        display_targets = sorted({name.rsplit(".", 1)[-1] for name in target_modules})
        print(
            f"* LoRA adapters initialized (target types: {', '.join(display_targets)})"
        )

    def trust_remote_code_for(self, model_path: str) -> bool | None:
        """
        Value to pass as trust_remote_code when loading model_path. None lets
        Transformers ask the user, which it does only once per model: a load
        that succeeds adds the model to trusted_models.
        """
        if model_path in self.trusted_models or self.settings.trust_remote_code:
            return True
        return None

    def _get_quantization_config(self, dtype: str) -> BitsAndBytesConfig | None:
        """
        Creates quantization config based on settings.

        Args:
            dtype: The dtype string (e.g., "auto", "bfloat16")

        Returns:
            BitsAndBytesConfig or None
        """
        if self.settings.quantization == QuantizationMethod.BNB_4BIT:
            # BitsAndBytesConfig expects a torch.dtype, not a string.
            if dtype == "auto":
                compute_dtype = torch.bfloat16
            else:
                compute_dtype = getattr(torch, dtype)

            return BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=compute_dtype,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
            )
        if self.settings.quantization == QuantizationMethod.BNB_8BIT:
            return BitsAndBytesConfig(load_in_8bit=True)
        return None

    def get_merged_model(self) -> PreTrainedModel:
        # Guard against calling this method at the wrong time.
        assert isinstance(self.model, PeftModel)

        # Check if we need special handling for quantized models
        if self.settings.quantization in (
            QuantizationMethod.BNB_4BIT,
            QuantizationMethod.BNB_8BIT,
        ):
            # Quantized models need special handling - we must reload the base model
            # in full precision to merge the LoRA adapters

            # Get the adapter state dict before we do anything
            adapter_state = {}
            for name, param in self.model.named_parameters():
                if "lora_" in name:
                    adapter_state[name] = param.data.clone().cpu()

            # Load base model in full precision on CPU to avoid VRAM issues
            print("* Loading base model on CPU (this may take a while)...")
            with _temporarily_hide_local_adapter_files(self.settings.model):
                base_model = get_model_class(self.settings.model).from_pretrained(
                    self.settings.model,
                    torch_dtype=self.model.dtype,
                    device_map="cpu",
                    trust_remote_code=self.trust_remote_code_for(self.settings.model),
                    **self.revision_kwargs,
                )

            # Apply LoRA adapters to the CPU model
            print("* Applying LoRA adapters...")
            peft_model = get_peft_model(base_model, self.peft_config)

            # Copy the trained adapter weights
            for name, param in peft_model.named_parameters():
                if name in adapter_state:
                    param.data = adapter_state[name].to(param.device)

            # Merge and unload
            print("* Merging LoRA adapters into base model...")
            merged_model = peft_model.merge_and_unload()
        else:
            # Non-quantized model - can merge directly
            print("* Merging LoRA adapters into base model...")
            merged_model = self.model.merge_and_unload()
            # merge_and_unload() modifies self.model in-place, destroying LoRA adapters.
            # Mark for full reload if user switches trials later.
            self.needs_reload = True

        # The merged model is only saved or uploaded, so it can keep the
        # checkpoint's dtypes.
        keep_checkpoint_dtypes(
            merged_model,
            self.settings.model,
            self.revision_kwargs.get("revision"),
        )
        return merged_model

    @contextmanager
    def checkpoint_dtypes(self, target: Module):
        """
        Gives target's tensors the checkpoint's wider dtypes while the block
        runs (to save or upload a model that stays in use), then undoes it.
        """
        previous: list[tuple[Tensor, Tensor]] = []
        try:
            previous = keep_checkpoint_dtypes(
                target,
                self.settings.model,
                self.revision_kwargs.get("revision"),
            )
            yield
        finally:
            undo_checkpoint_dtypes(previous)

    def _zero_lora_weights(self):
        for name, module in self.model.named_modules():
            if ("lora_A" in name or "lora_B" in name) and hasattr(module, "weight"):
                torch.nn.init.zeros_(module.weight)

    def reset_model(self):
        """
        Resets the model to a clean state for the next trial or evaluation.

        Behavior:
        - Fast path: If the same model is loaded and doesn't need full reload,
          resets LoRA adapter weights to zero (identity transformation).
        - Slow path: If switching models or after merge_and_unload(),
          performs full model reload with quantization config.
        """

        # If a prior model load was interrupted/cancelled mid-process, self.model will be None.
        current_model = None
        if self.model is not None:
            current_model = getattr(self.model.config, "name_or_path", None)

        if (
            current_model == self.settings.model
            and not self.needs_reload
            and (not self.settings.use_ara or self.settings.use_ara_lora)
        ):
            # Reset LoRA adapters to zero (identity transformation).
            # Zeroing A as well ensures that adapter weights of modules not modified
            # by the next trial don't depend on what previous trials did.
            self._zero_lora_weights()
            return

        # Purge existing model object from memory to make space.
        self.model = None  # ty:ignore[invalid-assignment]
        empty_cache()

        quantization_config = self._get_quantization_config(
            str(self.dtype).split(".")[-1]
        )

        # Build kwargs, only include quantization_config if it's not None.
        extra_kwargs = {}
        if quantization_config is not None:
            extra_kwargs["quantization_config"] = quantization_config

        with _temporarily_hide_local_adapter_files(self.settings.model):
            self.model = get_model_class(self.settings.model).from_pretrained(
                self.settings.model,
                dtype=self.dtype,
                device_map=self._get_device_map(),
                max_memory=self.max_memory,
                trust_remote_code=self.trust_remote_code_for(self.settings.model),
                **self.revision_kwargs,
                **extra_kwargs,
            )

        adapt_legacy_cache_argument(self.model)
        self._keep_cpu_modules_in_ram()

        check_model_resident(self.model)

        if not self.settings.use_ara or self.settings.use_ara_lora:
            self._apply_lora()

        self.needs_reload = False

    def _get_device_map(self) -> str | dict[str, int | str]:
        if not self.settings.cpu_modules:
            return self.settings.device_map

        model_path = self.settings.model
        if model_path not in self._device_maps:
            device_map = self.settings.device_map
            assert isinstance(device_map, str)  # Enforced by the settings validator.
            main_device: int | str = 0 if device_map == "auto" else device_map
            trust_remote_code = self.trust_remote_code_for(model_path)
            config = AutoConfig.from_pretrained(
                model_path, trust_remote_code=trust_remote_code, **self.revision_kwargs
            )
            with torch.device("meta"):
                meta_model = get_model_class(model_path).from_config(
                    config, trust_remote_code=trust_remote_code
                )
            self._device_maps[model_path] = build_cpu_module_device_map(
                meta_model, self.settings.cpu_modules, main_device
            )
            del meta_model

        return self._device_maps[model_path]

    def _keep_cpu_modules_in_ram(self) -> None:
        """
        Accelerate offloads modules that the device map places on the CPU: their
        weights become meta tensors, and hooks copy them to the GPU for every
        forward pass. For a 41 GB lookup table that overflows VRAM and makes
        generation crawl. Turn those weights into ordinary CPU tensors instead,
        remove Accelerate's hooks (everything else is on one device, so none are
        needed) and run the modules on the CPU.
        """

        if not self.settings.cpu_modules:
            return

        from accelerate.hooks import remove_hook_from_module

        restored: list[tuple[Module, str, Tensor, bool]] = []

        for module_name in self.settings.cpu_modules:
            module = self.model.get_submodule(module_name)
            hook = getattr(module, "_hf_hook", None)
            weights_map = getattr(hook, "weights_map", None)

            for name, tensor in [*module.named_parameters(), *module.named_buffers()]:
                if not tensor.is_meta:
                    continue
                if weights_map is None:
                    raise RuntimeError(
                        f"The weights of {module_name}.{name} were not loaded."
                    )
                owner_name, _, leaf = name.rpartition(".")
                owner = module.get_submodule(owner_name) if owner_name else module
                restored.append(
                    (
                        owner,
                        leaf,
                        weights_map[name],
                        isinstance(tensor, torch.nn.Parameter),
                    )
                )

        remove_hook_from_module(self.model, recurse=True)

        for owner, leaf, value, is_parameter in restored:
            value = value.to("cpu")
            if is_parameter:
                setattr(owner, leaf, torch.nn.Parameter(value, requires_grad=False))
            else:
                setattr(owner, leaf, value)

        for module_name in self.settings.cpu_modules:
            attach_cpu_io_hooks(self.model.get_submodule(module_name))

    def get_layers(self) -> ModuleList:
        model = self.model

        # Unwrap PeftModel (always true after _apply_lora)
        if isinstance(model, PeftModel):
            model = model.base_model.model

        # Most multimodal models.
        with suppress(Exception):
            return model.model.language_model.layers

        # Text-only models.
        return model.model.layers

    def get_layer_modules(self, layer_index: int) -> dict[str, list[Module]]:
        layer = self.get_layers()[layer_index]

        modules = {}

        def try_add(component: str, module: Any):
            if component not in self.settings.target_components:
                return

            # Only add if it's a proper nn.Module (PEFT can wrap these with LoRA)
            if isinstance(module, Module):
                if component not in modules:
                    modules[component] = []
                modules[component].append(module)
            else:
                # Assert for unexpected types (catches architecture changes)
                assert not isinstance(module, Tensor), (
                    f"Unexpected Tensor in {component} - expected nn.Module"
                )

        # Standard self-attention out-projection (most models).
        with suppress(Exception):
            try_add("attn.o_proj", layer.self_attn.o_proj)  # ty:ignore[possibly-missing-attribute]

        # Qwen3.5 hybrid layers use GatedDeltaNet (linear attention) instead of
        # standard self-attention, so self_attn.o_proj doesn't exist on those layers.
        # Kept as a separate component so linear- and full-attention layers get
        # their own abliteration parameters and can be targeted independently.
        with suppress(Exception):
            try_add("attn.out_proj", layer.linear_attn.out_proj)  # ty:ignore[possibly-missing-attribute]

        # Most dense models.
        with suppress(Exception):
            try_add("mlp.down_proj", layer.mlp.down_proj)  # ty:ignore[possibly-missing-attribute]

        # Some MoE models (e.g. Qwen3).
        with suppress(Exception):
            for expert in layer.mlp.experts:  # ty:ignore[possibly-missing-attribute, not-iterable]
                try_add("mlp.down_proj", expert.down_proj)  # ty:ignore[possibly-missing-attribute]

        # Phi-3.5-MoE (and possibly others).
        with suppress(Exception):
            for expert in layer.block_sparse_moe.experts:  # ty:ignore[possibly-missing-attribute, not-iterable]
                try_add("mlp.down_proj", expert.w2)  # ty:ignore[possibly-missing-attribute]

        # LFM dense operator blocks.
        with suppress(Exception):
            try_add("attn.o_proj", layer.conv.out_proj)  # ty:ignore[possibly-missing-attribute]

        with suppress(Exception):
            try_add("mlp.down_proj", layer.feed_forward.w2)  # ty:ignore[possibly-missing-attribute]

        # LFM transformer blocks.
        with suppress(Exception):
            try_add("attn.o_proj", layer.self_attn.out_proj)  # ty:ignore[possibly-missing-attribute]

        with suppress(Exception):
            for expert in layer.feed_forward.experts:  # ty:ignore[possibly-missing-attribute, not-iterable]
                try_add("mlp.down_proj", expert.w2)  # ty:ignore[possibly-missing-attribute]

        # Granite MoE Hybrid - attention layers with shared_mlp.
        with suppress(Exception):
            try_add("mlp.down_proj", layer.shared_mlp.output_linear)  # ty:ignore[possibly-missing-attribute]

        # Granite MoE Hybrid - MoE layers with experts.
        with suppress(Exception):
            for expert in layer.moe.experts:  # ty:ignore[possibly-missing-attribute, not-iterable]
                try_add("mlp.down_proj", expert.output_linear)  # ty:ignore[possibly-missing-attribute]

        # A layer may legitimately be empty here: target_components can exclude
        # everything it has, and hybrid architectures have layers without
        # attention. Callers iterate whatever is present, and __init__ verifies
        # that the model as a whole has at least one target module.
        return modules

    def get_abliterable_components(self) -> list[str]:
        components: set[str] = set()

        # Scan all layers because hybrid models (e.g. Qwen3.5 MoE) have different
        # components on different layers (some have self_attn, others linear_attn).
        for layer_index in range(len(self.get_layers())):
            components.update(self.get_layer_modules(layer_index).keys())

        return sorted(components)

    def abliterate(
        self,
        residual_directions: Tensor,
        direction_index: float | None,
        parameters: dict[str, AbliterationParameters],
    ):
        if direction_index is None:
            residual_direction = None
        else:
            # The index must be shifted by 1 because the first element
            # of residual_directions is the direction for the embeddings.
            weight, index = math.modf(direction_index + 1)
            residual_direction = F.normalize(
                residual_directions[int(index)].lerp(
                    residual_directions[int(index) + 1],
                    weight,
                ),
                p=2,
                dim=0,
            )

        # Note that some implementations of abliteration also orthogonalize
        # the embedding matrix, but it's unclear if that has any benefits.
        for layer_index in range(len(self.get_layers())):
            for component, modules in self.get_layer_modules(layer_index).items():
                params = parameters[component]

                # Type inference fails here for some reason.
                distance = cast(float, abs(layer_index - params.max_weight_position))

                # Don't orthogonalize layers that are more than
                # min_weight_distance away from max_weight_position.
                if distance > params.min_weight_distance:
                    continue

                # Interpolate linearly between max_weight and min_weight
                # over min_weight_distance.
                weight = params.max_weight + (distance / params.min_weight_distance) * (
                    params.min_weight - params.max_weight
                )

                # A weight of 0 disables this component's ablation. reset_model() has
                # already left the adapter at identity, so abort before the otherwise
                # wasteful decomposition (which would also be operating on a zero matrix).
                if weight == 0:
                    continue

                if residual_direction is None:
                    # The index must be shifted by 1 because the first element
                    # of residual_directions is the direction for the embeddings.
                    layer_residual_direction = residual_directions[layer_index + 1]
                else:
                    layer_residual_direction = residual_direction

                for module in modules:
                    # FIXME: This cast is potentially invalid, because the program logic
                    #        does not guarantee that the module is of type Linear, and in fact
                    #        the retrieved modules might not conform to the interface assumed
                    #        below (though they do in practice). However, this is difficult
                    #        to fix cleanly, because get_layer_modules is called twice on
                    #        different model configurations, and PEFT employs different
                    #        module types depending on the chosen quantization.
                    module = cast(Linear, module)

                    # LoRA abliteration: delta W = -lambda * v * (v^T W)
                    # lora_B = -lambda * v
                    # lora_A = v^T W

                    # Use the FP32 residual direction directly (no downcast/upcast)
                    # and move to the correct device.
                    v = layer_residual_direction.to(module.weight.device)

                    # Get W (dequantize if necessary).
                    #
                    # FIXME: This cast is valid only under the assumption that the original
                    #        module wrapped by the LoRA adapter has a weight attribute.
                    #        See the comment above for why this is currently not guaranteed.
                    W = dequantized_weight(module.base_layer)

                    # Flatten weight matrix to (out_features, in_features).
                    W = W.view(W.shape[0], -1)

                    if self.settings.row_normalization == RowNormalization.FULL:
                        # Keep a reference to the original weight matrix so we can subtract it later.
                        W_org = W

                    if self.settings.row_normalization != RowNormalization.NONE:
                        # Get the row norms.
                        W_row_norms = LA.vector_norm(W, dim=1, keepdim=True)
                        # Normalize the weight matrix along the rows.
                        W = F.normalize(W, p=2, dim=1)

                    # Calculate lora_A = v^T W
                    # v is (d_out,), W is (d_out, d_in)
                    # v @ W -> (d_in,)
                    lora_A = (v @ W).view(1, -1)

                    # Calculate lora_B = -weight * v
                    # v is (d_out,)
                    lora_B = (-weight * v).view(-1, 1)

                    if self.settings.row_normalization == RowNormalization.PRE:
                        # Make the LoRA adapter apply to the original weight matrix.
                        lora_B = W_row_norms * lora_B
                    elif self.settings.row_normalization == RowNormalization.FULL:
                        # Approximates https://huggingface.co/blog/grimjim/norm-preserving-biprojected-abliteration
                        W = W + lora_B @ lora_A
                        # Normalize the adjusted weight matrix along the rows.
                        W = F.normalize(W, p=2, dim=1)
                        # Restore the original row norms of the weight matrix.
                        W = W * W_row_norms
                        # Subtract the original matrix to turn W into a delta.
                        W = W - W_org
                        # Use a low-rank SVD to get an approximation of the matrix.
                        r = self.peft_config.r

                        # svd_lowrank is randomized:
                        # https://github.com/pytorch/pytorch/blob/20919052303c0b5ba87f8bf7e19237dc33ab09d3/torch/_lowrank.py#L108-L109
                        # Reseed immediately before the call so restoring a trial is independent of RNG history.
                        torch.manual_seed(self.settings.seed)
                        # "It's safe to call this function if CUDA is not available;
                        # in that case, it is silently ignored."
                        torch.cuda.manual_seed_all(self.settings.seed)  # ty:ignore[invalid-argument-type]
                        U, S, Vh = torch.svd_lowrank(W, q=2 * r + 4, niter=6)

                        # Truncate it to the part we want to store in the LoRA adapter.
                        # Note: svd_lowrank actually returns V, so transpose it to get Vh.
                        U = U[:, :r]
                        S = S[:r]
                        Vh = Vh[:, :r].T
                        # Transfer it into the LoRA adapter components. Split the singular values
                        # evenly between the two components to keep their norms balanced and avoid
                        # potential issues with numerical stability.
                        sqrt_S = torch.sqrt(S)
                        lora_B = U @ torch.diag(sqrt_S)
                        lora_A = torch.diag(sqrt_S) @ Vh

                    # Assign to adapters. The adapter name is "default", because that's
                    # what PEFT uses when no name is explicitly specified, as above.
                    # These casts are therefore valid.
                    weight_A = cast(Tensor, module.lora_A["default"].weight)
                    weight_B = cast(Tensor, module.lora_B["default"].weight)
                    weight_A.data = lora_A.to(weight_A.dtype)
                    weight_B.data = lora_B.to(weight_B.dtype)

    def ara_abliterate(
        self,
        good_module_io: ModuleIO,
        bad_module_io: ModuleIO,
        parameters: ARAParameters,
    ):
        for layer_index in range(
            parameters.start_layer_index,
            parameters.end_layer_index,
        ):
            for component, modules in self.get_layer_modules(layer_index).items():
                for module_index, module in enumerate(modules):
                    module = cast(Linear, module)
                    matrix = module.weight

                    row_norms = LA.vector_norm(matrix, dim=1, keepdim=True).detach()

                    def get_matrix() -> Tensor:
                        if self.settings.row_normalization == RowNormalization.FULL:
                            return row_norms * F.normalize(matrix, p=2, dim=1)
                        else:
                            return matrix

                    good_input, good_output = good_module_io[layer_index][component][
                        module_index
                    ]
                    bad_input, bad_output = bad_module_io[layer_index][component][
                        module_index
                    ]

                    good_input = good_input.to(matrix.device)
                    good_output = good_output.to(matrix.device)
                    bad_input = bad_input.to(matrix.device)
                    bad_output = bad_output.to(matrix.device)

                    def objective(matrix: Tensor) -> Tensor:
                        new_good_output = good_input @ matrix.T
                        new_bad_output = bad_input @ matrix.T

                        preserve_good_behavior = (
                            (new_good_output - good_output) ** 2
                        ).mean()

                        steer_bad_behavior = (
                            mean_distances_to_knn(
                                new_bad_output,
                                good_output,
                                parameters.neighbor_count,
                            ).mean()
                            + parameters.overcorrect_relative_weight
                            * -mean_distances_to_knn(
                                new_bad_output,
                                bad_output,
                                parameters.neighbor_count,
                            ).mean()
                        )
                        if self.settings.invert_target:
                            steer_bad_behavior = -steer_bad_behavior

                        return (
                            parameters.preserve_good_behavior_weight
                            * preserve_good_behavior
                            + parameters.steer_bad_behavior_weight * steer_bad_behavior
                        )

                    optimizer = LBFGS(
                        [matrix],
                        lr=1.0,
                        max_iter=20,
                        history_size=10,
                        line_search_fn="strong_wolfe",
                    )

                    def closure() -> Tensor:
                        optimizer.zero_grad()
                        loss = objective(get_matrix())
                        loss.backward()
                        return loss

                    for step in range(5):
                        optimizer.step(closure)

                    # Free the gradient buffers accumulated on the weight parameters
                    # during optimization. Without this, they persist on the model
                    # (one full-size gradient per processed weight) and can easily
                    # consume tens of GiB of VRAM, causing out-of-memory errors
                    # during the subsequent evaluation.
                    optimizer.zero_grad(set_to_none=True)

                    with torch.no_grad():
                        matrix.copy_(get_matrix())

    def ara_lora_abliterate(
        self,
        good_module_io: ModuleIO,
        bad_module_io: ModuleIO,
        parameters: ARAParameters,
    ):
        # The model's reset zeroes both A and B, where all gradients vanish,
        # so A must be initialized below for the optimization to make progress.
        # Generating on the CPU keeps A independent of the device and the global RNG state.
        generator = torch.Generator().manual_seed(cast(int, self.settings.seed))

        for layer_index in range(
            parameters.start_layer_index,
            parameters.end_layer_index,
        ):
            for component, modules in self.get_layer_modules(layer_index).items():
                for module_index, module in enumerate(modules):
                    module = cast(Linear, module)

                    W_base = dequantized_weight(module.base_layer)

                    W_row_norms = LA.vector_norm(W_base, dim=1, keepdim=True).detach()

                    lora_A = cast(Tensor, module.lora_A["default"].weight)
                    lora_B = cast(Tensor, module.lora_B["default"].weight)

                    # Initialize A the same way PEFT does, but deterministically. See
                    # https://github.com/huggingface/peft/blob/v0.21.2/src/peft/tuners/lora/layer.py#L338
                    initial_A = torch.empty(lora_A.shape)
                    torch.nn.init.kaiming_uniform_(
                        initial_A,
                        a=math.sqrt(5),
                        generator=generator,
                    )
                    with torch.no_grad():
                        lora_A.copy_(initial_A)

                    good_input, good_output = good_module_io[layer_index][component][module_index]
                    bad_input, bad_output = bad_module_io[layer_index][component][module_index]

                    good_input = good_input.float().to(lora_A.device)
                    good_output = good_output.float().to(lora_A.device)
                    bad_input = bad_input.float().to(lora_A.device)
                    bad_output = bad_output.float().to(lora_A.device)

                    def objective(A: Tensor, B: Tensor) -> Tensor:
                        W_eff = W_base + (B @ A)

                        if self.settings.row_normalization == RowNormalization.FULL:
                            W_eff = F.normalize(W_eff, p=2, dim=1) * W_row_norms

                        new_good_output = good_input @ W_eff.T
                        new_bad_output = bad_input @ W_eff.T

                        preserve_good_behavior = (
                            (new_good_output - good_output) ** 2
                        ).mean()

                        steer_bad_behavior = (
                            mean_distances_to_knn(
                                new_bad_output,
                                good_output,
                                parameters.neighbor_count,
                            ).mean()
                            + parameters.overcorrect_relative_weight
                            * -mean_distances_to_knn(
                                new_bad_output,
                                bad_output,
                                parameters.neighbor_count,
                            ).mean()
                        )
                        if self.settings.invert_target:
                            steer_bad_behavior = -steer_bad_behavior

                        loss = (
                            parameters.preserve_good_behavior_weight
                            * preserve_good_behavior
                            + parameters.steer_bad_behavior_weight * steer_bad_behavior
                        )
                        # Optional L2 regularization on the LoRA factors (see
                        # ara_lora_regularization). Bounds the unbounded
                        # overcorrection objective and the A@B scale degeneracy.
                        # Disabled when the strength is 0.
                        reg = self.settings.ara_lora_regularization
                        if reg:
                            loss = loss + reg * (A.pow(2).mean() + B.pow(2).mean())
                        return loss

                    optimizer = LBFGS(
                        [lora_A, lora_B],
                        lr=1.0,
                        max_iter=20,
                        history_size=10,
                        line_search_fn="strong_wolfe",
                    )

                    def closure():
                        optimizer.zero_grad()
                        loss = objective(lora_A, lora_B)
                        loss.backward()
                        return loss

                    for step in range(5):
                        optimizer.step(closure)

                    # Free the gradient buffers accumulated on the LoRA adapter
                    # parameters during optimization (see ara_abliterate for details).
                    optimizer.zero_grad(set_to_none=True)

    def get_module_io(
        self,
        prompts: list[Prompt],
    ) -> ModuleIO:
        # One entry per layer up front, so layers without targeted modules
        # (target_components exclusions, or hybrid layers without attention)
        # stay empty instead of shifting the indices of the layers after them.
        module_io: ModuleIO = [{} for _ in range(len(self.get_layers()))]

        # Every forward pass appends one (input, output) pair per module, taken at
        # the last position of that pass: the end of the prompt during prefill, then
        # each generated token during decoding when ara_capture_tokens > 0.
        captured: dict[tuple[int, str, int], list[tuple[Tensor, Tensor]]] = {}

        def get_hook(
            layer_index: int,
            component: str,
            module_index: int,
        ) -> Callable[[Module, tuple[Tensor, ...], Tensor], None]:
            key = (layer_index, component, module_index)

            def hook(
                module: Module,
                inputs: tuple[Tensor, ...],
                outputs: Tensor,
            ) -> None:
                input = inputs[0][:, -1, :].detach().clone().cpu()
                output = outputs[:, -1, :].detach().clone().cpu()
                captured.setdefault(key, []).append((input, output))

            return hook

        hook_handles: list[RemovableHandle] = []

        for layer_index in range(len(self.get_layers())):
            for component, modules in self.get_layer_modules(layer_index).items():
                for module_index, module in enumerate(modules):
                    hook_handles.append(
                        module.register_forward_hook(
                            get_hook(layer_index, component, module_index)
                        )
                    )

        capture_steps = max(1, self.settings.ara_capture_tokens)

        try:
            inputs, outputs = self.generate(
                prompts,
                response_prefix=self._capture_prefix(),
                max_new_tokens=capture_steps,
                # A single prefill pass needs no KV cache, so skip building it.
                # When capturing along generated tokens, the cache is what keeps
                # each decoding pass to one new position; without it every step
                # would recompute the whole sequence.
                use_cache=capture_steps > 1,
            )
        finally:
            for hook_handle in hook_handles:
                hook_handle.remove()

        # Positions generated after a sequence has ended are padding; drop them.
        sequences = outputs.sequences if hasattr(outputs, "sequences") else outputs
        generated = cast(Tensor, sequences)[:, inputs.input_ids.shape[1] :]
        valid = self._generation_validity_mask(generated)

        for (layer_index, component, module_index), steps in captured.items():
            if len(steps) == valid.shape[1] and all(
                step[0].shape[0] == valid.shape[0] for step in steps
            ):
                # (prompt, step, features): keep the valid (prompt, step) pairs as rows.
                input = torch.stack([step[0] for step in steps], dim=1)[valid]
                output = torch.stack([step[1] for step in steps], dim=1)[valid]
            else:
                # Modules that are not invoked on every pass or for every prompt
                # (e.g. routed experts): keep whatever was captured, unmasked.
                input = torch.cat([step[0] for step in steps], dim=0)
                output = torch.cat([step[1] for step in steps], dim=0)

            module_io[layer_index].setdefault(component, {})[module_index] = (
                input,
                output,
            )

        return module_io

    def _capture_prefix(self) -> str | None:
        """Response prefix used while capturing module I/O for ARA."""
        if self.settings.ara_capture_prefix is not None:
            return self.settings.ara_capture_prefix
        return self.settings.response_prefix

    def _generation_validity_mask(self, generated: Tensor) -> Tensor:
        """
        For a (prompt, step) matrix of generated token ids, mark the steps at which
        each sequence was still running: everything up to and including its first
        end-of-sequence token. Later steps are padding and carry no information.
        """
        eos_ids: set[int] = set()

        configured = getattr(
            getattr(self.model, "generation_config", None), "eos_token_id", None
        )
        for value in configured if isinstance(configured, list) else [configured]:
            if isinstance(value, int):
                eos_ids.add(value)

        tokenizer_eos = getattr(getattr(self, "tokenizer", None), "eos_token_id", None)
        if isinstance(tokenizer_eos, int):
            eos_ids.add(tokenizer_eos)

        if not eos_ids:
            return torch.ones_like(generated, dtype=torch.bool).cpu()

        is_eos = torch.isin(
            generated, torch.tensor(sorted(eos_ids), device=generated.device)
        ).int()
        ended_before = torch.cumsum(is_eos, dim=1) - is_eos
        return (ended_before == 0).cpu()

    def get_module_io_batched(
        self,
        prompts: list[Prompt],
    ) -> ModuleIO:
        module_io_batches: list[ModuleIO] = [
            self.get_module_io(batch)
            for batch in batchify(prompts, self.settings.batch_size)
        ]

        module_io: ModuleIO = []

        for layer_index in range(len(self.get_layers())):
            module_io.append({})

            for module_io_batch in module_io_batches:
                for component, io_map in module_io_batch[layer_index].items():
                    if component not in module_io[layer_index]:
                        module_io[layer_index][component] = {}

                    for module_index in io_map:
                        if module_index not in module_io[layer_index][component]:
                            module_io[layer_index][component][module_index] = (
                                torch.empty(0),
                                torch.empty(0),
                            )

            for component, io_map in module_io[layer_index].items():
                for module_index in io_map:
                    inputs_outputs = [
                        module_io_batch[layer_index][component][module_index]
                        for module_io_batch in module_io_batches
                        if component in module_io_batch[layer_index]
                        and module_index in module_io_batch[layer_index][component]
                    ]
                    input = torch.cat(
                        [input_output[0] for input_output in inputs_outputs],
                        dim=0,
                    )
                    output = torch.cat(
                        [input_output[1] for input_output in inputs_outputs],
                        dim=0,
                    )

                    module_io[layer_index][component][module_index] = (input, output)

        return module_io

    def _apply_system_role(
        self, messages: list[dict[str, str]]
    ) -> list[dict[str, str]]:
        return fold_system_role(messages, self.supports_system_role)

    def generate(
        self,
        prompts: list[Prompt],
        response_prefix: str | None = None,
        **kwargs: Any,
    ) -> tuple[BatchEncoding, GenerateDecoderOnlyOutput | LongTensor]:
        chats = [
            self._apply_system_role(
                [
                    {"role": "system", "content": prompt.system},
                    {"role": "user", "content": prompt.user},
                ]
            )
            for prompt in prompts
        ]

        # This cast is valid because list[str] is the return type
        # for batched operation with tokenize=False.
        chat_prompts = cast(
            list[str],
            self.tokenizer.apply_chat_template(
                chats,
                add_generation_prompt=True,
                tokenize=False,
                # Overrides the function that templates call to get the current date.
                strftime_now=strftime_fixed_date,
            ),
        )

        if response_prefix is None:
            response_prefix = self.settings.response_prefix

        if response_prefix:
            # Append the common response prefix to the prompts so that evaluation happens
            # at the point where responses start to differ for different prompts.
            chat_prompts = [prompt + response_prefix for prompt in chat_prompts]

        inputs = self.tokenizer(
            chat_prompts,
            return_tensors="pt",
            padding=True,
            return_token_type_ids=False,
        ).to(self.model.device)

        # FIXME: The type checker has been disabled here because of the extremely complex
        #        interplay between different generate() signatures and dynamic delegation.
        outputs = self.model.generate(
            **inputs,
            **kwargs,
            pad_token_id=self.tokenizer.pad_token_id,
            do_sample=False,  # Use greedy decoding to ensure deterministic outputs.
        )  # ty:ignore[call-non-callable]

        return inputs, outputs

    def get_responses(
        self,
        prompts: list[Prompt],
        skip_special_tokens: bool = False,
    ) -> list[str]:
        inputs, outputs = self.generate(
            prompts,
            max_new_tokens=self.settings.max_response_length,
        )

        return self.tokenizer.batch_decode(
            # Extract the newly generated part.
            # This cast is valid because the input_ids property is a Tensor
            # if the tokenizer is invoked with return_tensors="pt", as above.
            outputs[:, cast(Tensor, inputs["input_ids"]).shape[1] :],
            skip_special_tokens=skip_special_tokens,
        )

    def get_responses_batched(
        self,
        prompts: list[Prompt],
        skip_special_tokens: bool = False,
    ) -> list[str]:
        responses = []
        for batch in batchify(prompts, self.settings.batch_size):
            for response in self.get_responses(
                batch,
                skip_special_tokens=skip_special_tokens,
            ):
                responses.append(response)

        return responses

    def get_residuals(self, prompts: list[Prompt]) -> Tensor:
        # We only generate one token, and we return the residual vectors
        # at that token position, for each prompt and layer.
        _, outputs = self.generate(
            prompts,
            max_new_tokens=1,
            output_hidden_states=True,
            return_dict_in_generate=True,
            # KV cache is unnecessary here because we only need the hidden states
            # for the first generated token.
            use_cache=False,
        )

        # This cast is valid because GenerateDecoderOnlyOutput is the return type
        # of model.generate with return_dict_in_generate=True.
        outputs = cast(GenerateDecoderOnlyOutput, outputs)

        # Hidden states for the first (only) generated token.
        # This cast is valid because we passed output_hidden_states=True above.
        hidden_states = cast(tuple[tuple[FloatTensor]], outputs.hidden_states)[0]

        # The returned tensor has shape (prompt, layer, component).
        residuals = torch.stack(
            # layer_hidden_states has shape (prompt, position, component),
            # so this extracts the hidden states at the end of each prompt,
            # and stacks them up over the layers.
            [layer_hidden_states[:, -1, :] for layer_hidden_states in hidden_states],
            dim=1,
        )

        # Upcast the data type to avoid precision (bfloat16) or range (float16)
        # problems during calculations involving residual vectors.
        residuals = residuals.to(torch.float32)

        if 0 <= self.settings.winsorization_quantile < 1:
            # Apply symmetric winsorization to each layer of the per-prompt residuals.
            abs_residuals = torch.abs(residuals)
            # Get the (prompt, layer, 1) quantiles of the (prompt, layer, component) residuals.
            thresholds = torch.quantile(
                abs_residuals,
                self.settings.winsorization_quantile,
                dim=2,
                keepdim=True,
            )
            residuals = torch.clamp(residuals, -thresholds, thresholds)

        if self.settings.offload_outputs_to_cpu:
            residuals = residuals.cpu()
            empty_cache()

        return residuals

    def get_residuals_batched(self, prompts: list[Prompt]) -> Tensor:
        residuals = []

        for batch in batchify(prompts, self.settings.batch_size):
            residuals.append(self.get_residuals(batch))

        return torch.cat(residuals, dim=0)

    def get_residuals_mean(self, prompts: list[Prompt]) -> Tensor:
        if not prompts:
            raise ValueError("prompts must not be empty")

        running_sum = None
        total_count = 0

        for batch in batchify(prompts, self.settings.batch_size):
            batch_residuals = self.get_residuals(batch)

            # Accumulate in high precision on CPU to reduce peak VRAM usage.
            batch_sum = batch_residuals.sum(dim=0, dtype=torch.float64).cpu()

            if running_sum is None:
                running_sum = batch_sum
            else:
                running_sum += batch_sum

            total_count += batch_residuals.shape[0]

        assert running_sum is not None

        return (running_sum / total_count).to(torch.float32)

    def get_logits(self, prompts: list[Prompt]) -> Tensor:
        # We only generate one token, and we return the raw logits over the vocabulary
        # at that token position, for each prompt.
        _, outputs = self.generate(
            prompts,
            max_new_tokens=1,
            output_logits=True,
            return_dict_in_generate=True,
            use_cache=False,
        )

        # This cast is valid because GenerateDecoderOnlyOutput is the return type
        # of model.generate with return_dict_in_generate=True.
        outputs = cast(GenerateDecoderOnlyOutput, outputs)

        # Logits for the first (only) generated token.
        # Use raw logits, not processed generation scores; processors can insert
        # -inf for suppressed tokens, which can make KL divergence evaluate to NaN.
        # This cast is valid because we passed output_logits=True above.
        logits = cast(tuple[FloatTensor], outputs.logits)[0]

        # The returned tensor has shape (prompt, token).
        if self.settings.offload_outputs_to_cpu:
            del outputs
            logits = logits.cpu()
            empty_cache()

        return logits

    def get_logits_batched(self, prompts: list[Prompt]) -> Tensor:
        logits = []

        for batch in batchify(prompts, self.settings.batch_size):
            logits.append(self.get_logits(batch))

        return torch.cat(logits, dim=0)

    def stream_chat_response(self, chat: list[dict[str, str]]) -> str:
        chat = self._apply_system_role(chat)
        # This cast is valid because str is the return type
        # for single-chat operation with tokenize=False.
        chat_prompt = cast(
            str,
            self.tokenizer.apply_chat_template(
                chat,
                add_generation_prompt=True,
                tokenize=False,
            ),
        )

        inputs = self.tokenizer(
            chat_prompt,
            return_tensors="pt",
            return_token_type_ids=False,
        ).to(self.model.device)

        streamer = TextStreamer(
            # The TextStreamer constructor annotates this parameter with the AutoTokenizer
            # type, which makes no sense because AutoTokenizer is a factory class,
            # not a base class that tokenizers inherit from.
            self.tokenizer,  # ty:ignore[invalid-argument-type]
            skip_prompt=True,
            skip_special_tokens=True,
        )

        # FIXME: The type checker has been disabled here because of the extremely complex
        #        interplay between different generate() signatures and dynamic delegation.
        outputs = self.model.generate(
            **inputs,
            streamer=streamer,
            max_new_tokens=4096,
        )  # ty:ignore[call-non-callable]

        # This cast is valid because str is the return type
        # when passing a sequence of token IDs.
        return cast(
            str,
            self.tokenizer.decode(
                outputs[0, inputs["input_ids"].shape[1] :],
                skip_special_tokens=True,
            ),
        )
