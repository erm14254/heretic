# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

import inspect
import json
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest import mock

import torch
from peft import LoraConfig, get_peft_model
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from torch import nn
from transformers import AutoModelForCausalLM
from transformers.models.qwen3_5 import Qwen3_5ForCausalLM, Qwen3_5TextConfig

from heretic import exl3_model, lora_merge
from heretic.config import QuantizationMethod
from heretic.exl3_model import Exl3Model
from heretic.lora_merge import checkpoint_safetensors_files, restore_checkpoint_dtypes
from heretic.model import Model


class Toy(nn.Module):
    """
    Like a Qwen3.5 linear-attention layer: the checkpoint stores A_log in
    float32 and the projection in bfloat16.
    """

    def __init__(self) -> None:
        super().__init__()
        self.proj = nn.Linear(4, 4, bias=False)
        self.A_log = nn.Parameter(torch.empty(4))


def checkpoint() -> dict[str, torch.Tensor]:
    torch.manual_seed(0)
    return {
        "proj.weight": torch.randn(4, 4).to(torch.bfloat16),
        # Values that bfloat16 can't represent exactly.
        "A_log": torch.randn(4) / 3,
    }


def loaded(tensors: dict[str, torch.Tensor]) -> Toy:
    """The toy as Transformers loads it: every tensor in bfloat16."""
    toy = Toy().to(torch.bfloat16)
    toy.load_state_dict(tensors)
    return toy


class RestoreCheckpointDtypesTests(unittest.TestCase):
    def setUp(self) -> None:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.folder = Path(directory.name)
        self.tensors = checkpoint()
        save_file(self.tensors, self.folder / "model.safetensors")
        self.files = [self.folder / "model.safetensors"]

    def test_restores_unchanged_tensors_exactly(self) -> None:
        toy = loaded(self.tensors)
        self.assertEqual(toy.A_log.dtype, torch.bfloat16)

        previous, unmatched = restore_checkpoint_dtypes(toy, self.files)

        self.assertEqual(toy.A_log.dtype, torch.float32)
        self.assertTrue(torch.equal(toy.A_log, self.tensors["A_log"]))
        self.assertEqual(toy.proj.weight.dtype, torch.bfloat16)
        self.assertEqual(len(previous), 1)
        self.assertEqual(unmatched, [])

    def test_casts_changed_tensors(self) -> None:
        toy = loaded(self.tensors)
        with torch.no_grad():
            toy.A_log.add_(1)
        changed = toy.A_log.detach().clone()

        restore_checkpoint_dtypes(toy, self.files)

        self.assertEqual(toy.A_log.dtype, torch.float32)
        self.assertTrue(torch.equal(toy.A_log, changed.float()))

    def test_previous_data_undoes_the_change(self) -> None:
        toy = loaded(self.tensors)
        before = toy.A_log.detach().clone()

        previous, _ = restore_checkpoint_dtypes(toy, self.files)
        for tensor, data in previous:
            tensor.data = data

        self.assertEqual(toy.A_log.dtype, torch.bfloat16)
        self.assertTrue(torch.equal(toy.A_log, before))

    def test_saving_keeps_the_checkpoint_dtypes(self) -> None:
        toy = loaded(self.tensors)

        restore_checkpoint_dtypes(toy, self.files)
        saved = toy.state_dict()

        for name, tensor in self.tensors.items():
            self.assertEqual(saved[name].dtype, tensor.dtype, name)
            self.assertTrue(torch.equal(saved[name], tensor), name)

    def test_never_narrows_dtypes(self) -> None:
        toy = Toy()  # float32, wider than the bfloat16 projection on disk
        toy.load_state_dict({name: t.float() for name, t in self.tensors.items()})

        previous, _ = restore_checkpoint_dtypes(toy, self.files)

        self.assertEqual(previous, [])
        self.assertEqual(toy.proj.weight.dtype, torch.float32)

    def test_restores_a_tied_tensor_once(self) -> None:
        toy = loaded(self.tensors)
        toy.alias = toy.A_log  # A second state_dict name for the same tensor.
        tensors = {**self.tensors, "alias": self.tensors["A_log"].clone()}
        save_file(tensors, self.folder / "tied.safetensors")

        previous, _ = restore_checkpoint_dtypes(
            toy, [self.folder / "tied.safetensors"]
        )

        self.assertEqual(len(previous), 1)
        self.assertTrue(torch.equal(toy.alias, self.tensors["A_log"]))

    def test_reports_wider_tensors_the_model_lacks(self) -> None:
        tensors = {
            **self.tensors,
            "mtp.norm": torch.ones(4),
            "mtp.proj": torch.ones(4, 4).to(torch.bfloat16),
        }
        save_file(tensors, self.folder / "extra.safetensors")

        _, unmatched = restore_checkpoint_dtypes(
            loaded(self.tensors), [self.folder / "extra.safetensors"]
        )

        self.assertEqual(unmatched, ["mtp.norm"])

    def test_leaves_a_checkpoint_that_is_wide_throughout_alone(self) -> None:
        tensors = {name: t.float() for name, t in self.tensors.items()}
        save_file(tensors, self.folder / "wide.safetensors")
        toy = loaded(tensors)

        previous, unmatched = restore_checkpoint_dtypes(
            toy, [self.folder / "wide.safetensors"]
        )

        self.assertEqual(previous, [])
        self.assertEqual(unmatched, [])
        self.assertEqual(toy.proj.weight.dtype, torch.bfloat16)
        self.assertEqual(toy.A_log.dtype, torch.bfloat16)

    def test_undoes_its_changes_when_it_fails(self) -> None:
        toy = loaded(self.tensors)
        toy.B_log = nn.Parameter(torch.zeros(4, dtype=torch.bfloat16))
        tensors = {**self.tensors, "B_log": torch.randn(4) / 3}
        toy.B_log.data = tensors["B_log"].to(torch.bfloat16)
        save_file(tensors, self.folder / "two.safetensors")
        before = {name: t.detach().clone() for name, t in toy.state_dict().items()}

        class FailingSecondRead:
            """safe_open whose second get_tensor() fails."""

            reads = 0

            def __init__(self, *args, **kwargs) -> None:
                self.file = safe_open(*args, **kwargs)

            def __enter__(self):
                self.checkpoint = self.file.__enter__()
                return self

            def __exit__(self, *exc_info):
                return self.file.__exit__(*exc_info)

            def keys(self):
                return self.checkpoint.keys()

            def get_slice(self, name):
                return self.checkpoint.get_slice(name)

            def get_tensor(self, name):
                FailingSecondRead.reads += 1
                if FailingSecondRead.reads == 2:
                    raise OSError("unreadable")
                return self.checkpoint.get_tensor(name)

        with (
            mock.patch("safetensors.safe_open", FailingSecondRead),
            self.assertRaises(OSError),
        ):
            restore_checkpoint_dtypes(toy, [self.folder / "two.safetensors"])

        for name, tensor in toy.state_dict().items():
            self.assertEqual(tensor.dtype, before[name].dtype, name)
            self.assertTrue(torch.equal(tensor, before[name]), name)


class CheckpointSafetensorsFilesTests(unittest.TestCase):
    def setUp(self) -> None:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.folder = Path(directory.name)

    def test_lists_the_shards_of_an_index(self) -> None:
        index = {
            "metadata": {},
            "weight_map": {
                "b": "model-00002-of-00002.safetensors",
                "a": "model-00001-of-00002.safetensors",
                "c": "model-00001-of-00002.safetensors",
            },
        }
        (self.folder / "model.safetensors.index.json").write_text(json.dumps(index))
        for name in set(index["weight_map"].values()):
            save_file({"x": torch.zeros(1)}, self.folder / name)

        self.assertEqual(
            checkpoint_safetensors_files(str(self.folder)),
            [
                self.folder / "model-00001-of-00002.safetensors",
                self.folder / "model-00002-of-00002.safetensors",
            ],
        )

    def test_finds_a_single_file(self) -> None:
        save_file({"x": torch.zeros(1)}, self.folder / "model.safetensors")

        self.assertEqual(
            checkpoint_safetensors_files(str(self.folder)),
            [self.folder / "model.safetensors"],
        )

    def test_returns_nothing_without_safetensors(self) -> None:
        self.assertEqual(checkpoint_safetensors_files(str(self.folder)), [])


class CheckpointDtypesContextTests(unittest.TestCase):
    def test_restores_inside_and_undoes_after(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            tensors = checkpoint()
            save_file(tensors, Path(directory) / "model.safetensors")
            model = Model.__new__(Model)
            model.settings = SimpleNamespace(model=directory)
            model.revision_kwargs = {}
            toy = loaded(tensors)

            with model.checkpoint_dtypes(toy):
                self.assertEqual(toy.A_log.dtype, torch.float32)
                self.assertTrue(torch.equal(toy.A_log, tensors["A_log"]))

            self.assertEqual(toy.A_log.dtype, torch.bfloat16)


def qwen35_checkpoint(folder: Path) -> dict[str, torch.Tensor]:
    """
    Saves a tiny text-only Qwen3.5 to folder, laid out like the published
    Qwen3.5 checkpoints: bfloat16, except for float32 linear_attn.A_log and
    linear_attn.norm.weight, with the text weights under model.language_model
    (Transformers renames them when it loads a text-only model). Returns its
    tensors.
    """
    config = Qwen3_5TextConfig(
        vocab_size=64,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=8,
        layer_types=["linear_attention", "full_attention"],
        linear_num_value_heads=2,
        linear_num_key_heads=1,
        linear_key_head_dim=8,
        linear_value_head_dim=8,
        dtype="bfloat16",
    )
    torch.manual_seed(0)
    checkpoint = {}
    for name, tensor in Qwen3_5ForCausalLM(config).state_dict().items():
        name = name.replace("model.", "model.language_model.", 1)
        if name.endswith(("linear_attn.A_log", "linear_attn.norm.weight")):
            # Values that bfloat16 can't represent exactly.
            checkpoint[name] = tensor.float() + torch.randn(tensor.shape) / 3
        else:
            checkpoint[name] = tensor.to(torch.bfloat16)
    config.save_pretrained(folder)
    save_file(checkpoint, folder / "model.safetensors", metadata={"format": "pt"})
    return checkpoint


def float32_names(checkpoint: dict[str, torch.Tensor]) -> set[str]:
    return {
        name
        for name, tensor in checkpoint.items()
        if tensor.dtype == torch.float32
    }


# The layer-1 attention output projection of qwen35_checkpoint, which the
# EXL3 tests put an adapter on.
O_PROJ = "model.layers.1.self_attn.o_proj"


def o_proj_adapter() -> tuple[dict[str, torch.Tensor], torch.Tensor]:
    """An adapter for O_PROJ in PEFT layout, and the change it makes."""
    torch.manual_seed(1)
    lora_a = torch.randn(1, 16)
    lora_b = torch.randn(16, 1)
    state = {
        f"base_model.model.{O_PROJ}.lora_A.weight": lora_a,
        f"base_model.model.{O_PROJ}.lora_B.weight": lora_b,
    }
    return state, lora_b @ lora_a


def safetensors_dtypes(path: Path) -> dict[str, str]:
    with open(path, "rb") as file:
        length = struct.unpack("<Q", file.read(8))[0]
        header = json.loads(file.read(length))
    return {
        name: entry["dtype"]
        for name, entry in header.items()
        if name != "__metadata__"
    }


class MergedExportTests(unittest.TestCase):
    """
    The real path: Transformers loads a Qwen3.5 checkpoint with float32 A_log
    and linear_attn.norm.weight in bfloat16, Heretic merges its LoRA adapters
    and Transformers saves the result.
    """

    def test_merged_export_keeps_float32_tensors(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory) / "base"
            checkpoint = qwen35_checkpoint(base)
            wide = float32_names(checkpoint)
            self.assertEqual(len(wide), 2)

            loaded_model = AutoModelForCausalLM.from_pretrained(base, dtype="auto")
            self.assertTrue(
                all(
                    tensor.dtype == torch.bfloat16
                    for tensor in loaded_model.state_dict().values()
                )
            )
            model = Model.__new__(Model)
            model.model = get_peft_model(
                loaded_model,
                LoraConfig(r=1, lora_alpha=1, target_modules=["o_proj"]),
            )
            model.settings = SimpleNamespace(
                model=str(base), quantization=QuantizationMethod.NONE
            )
            model.revision_kwargs = {}

            export = Path(directory) / "export"
            model.get_merged_model().save_pretrained(export)

            dtypes = safetensors_dtypes(export / "model.safetensors")
            saved = load_file(export / "model.safetensors")
            self.assertEqual(set(saved), set(checkpoint))
            for name in wide:
                self.assertEqual(dtypes[name], "F32", name)
                self.assertTrue(torch.equal(saved[name], checkpoint[name]), name)
            for name in set(checkpoint) - wide:
                self.assertEqual(dtypes[name], "BF16", name)


class Exl3MergedExportTests(unittest.TestCase):
    """The EXL3 backend merges into the HF base, which it loads in bfloat16."""

    def test_merged_export_keeps_float32_tensors(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory) / "base"
            checkpoint = qwen35_checkpoint(base)
            adapter_state, delta = o_proj_adapter()
            backend: Any = Exl3Model.__new__(Exl3Model)
            backend.settings = SimpleNamespace(exl3_base_model=str(base), model="quant")
            backend.processor = None
            backend._is_multimodal = mock.Mock(return_value=False)
            backend._export_adapter_tensors = mock.Mock(
                return_value=(adapter_state, {"o_proj"})
            )

            merged = backend.get_merged_model()
            export = Path(directory) / "export"
            merged.save_pretrained(export)

            dtypes = safetensors_dtypes(export / "model.safetensors")
            saved = load_file(export / "model.safetensors")
            for name in float32_names(checkpoint):
                self.assertEqual(dtypes[name], "F32", name)
                self.assertTrue(torch.equal(saved[name], checkpoint[name]), name)
            o_proj = O_PROJ.replace("model.", "model.language_model.", 1) + ".weight"
            self.assertEqual(dtypes[o_proj], "BF16")
            torch.testing.assert_close(
                saved[o_proj].float(),
                (checkpoint[o_proj].float() + delta).to(torch.bfloat16).float(),
            )

    def test_merge_script_keeps_float32_tensors(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory) / "base"
            checkpoint = qwen35_checkpoint(base)
            tokenizers = __import__("tokenizers")
            from transformers import PreTrainedTokenizerFast

            PreTrainedTokenizerFast(
                tokenizer_object=tokenizers.Tokenizer(
                    tokenizers.models.WordLevel({"[UNK]": 0}, unk_token="[UNK]")
                )
            ).save_pretrained(base)

            # The adapter folder that Exl3Model.save_adapter writes.
            adapter_dir = Path(directory) / "adapter"
            adapter_dir.mkdir()
            adapter_state, delta = o_proj_adapter()
            save_file(adapter_state, adapter_dir / "adapter_model.safetensors")
            (adapter_dir / "adapter_config.json").write_text(
                json.dumps({"r": 1, "lora_alpha": 1})
            )
            script = (
                exl3_model._MERGE_SCRIPT_HEADER
                + inspect.getsource(lora_merge)
                + exl3_model._MERGE_SCRIPT_MAIN.replace(
                    "__BASE__", repr(str(base))
                ).replace("__MULTIMODAL__", "False")
            )
            self.assertNotIn("heretic", script.split('"""', 2)[2])
            (adapter_dir / "merge.py").write_text(script, encoding="utf-8")

            export = Path(directory) / "export"
            result = subprocess.run(
                [
                    sys.executable,
                    str(adapter_dir / "merge.py"),
                    "--output",
                    str(export),
                ],
                capture_output=True,
                text=True,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("Kept 2 tensors", result.stdout)

            dtypes = safetensors_dtypes(export / "model.safetensors")
            saved = load_file(export / "model.safetensors")
            for name in float32_names(checkpoint):
                self.assertEqual(dtypes[name], "F32", name)
                self.assertTrue(torch.equal(saved[name], checkpoint[name]), name)
            o_proj = O_PROJ.replace("model.", "model.language_model.", 1) + ".weight"
            torch.testing.assert_close(
                saved[o_proj].float(),
                (checkpoint[o_proj].float() + delta).to(torch.bfloat16).float(),
            )


if __name__ == "__main__":
    unittest.main()
