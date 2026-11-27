# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

"""CPU-only tests of Exl3Model helpers that do not need exllamav3 or a GPU."""

import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import torch

from heretic.exl3_model import Exl3Model


def bare_backend() -> Any:
    model: Any = Exl3Model.__new__(Exl3Model)
    model._lora_key = object()
    model._adapter_rank = 2
    model._lora_rank = lambda: 2
    model._layer_modules = []
    return model


def linear(out_features: int, out_unpadded: int, trim: bool) -> SimpleNamespace:
    return SimpleNamespace(
        device=torch.device("cpu"),
        in_features=8,
        in_features_unpadded=8,
        out_features=out_features,
        out_features_unpadded=out_unpadded,
        trim_padded_out=trim,
        lora_a_tensors={},
        lora_b_tensors={},
    )


class StopTokenTests(unittest.TestCase):
    def test_collects_config_and_tokenizer_eos_ids_once(self) -> None:
        model = bare_backend()
        model.config = SimpleNamespace(eos_token_id_list=[1, 106], eos_token_id=1)
        model.tokenizer = SimpleNamespace(eos_token_id=50)

        self.assertEqual(model._stop_token_ids(), [1, 106, 50])

    def test_tolerates_missing_config_and_tokenizer(self) -> None:
        model = bare_backend()
        model.config = None
        model.tokenizer = None

        self.assertEqual(model._stop_token_ids(), [])


class LoraSlotTests(unittest.TestCase):
    def test_b_matches_trimmed_output_width(self) -> None:
        model = bare_backend()
        module = linear(out_features=128, out_unpadded=120, trim=True)

        model._allocate_lora_slot(module)

        self.assertEqual(tuple(module.lora_a_tensors[model._lora_key].shape), (8, 2))
        self.assertEqual(tuple(module.lora_b_tensors[model._lora_key].shape), (2, 120))

    def test_b_keeps_padded_width_without_trimming(self) -> None:
        model = bare_backend()
        module = linear(out_features=128, out_unpadded=120, trim=False)

        model._allocate_lora_slot(module)

        self.assertEqual(tuple(module.lora_b_tensors[model._lora_key].shape), (2, 128))


class ResetModelTests(unittest.TestCase):
    def test_same_model_only_zeroes_the_adapters(self) -> None:
        model = bare_backend()
        model.settings = SimpleNamespace(model="D:/quant")
        # Normalized the way Exl3Model.__init__ stores it.
        model._loaded_model_path = str(Path("D:/quant").expanduser())
        model._reload_model = Mock()
        module = linear(out_features=8, out_unpadded=8, trim=False)
        model._allocate_lora_slot(module)
        module.lora_a_tensors[model._lora_key].fill_(1.0)
        model._layer_modules = [{"attn.o_proj": [module]}]

        model.reset_model()

        model._reload_model.assert_not_called()
        self.assertFalse(module.lora_a_tensors[model._lora_key].any())

    def test_swapped_model_is_reloaded(self) -> None:
        # main.py's --evaluate-model path sets settings.model and calls
        # reset_model(); the evaluated model must actually be loaded.
        model = bare_backend()
        model.settings = SimpleNamespace(model="D:/other-quant")
        # Normalized the way Exl3Model.__init__ stores it.
        model._loaded_model_path = str(Path("D:/quant").expanduser())
        model._reload_model = Mock()

        model.reset_model()

        model._reload_model.assert_called_once()


if __name__ == "__main__":
    unittest.main()
