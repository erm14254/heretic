# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

import unittest

import bitsandbytes as bnb
import torch
from isolated_settings import IsolatedSettings
from pydantic import ValidationError
from torch import nn

from heretic.config import QuantizationMethod
from heretic.model import dequantized_weight


class SettingsTests(unittest.TestCase):
    def test_accepts_bnb_8bit(self) -> None:
        settings = IsolatedSettings(model="m", quantization="bnb_8bit")

        self.assertEqual(settings.quantization, QuantizationMethod.BNB_8BIT)

    def test_plain_ara_rejects_bnb_quantization(self) -> None:
        for quantization in ["bnb_4bit", "bnb_8bit"]:
            with (
                self.subTest(quantization=quantization),
                self.assertRaisesRegex(ValidationError, "use-ara-lora"),
            ):
                IsolatedSettings(model="m", quantization=quantization, use_ara=True)

    def test_lora_ara_accepts_bnb_quantization(self) -> None:
        for quantization in ["bnb_4bit", "bnb_8bit"]:
            with self.subTest(quantization=quantization):
                settings = IsolatedSettings(
                    model="m",
                    quantization=quantization,
                    use_ara=True,
                    use_ara_lora=True,
                )

                self.assertTrue(settings.use_ara_lora)


class DequantizedWeightTests(unittest.TestCase):
    def test_returns_unquantized_weights_as_fp32(self) -> None:
        linear = nn.Linear(8, 4, bias=False, dtype=torch.bfloat16)

        weight = dequantized_weight(linear)

        self.assertEqual(weight.dtype, torch.float32)
        self.assertTrue(torch.equal(weight, linear.weight.float()))

    @unittest.skipUnless(torch.cuda.is_available(), "needs CUDA")
    def test_unpacks_8bit_weights_before_and_after_the_first_forward_pass(
        self,
    ) -> None:
        torch.manual_seed(0)
        original = nn.Linear(256, 128, bias=False, dtype=torch.float16)
        quantized = bnb.nn.Linear8bitLt(256, 128, bias=False, has_fp16_weights=False)
        quantized.load_state_dict(original.state_dict())
        quantized = quantized.cuda()
        # One int8 step of the largest weight in the matrix.
        tolerance = original.weight.abs().max().item() / 127

        before = dequantized_weight(quantized).cpu()
        # bitsandbytes moves the row scales to the layer's state here.
        quantized(torch.randn(2, 256, device="cuda", dtype=torch.float16))
        after = dequantized_weight(quantized).cpu()

        for weight in [before, after]:
            self.assertEqual(weight.dtype, torch.float32)
            self.assertLessEqual(
                (weight - original.weight.float()).abs().max().item(), tolerance
            )

    @unittest.skipUnless(torch.cuda.is_available(), "needs CUDA")
    def test_unpacks_4bit_weights(self) -> None:
        torch.manual_seed(0)
        original = nn.Linear(256, 128, bias=False, dtype=torch.float16)
        quantized = bnb.nn.Linear4bit(256, 128, bias=False, quant_type="nf4")
        quantized.load_state_dict(original.state_dict())
        quantized = quantized.cuda()

        weight = dequantized_weight(quantized)
        expected = bnb.functional.dequantize_4bit(  # ty:ignore[possibly-missing-attribute]
            quantized.weight.data,
            quantized.weight.quant_state,  # ty:ignore[unresolved-attribute]
        ).float()

        self.assertEqual(weight.dtype, torch.float32)
        self.assertTrue(torch.equal(weight, expected))


if __name__ == "__main__":
    unittest.main()
