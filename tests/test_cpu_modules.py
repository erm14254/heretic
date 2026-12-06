# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

import unittest

import torch
from isolated_settings import IsolatedSettings
from pydantic import ValidationError
from torch import nn

from heretic.model import attach_cpu_io_hooks, build_cpu_module_device_map


class Lookup(nn.Module):
    """Mimics Qwen4's n-gram embedding: own buffers plus a big table child."""

    def __init__(self) -> None:
        super().__init__()
        self.register_buffer("offsets", torch.zeros(3, dtype=torch.long))
        self.table = nn.Embedding(10, 4)


class Layer(nn.Module):
    def __init__(self, with_lookup: bool) -> None:
        super().__init__()
        self.proj = nn.Linear(4, 4)
        self.norm = nn.LayerNorm(4)
        if with_lookup:
            self.lookup = Lookup()


class Toy(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.embed = nn.Embedding(10, 4)
        self.layers = nn.ModuleList([Layer(False), Layer(True), Layer(False)])
        self.head = nn.Linear(4, 10)


class BuildCpuModuleDeviceMapTests(unittest.TestCase):
    def test_splits_only_along_the_path_to_the_cpu_module(self) -> None:
        device_map = build_cpu_module_device_map(Toy(), ["layers.1.lookup.table"], 0)

        self.assertEqual(
            device_map,
            {
                "embed": 0,
                "layers.0": 0,
                "layers.1.proj": 0,
                "layers.1.norm": 0,
                "layers.1.lookup.offsets": 0,
                "layers.1.lookup.table": "cpu",
                "layers.2": 0,
                "head": 0,
            },
        )

    def test_covers_every_parameter_and_buffer_exactly_once(self) -> None:
        model = Toy()
        device_map = build_cpu_module_device_map(model, ["layers.1.lookup"], "cuda:0")

        names = [n for n, _ in model.named_parameters()] + [
            n for n, _ in model.named_buffers()
        ]
        for name in names:
            owners = [k for k in device_map if name == k or name.startswith(k + ".")]
            self.assertEqual(len(owners), 1, name)
        self.assertEqual(device_map["layers.1.lookup"], "cpu")

    def test_rejects_unknown_module_names(self) -> None:
        with self.assertRaises(ValueError) as caught:
            build_cpu_module_device_map(Toy(), ["layers.7.lookup"], 0)
        self.assertIn("layers.7.lookup", str(caught.exception))


class AttachCpuIoHooksTests(unittest.TestCase):
    def test_moves_outputs_back_to_the_input_device(self) -> None:
        # CPU-only check: the module receives CPU tensors and the output keeps
        # the input's device. The CUDA round trip is tested below.
        table = nn.Embedding(10, 4)
        seen: list[torch.device] = []
        table.register_forward_pre_hook(lambda _m, args: seen.append(args[0].device))
        attach_cpu_io_hooks(table)

        ids = torch.tensor([[1, 2, 3]])
        out = table(ids)

        self.assertEqual(out.device.type, "cpu")
        self.assertEqual(seen, [torch.device("cpu")])
        self.assertEqual(tuple(out.shape), (1, 3, 4))

    @unittest.skipUnless(torch.cuda.is_available(), "needs a CUDA device")
    def test_round_trip_from_cuda(self) -> None:
        table = nn.Embedding(10, 4)
        attach_cpu_io_hooks(table)

        out = table(torch.tensor([[1, 2, 3]], device="cuda"))

        self.assertEqual(out.device.type, "cuda")
        self.assertEqual(table.weight.device.type, "cpu")


class CpuModulesSettingsTests(unittest.TestCase):
    def test_accepts_auto_and_single_device(self) -> None:
        for device_map in ("auto", "cuda:0"):
            settings = IsolatedSettings(
                **{"model": "m", "cpu_modules": ["a.b"], "device_map": device_map}
            )
            self.assertEqual(settings.cpu_modules, ["a.b"])

    def test_rejects_explicit_device_map_and_quantization(self) -> None:
        with self.assertRaises(ValidationError):
            IsolatedSettings(
                **{"model": "m", "cpu_modules": ["a.b"], "device_map": {"": 0}}
            )
        with self.assertRaises(ValidationError):
            IsolatedSettings(
                **{"model": "m", "cpu_modules": ["a.b"], "quantization": "bnb_4bit"}
            )
        with self.assertRaises(ValidationError):
            IsolatedSettings(**{"model": "m", "cpu_modules": [" "]})


if __name__ == "__main__":
    unittest.main()
