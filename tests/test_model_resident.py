# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

import unittest

import torch

from heretic.model import check_model_resident


class CheckModelResidentTests(unittest.TestCase):
    def test_accepts_resident_weights(self) -> None:
        check_model_resident(torch.nn.Linear(4, 4))  # ty:ignore[invalid-argument-type]

    def test_rejects_offloaded_weights(self) -> None:
        model = torch.nn.Sequential(torch.nn.Linear(4, 4), torch.nn.Linear(4, 4))
        model[1].to("meta")

        with self.assertRaises(Exception) as caught:
            check_model_resident(model)  # ty:ignore[invalid-argument-type]

        message = str(caught.exception)
        self.assertIn("2 weights", message)
        self.assertIn("1.weight", message)


if __name__ == "__main__":
    unittest.main()
