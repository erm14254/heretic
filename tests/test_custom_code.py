# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

import inspect
import unittest
from types import SimpleNamespace

from isolated_settings import IsolatedSettings
from transformers.generation import GenerationMixin

from heretic.model import Model, adapt_legacy_cache_argument

LIBRARY_USES_CACHE_NAME = (
    "cache"
    in inspect.signature(GenerationMixin.prepare_inputs_for_generation).parameters
)


class SettingsTests(unittest.TestCase):
    def test_trust_remote_code_is_off_by_default(self) -> None:
        self.assertFalse(IsolatedSettings(model="m").trust_remote_code)


class TrustRemoteCodeTests(unittest.TestCase):
    def make_model(self, trust_remote_code: bool) -> Model:
        # Only the attributes trust_remote_code_for reads; nothing is loaded.
        model = object.__new__(Model)
        model.settings = SimpleNamespace(trust_remote_code=trust_remote_code)  # ty:ignore[invalid-assignment]
        model.trusted_models = set()
        return model

    def test_lets_transformers_ask_when_disabled(self) -> None:
        self.assertIsNone(self.make_model(False).trust_remote_code_for("m"))

    def test_trusts_when_enabled(self) -> None:
        self.assertTrue(self.make_model(True).trust_remote_code_for("m"))

    def test_remembers_models_the_user_agreed_to(self) -> None:
        model = self.make_model(False)
        model.trusted_models.add("m")

        self.assertTrue(model.trust_remote_code_for("m"))
        self.assertIsNone(model.trust_remote_code_for("other"))


@unittest.skipUnless(
    LIBRARY_USES_CACHE_NAME, "Transformers still passes the cache as past_key_values"
)
class AdaptLegacyCacheArgumentTests(unittest.TestCase):
    def test_passes_the_cache_under_its_old_name(self) -> None:
        class Legacy:
            def prepare_inputs_for_generation(
                self, input_ids, past_key_values=None, **kwargs
            ):
                return {"past_key_values": past_key_values, **kwargs}

        adapt_legacy_cache_argument(Legacy())  # ty:ignore[invalid-argument-type]
        inputs = Legacy().prepare_inputs_for_generation("ids", cache="C", x=1)

        self.assertEqual(inputs, {"past_key_values": "C", "x": 1})

    def test_adapts_only_once(self) -> None:
        class Legacy:
            def prepare_inputs_for_generation(
                self, input_ids, past_key_values=None, **kwargs
            ):
                return {}

        adapt_legacy_cache_argument(Legacy())  # ty:ignore[invalid-argument-type]
        adapted = Legacy.prepare_inputs_for_generation
        adapt_legacy_cache_argument(Legacy())  # ty:ignore[invalid-argument-type]

        self.assertIs(Legacy.prepare_inputs_for_generation, adapted)

    def test_leaves_current_code_alone(self) -> None:
        class Current:
            def prepare_inputs_for_generation(self, input_ids, cache=None, **kwargs):
                return {}

        original = Current.prepare_inputs_for_generation
        adapt_legacy_cache_argument(Current())  # ty:ignore[invalid-argument-type]

        self.assertIs(Current.prepare_inputs_for_generation, original)


if __name__ == "__main__":
    unittest.main()
