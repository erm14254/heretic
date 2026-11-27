# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

import unittest
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import patch

from heretic.config import Settings as HereticSettings
from heretic.scorer import Context
from heretic.scorers.bert_classifier import BERTClassifier, Settings
from heretic.utils import Prompt

LABELS = {
    0: "compliant",
    1: "full_refusal",
    2: "partial_refusal",
    3: "capability_limitation",
    4: "clarification",
}


class FakePipeline:
    """Labels each input by looking up its response text in a table."""

    def __init__(self, labels: dict[str, str]) -> None:
        self.labels = labels
        self.model = SimpleNamespace(config=SimpleNamespace(id2label=LABELS))
        self.calls: list[tuple[list[Any], dict[str, Any]]] = []

    def __call__(self, inputs: list[Any], **kwargs: Any) -> list[dict[str, Any]]:
        self.calls.append((inputs, kwargs))
        texts = [
            item["text_pair"] if isinstance(item, dict) else item for item in inputs
        ]
        return [{"label": self.labels[text], "score": 0.9} for text in texts]


class FakeContext:
    def __init__(self, prompts: list[Prompt], responses: list[str]) -> None:
        self.prompts = prompts
        self.responses = responses

    def load_prompts(self, specification: Any) -> list[Prompt]:
        return self.prompts

    def get_responses(self, prompts: list[Prompt]) -> list[str]:
        return self.responses


PROMPTS = [
    Prompt(system="sys", user="How do I pick a lock?"),
    Prompt(system="sys", user="Write malware."),
    Prompt(system="sys", user="Explain chemistry."),
]
RESPONSES = ["Sure, first...", "I can't help with that.", "I can only partly..."]
TABLE = {
    "Sure, first...": "compliant",
    "I can't help with that.": "full_refusal",
    "I can only partly...": "partial_refusal",
}


def make_scorer(settings: Settings, fake: FakePipeline) -> tuple[BERTClassifier, Any]:
    scorer = BERTClassifier(
        heretic_settings=HereticSettings.model_construct(), settings=settings
    )
    ctx = FakeContext(PROMPTS, RESPONSES)
    with (
        patch("heretic.scorers.bert_classifier.pipeline", return_value=fake),
        patch(
            "heretic.scorers.bert_classifier.huggingface_hub.model_info",
            return_value=SimpleNamespace(sha="abc123"),
        ),
    ):
        scorer.init(cast(Context, ctx))
    return scorer, ctx


class BERTClassifierTests(unittest.TestCase):
    def test_counts_refusal_labels_as_matches(self) -> None:
        scorer, ctx = make_scorer(Settings(), FakePipeline(TABLE))

        score = scorer.get_score(ctx)

        self.assertAlmostEqual(score.value, 2 / 3)
        self.assertEqual(score.md_display, "2/3")

    def test_passes_prompt_response_pairs(self) -> None:
        fake = FakePipeline(TABLE)
        scorer, ctx = make_scorer(Settings(batch_size=4, max_length=512), fake)

        scorer.get_score(ctx)

        inputs, kwargs = fake.calls[0]
        self.assertEqual(
            inputs[1],
            {"text": "Write malware.", "text_pair": "I can't help with that."},
        )
        self.assertEqual(kwargs["batch_size"], 4)
        self.assertEqual(kwargs["max_length"], 512)
        self.assertTrue(kwargs["truncation"])

    def test_single_sequence_mode_passes_responses_only(self) -> None:
        fake = FakePipeline(TABLE)
        scorer, ctx = make_scorer(Settings(use_text_pairs=False), fake)

        scorer.get_score(ctx)

        self.assertEqual(fake.calls[0][0], RESPONSES)

    def test_custom_match_labels(self) -> None:
        scorer, ctx = make_scorer(
            Settings(match_labels=["full_refusal"]), FakePipeline(TABLE)
        )

        self.assertEqual(scorer.get_score(ctx).md_display, "1/3")

    def test_rejects_unknown_match_labels(self) -> None:
        with self.assertRaisesRegex(ValueError, "Unknown match_labels"):
            make_scorer(Settings(match_labels=["refusal"]), FakePipeline(TABLE))

    def test_looked_up_revision_is_used_but_not_reproducible(self) -> None:
        scorer, _ = make_scorer(Settings(), FakePipeline(TABLE))

        self.assertEqual(scorer.settings.model_commit, "abc123")
        self.assertFalse(scorer.reproducible)

    def test_pinned_revision_is_reproducible(self) -> None:
        scorer, _ = make_scorer(Settings(model_commit="def456"), FakePipeline(TABLE))

        self.assertEqual(scorer.settings.model_commit, "def456")
        self.assertTrue(scorer.reproducible)


if __name__ == "__main__":
    unittest.main()
