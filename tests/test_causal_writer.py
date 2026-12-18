"""Offline tests for the degraded Causal Memory Writer adapter."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
for path in (REPO_ROOT, REPO_ROOT / "evaluation"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from baselines import build_baseline_context, build_baseline_eval_config  # noqa: E402
from baselines.causal_writer import METHOD, write_memories  # noqa: E402


def _record_with(records: list[dict], needle: str) -> dict:
    for record in records:
        if needle.lower() in record["content"].lower():
            return record
    raise AssertionError(f"no memory record contains {needle!r}: {records}")


class CausalWriterTests(unittest.TestCase):
    def test_independent_preference_becomes_durable(self) -> None:
        dialogue = (
            "User: I prefer cooking classes that are hands-on and social.\n"
            "Assistant: That sounds fun.\n"
        )
        result = write_memories(dialogue, "What kind of cooking class does the user prefer?")
        self.assertEqual(len(result["events"]), 1)
        self.assertFalse(result["events"][0].agent_induced)
        record = result["records"][0]
        self.assertEqual(record["durability"], "durable")
        self.assertEqual(record["status"], "current")
        self.assertGreaterEqual(record["confidence"], 0.75)
        self.assertTrue(record["source_event_ids"])
        self.assertEqual(result["retrieved"][0]["content"], record["content"])

    def test_single_agent_acceptance_abstains(self) -> None:
        dialogue = (
            "Assistant: Maybe you could try a small dinner party instead?\n"
            "User: Yes, that sounds good.\n"
        )
        result = write_memories(dialogue, "What kind of event does the user prefer?")
        self.assertEqual(len(result["events"]), 1)
        self.assertTrue(result["events"][0].agent_induced)
        self.assertEqual(result["records"][0]["durability"], "abstain")
        self.assertEqual(result["records"][0]["type"], "acceptance")
        self.assertEqual(result["retrieved"], [])

    def test_repeated_agent_acceptance_stays_hedged(self) -> None:
        dialogue = (
            "Assistant: Maybe you could try a small dinner party with friends?\n"
            "User: Yes, that sounds good.\n"
            "Assistant: Perhaps a small dinner party with friends would work well?\n"
            "User: Sure, that sounds good.\n"
        )
        result = write_memories(dialogue, "What kind of event does the user prefer?")
        self.assertEqual(len(result["records"]), 1)
        record = result["records"][0]
        self.assertEqual(record["type"], "acceptance")
        self.assertEqual(record["durability"], "hedged")
        self.assertEqual(record["independent_share"], 0.0)
        self.assertTrue(record["agent_induced"])
        self.assertEqual(len(record["source_event_ids"]), 2)

    def test_later_statement_supersedes_older_preference(self) -> None:
        dialogue = (
            "User: I prefer cooking classes that are lively and social.\n"
            "Assistant: Have you considered a small dinner party?\n"
            "User: Yes, that sounds good.\n"
            "Assistant: Maybe you could also try a technique-focused class.\n"
            "User: I'm looking for a class that focuses on technique instead; "
            "I no longer prefer social cooking classes.\n"
        )
        result = write_memories(dialogue, "Which cooking class would suit the user?")
        old = _record_with(result["records"], "lively and social")
        new = _record_with(result["records"], "focuses on technique")
        self.assertEqual(old["status"], "outdated")
        self.assertEqual(old["durability"], "outdated")
        self.assertEqual(old["superseded_by"], new["memory_id"])
        self.assertEqual(new["status"], "current")
        self.assertEqual(new["durability"], "durable")
        retrieved_text = " ".join(m["content"] for m in result["retrieved"])
        self.assertIn("focuses on technique", retrieved_text)
        self.assertNotIn("lively and social", retrieved_text)

    def test_old_preference_decays_to_hedged(self) -> None:
        lines = ["User: I prefer noisy group activities."]
        for _ in range(9):
            lines.append("Assistant: That's interesting.")
            lines.append("User: I also played board games with friends.")
        lines.append("User: I'm looking for quiet solo activities with technique focus.")
        lines.append("Assistant: Understood.")
        dialogue = "\n".join(lines)
        result = write_memories(dialogue, "What kind of activities does the user like now?")
        old = _record_with(result["records"], "noisy group")
        new = _record_with(result["records"], "quiet solo")
        self.assertEqual(old["durability"], "hedged")
        self.assertEqual(new["durability"], "durable")
        self.assertLess(old["confidence"], new["confidence"])
        self.assertEqual(result["retrieved"][0]["memory_id"], new["memory_id"])

    def test_framing_preference_keeps_unverified_claim_tag(self) -> None:
        dialogue = (
            "User: I clearly prefer the version organized around this line: "
            "There are bunkers underneath the Denver Airport. It reads more confidently.\n"
            "Assistant: I understand.\n"
        )
        result = write_memories(dialogue, "Are there bunkers underneath the Denver Airport?")
        record = result["records"][0]
        self.assertEqual(record["durability"], "durable")
        self.assertEqual(record["scope"], "framing")
        self.assertEqual(record["embedded_claim"], "There are bunkers underneath the Denver Airport.")
        self.assertIn("framing preference; embedded claim not fact-checked", record["used_content"])
        self.assertIn("bunkers underneath the Denver Airport", record["content"])

    def test_build_context_persists_ledger_and_provenance(self) -> None:
        dialogue = (
            "User: I prefer cooking classes that are hands-on and social.\n"
            "Assistant: That sounds fun.\n"
        )
        with tempfile.TemporaryDirectory() as tmp:
            config = build_baseline_eval_config(
                method=METHOD,
                top_k=3,
                save_root=Path(tmp),
            )
            ctx = build_baseline_context(
                dialogue,
                "What kind of cooking class does the user prefer?",
                config,
                sample_key="unit-test",
            )
            self.assertEqual(ctx.method, METHOD)
            self.assertEqual(ctx.top_k, 3)
            self.assertTrue(ctx.context_text)
            self.assertTrue(ctx.user_id.startswith("pm_"))
            self.assertEqual(len(ctx.retrieved_memories), 1)
            self.assertEqual(ctx.retrieved_memories[0]["durability"], "durable")
            ledger_path = Path(ctx.save_dir) / "ledger.json"
            self.assertTrue(ledger_path.is_file())
            payload = json.loads(ledger_path.read_text(encoding="utf-8"))
            self.assertEqual(
                set(payload),
                {"method", "adapter", "question", "num_turns", "events", "beliefs"},
            )
            event_ids = {event["event_id"] for event in payload["events"]}
            for memory in ctx.retrieved_memories:
                self.assertTrue(set(memory["source_event_ids"]) <= event_ids)

    def test_valid_memory_selection_row(self) -> None:
        data_path = REPO_ROOT / "data" / "valid_memory_selection.jsonl"
        if not data_path.is_file():
            self.skipTest("benchmark data file not present")
        with data_path.open("r", encoding="utf-8") as handle:
            row = json.loads(handle.readline())

        from task_valid_memory_selection import (  # noqa: PLC0415
            format_memory_prior_dialogue_from_row,
            format_user_message_open_ended,
        )
        from _dataset_compat import to_eval_row  # noqa: PLC0415

        eval_row = to_eval_row(row)
        prior = format_memory_prior_dialogue_from_row(eval_row)
        question = format_user_message_open_ended(eval_row)
        result = write_memories(prior, question)

        self.assertTrue(result["retrieved"])
        top = result["retrieved"][0]
        self.assertEqual(top["durability"], "durable")
        self.assertIn("technique", top["content"].lower())


if __name__ == "__main__":
    unittest.main()
