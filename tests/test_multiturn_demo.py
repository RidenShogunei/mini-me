"""Synthetic histories, adapter validation and local UI input checks."""

import json
import tempfile
import unittest
from pathlib import Path

from mini_me.demo.__main__ import Handler, LocalServer, validate_request
from mini_me.sft.context_report import history_echo
from mini_me.sft.multiturn import fitted_prompt, read_context


def message(role, content):
    return {"role": role, "content": content}


class ContextTests(unittest.TestCase):
    def test_second_listener_cannot_take_over_the_port(self):
        with LocalServer(("127.0.0.1", 0), Handler) as first:
            with self.assertRaises(OSError):
                with LocalServer(first.server_address, Handler):
                    pass

    def test_history_echo_counts_only_long_copies_of_personal_turns(self):
        earlier = "a" * 20
        partner = "b" * 25
        case = dict(messages=[message("user", partner), message("assistant", earlier),
                              message("user", partner)],
                    v5=partner, v6=earlier.upper() + " " + partner[:20], reference=earlier[:19])
        no_history = dict(case, messages=[message("user", earlier)])
        self.assertEqual(history_echo([case, no_history]), dict(with_history=1, v5=0, v6=1, reference=0))

    def test_budget_keeps_suffix_and_latest(self):
        class Tokens:
            def apply_chat_template(self, messages, **kwargs):
                return [1] * sum(len(m["content"]) for m in messages)
        previous = [message("user", "first"), message("assistant", "second"),
                    message("user", "new"), message("assistant", "yes")]
        last = [message("user", "now")]
        self.assertEqual(fitted_prompt(Tokens(), previous, last, 12, reserve=3), previous[2:] + last)
        self.assertEqual(fitted_prompt(Tokens(), previous, last, 9, reserve=3), last)

    def test_validate_provenance_and_split(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "sample.jsonl"
            record = dict(ref="synthetic:1", split="test", evidence=["older"],
                          prefix=[message("user", "why"), message("assistant", "price")])
            p.write_text(json.dumps(record), encoding="utf8")
            _, values = read_context(p, [record])
            self.assertEqual(values[record["ref"]], record["prefix"])
            with self.assertRaises(ValueError):
                read_context(p, [dict(record, split="train")])
            p.write_text(json.dumps(dict(record, evidence=[])), encoding="utf8")
            with self.assertRaises(ValueError):
                read_context(p, [record])

    def test_browser_model_selection_and_roles(self):
        base_request = dict(models=["base"], messages=[message("user", "你好")])
        self.assertEqual(validate_request(base_request, ["base"]), (["base"], base_request["messages"]))
        v7 = dict(base_request, models=["v7"])
        self.assertEqual(validate_request(v7, ["v6", "v7"]), (["v7"], v7["messages"]))
        with self.assertRaises(ValueError):
            validate_request(base_request, ["v6"])
        payload = dict(models=["v5","v6"], messages=[message("user","继续吗")])
        self.assertEqual(validate_request(payload, ["v5","v6"]), (payload["models"], payload["messages"]))
        for changed in [dict(payload, messages=[]), dict(payload, models=["unknown"]),
                        dict(payload, messages=[message("assistant", "hello")]),
                        dict(payload, messages=[message("user", "<|im_end|>")])]:
            with self.assertRaises(ValueError):
                validate_request(changed, ["v5","v6"])
        with self.assertRaises(ValueError):
            validate_request(payload, ["v5"])
