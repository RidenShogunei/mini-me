"""Synthetic histories, adapter validation and local UI input checks."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

from mini_me.demo.__main__ import Engine, Handler, LocalServer, chat_options, validate_request
from mini_me.demo.prompts import V8_ROLE, prompt_ids
from mini_me.sft.context_report import history_echo
from mini_me.sft.multiturn import fitted_prompt, read_context


def message(role, content):
    return {"role": role, "content": content}


class ContextTests(unittest.TestCase):
    def test_v8_includes_evidence_once_without_mutating_chat(self):
        tok = Mock()
        tok.apply_chat_template.return_value = {"input_ids": [4, 2]}
        rows = [message("system", "合成证据"), message("user", "问题")]
        self.assertEqual(prompt_ids(tok, rows, v8=True, thinking=False, protection=True), [4, 2])
        tok.apply_chat_template.assert_called_once_with(
            [message("system", V8_ROLE + "\n合成证据"), rows[1]],
            tokenize=True, add_generation_prompt=True, enable_thinking=False)
        self.assertEqual(rows[0]["content"], "合成证据")

    def test_v8_merges_history_repair_and_memory_in_one_system_turn(self):
        tok = Mock()
        tok.apply_chat_template.return_value = [1]
        rows = [message("system", "修复提示"), message("system", "记忆"), message("user", "追问")]
        prompt_ids(tok, rows, v8=True, thinking=False, protection=True)
        prompt = tok.apply_chat_template.call_args.args[0]
        self.assertEqual(prompt, [message("system", V8_ROLE + "\n修复提示\n记忆"), rows[-1]])

    def test_v8_requires_its_own_base_and_weights(self):
        with tempfile.TemporaryDirectory() as tmp:
            engine = Engine(Path(tmp) / "sft")
            for folder in (engine.root / "Qwen3-4B", engine.root / "qlora-v8", engine.v8_base):
                folder.mkdir(parents=True)
            (engine.root / "Qwen3-4B" / "config.json").touch()
            for name in ("run.json", "adapter_model.safetensors", "adapter_config.json"):
                (engine.root / "qlora-v8" / name).touch()
            self.assertNotIn("v8", engine.available())
            (engine.v8_base / "config.json").touch()
            self.assertIn("v8", engine.available())

    def test_v8_switches_are_independent_and_chat_only(self):
        req = dict(models=["v8"], messages=[message("user", "明天呢")])
        validate_request(req, ["v8"])
        self.assertEqual(chat_options(req), (True, True, True))
        for key in ("thinking", "protection"):
            with self.assertRaises(ValueError):
                chat_options(dict(req, **{key: "false"}))
        self.assertEqual(chat_options(dict(req, thinking=False)), (True, False, True))
        self.assertEqual(chat_options(dict(req, protection=False)), (True, True, False))
        self.assertEqual(chat_options(dict(req, models=["v6"])), (True, False, True))
        self.assertEqual(chat_options(dict(req, models=["v5", "v6"])), (False, False, False))
        with self.assertRaises(ValueError):
            chat_options(dict(req, models=["v7"], thinking=True))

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
