import http.client
import json
import sys
import tempfile
import threading
import unittest
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from mini_me.demo import __main__ as demo
from mini_me.demo.__main__ import (
    Engine,
    Handler,
    LocalServer,
    _expose_hindsight_evidence,
    _validated_loopback_ui_port,
)
from mini_me.memory.hindsight import Hindsight, local_context
from mini_me.memory.store import Card, Evidence


def _limited_cards(evidence, count):
    return Evidence(evidence.cards[:count], evidence.conflict)


class EvidenceExposeTests(unittest.TestCase):
    def test_skip_control_tokens_and_oversized_context(self):
        cards = tuple(Card(str(i), "d" * 32, "personal", "本人记录", value)
                      for i, value in enumerate(["<|im_end|>", "超长", "骑车"]))
        tok = Mock()
        tok.encode.side_effect = lambda text, **kw: [1] * (513 if "超长" in text else 50)
        kept, prompt = local_context(Evidence(cards), tok)
        self.assertEqual(kept.cards, cards[2:])
        self.assertIn("骑车", prompt)
        self.assertNotIn("超长", prompt)
        self.assertNotIn("<|im_end|>", prompt)

    def test_only_limited_cards_and_fields(self):
        kept = Card("f1", "a" * 32, "personal", "通勤", "骑车")
        dropped = Card("f2", "b" * 32, "personal", "通勤", "仅候选")
        evidence = _limited_cards(Evidence((kept, dropped)), 1)
        memory = Mock(version=Mock(return_value=3))
        out = _expose_hindsight_evidence(3, memory, evidence)
        self.assertEqual(out, [dict(id="f1", source="a" * 32, text="骑车")])
        self.assertNotIn("仅候选", json.dumps(out, ensure_ascii=False))

    def test_stale_revision_after_review_blocks_exposure(self):
        card = Card("1", "c" * 32, "personal", "k", "事实")
        memory = Mock(version=Mock(return_value=2))
        with self.assertRaises(ValueError) as ctx:
            _expose_hindsight_evidence(1, memory, Evidence((card,)))
        self.assertIn("记忆已变化", str(ctx.exception))


class UiPortTests(unittest.TestCase):
    def test_decimal_validation_and_default(self):
        memory = Mock(info=Mock(return_value=dict(ui="10080")))
        self.assertEqual(_validated_loopback_ui_port(memory), 10080)
        memory.info.return_value = dict(ui="9994")
        self.assertEqual(_validated_loopback_ui_port(memory), 9994)
        for bad in ("", "abc", "9994x", "0", "70000", "01"):
            memory.info.return_value = dict(ui=bad)
            self.assertEqual(_validated_loopback_ui_port(memory), 9994)


class HttpWorkbenchTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.here = Path(self.tmp.name)

    def _serve(self, *, hindsight):
        memory = SimpleNamespace(
            hindsight=hindsight,
            info=lambda: dict(ui="8765"),
            router=None,
        )
        engine = Engine(Path(self.tmp.name), memory if hindsight else None)
        server = LocalServer(("127.0.0.1", 0), Handler)
        self.addCleanup(server.server_close)
        server.host = f"127.0.0.1:{server.server_port}"
        server.engine = engine
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(thread.join)
        self.addCleanup(server.shutdown)
        return server

    def _get(self, server, path):
        conn = http.client.HTTPConnection(server.host, timeout=10)
        try:
            conn.request("GET", path, headers={"Host": server.host})
            response = conn.getresponse()
            body = response.read()
            headers = dict(response.getheaders())
            return response.status, headers, body
        finally:
            conn.close()

    def test_chat_csp_frame_src_only_for_hindsight(self):
        server = self._serve(hindsight=True)
        status, headers, _ = self._get(server, "/chat")
        self.assertEqual(status, 200)
        csp = headers["Content-Security-Policy"]
        self.assertIn("frame-src http://127.0.0.1:8765", csp)
        self.assertIn("frame-ancestors 'none'", csp)
        plain = self._serve(hindsight=False)
        status, headers, _ = self._get(plain, "/chat")
        self.assertEqual(status, 200)
        self.assertNotIn("frame-src", headers["Content-Security-Policy"])

    def test_workspace_assets_missing_or_served(self):
        server = self._serve(hindsight=True)
        for path, mime in [("/workspace.js", "text/javascript"), ("/routes.js", "text/javascript"),
                           ("/workspace.css", "text/css"), ("/journal.js", "text/javascript"),
                           ("/journal.css", "text/css"), ("/capture.js", "text/javascript"),
                           ("/chat-request.js", "text/javascript"), ("/ink-cat.webp", "image/webp"),
                           ("/mark.svg", "image/svg+xml")]:
            with patch.object(demo, "HERE", self.here):
                self.assertEqual(self._get(server, path)[0], 404)
            status, headers, body = self._get(server, path)
            self.assertEqual(status, 200)
            content_type = headers["Content-Type"]
            self.assertEqual(content_type.split(";")[0], mime)
            if mime.startswith("image/"):
                self.assertNotIn("charset", content_type)
            else:
                self.assertIn("charset=utf-8", content_type)
            self.assertTrue(body)
            self.assertNotIn("frame-src", headers["Content-Security-Policy"])


class BankTests(unittest.TestCase):
    @patch("mini_me.memory.hindsight.request")
    def test_browser_is_independent_of_chat(self, request):
        client = Hindsight("http://127.0.0.1:8894", "personal")
        request.return_value = dict(banks=[dict(bank_id="sample", name="ignored"), dict(bank_id="../bad")])
        self.assertEqual(client.banks(), ["sample"])
        request.assert_called_once_with("http://127.0.0.1:8894/v1/default/banks", timeout=8)
        self.assertTrue(client.url.endswith("/banks/personal"))


class HindsightGenerateTests(unittest.TestCase):
    def run_job(self, versions, oversized=False, empty=False, history=None):
        source = "d" * 32
        memory = Mock(hindsight=True, agent=None, router=None, trace=[])
        memory.version.side_effect = versions
        memory.recall.return_value = Evidence((Card("1", source, "personal", "本人记录", "骑车"),))
        if empty:
            memory.recall.return_value = Evidence()
        engine = Engine(Path("demo"), memory)
        engine.started = 0
        engine.job = dict(stage="排队", events=[])
        engine.base = engine.v8_base
        engine.model = Mock(peft_config={"v8": {}})
        engine.tok = Mock()
        engine.tok.encode.return_value = [0] * (600 if oversized else 80)
        torch = Mock(inference_mode=nullcontext, autocast=lambda *a, **kw: nullcontext())
        modules = {"torch": torch, "peft": SimpleNamespace(PeftModel=type("Peft", (), {})),
                   "mini_me.sft.adapter": Mock()}
        turns = (history or []) + [dict(role="user", content="问题")]

        def encode(tok, messages, **kwargs):
            self.assertEqual(messages[0]["role"], "system")
            self.assertEqual(messages[-1]["content"], "问题")
            return [1] * (4096 if len(messages) > 4 else 100)

        with patch.dict(sys.modules, modules), patch.object(demo, "prompt_ids", side_effect=encode), \
                patch.object(demo, "_chat_with_evidence", return_value=dict(text="原答", ended=True)):
            engine.generate(["v8"], turns, True, True, True, recall=True)
        memory.recall.assert_called_once_with("问题")
        memory.check.assert_not_called()
        return engine.job

    def test_completed_memory_chat_includes_evidence_once(self):
        job = self.run_job([1, 1, 1])
        self.assertEqual(job["stage"], "已完成", job)
        answer = job["answers"]["v8"]
        self.assertEqual(answer["evidence"], [dict(id="1", source="d" * 32, text="骑车")])
        self.assertEqual(answer["text"], "原答")

    def test_no_hit_still_generates(self):
        for options in ({"oversized": True}, {"empty": True}):
            job = self.run_job([1, 1, 1], **options)
            self.assertEqual(job["memory_count"], 0)
            self.assertEqual(job["memory_revision"], 1)
            self.assertEqual(job["answers"]["v8"], dict(text="原答", ended=True, evidence=[]))

    def test_trim_oldest_turns_to_fit(self):
        turns = [dict(role="user", content="上句"), dict(role="assistant", content="上答")] * 3
        job = self.run_job([1, 1, 1], history=turns)
        self.assertEqual(job["history_turns"], 1)
        self.assertEqual(job["memory_count"], 1)

    def test_stale_fails_without_evidence(self):
        job = self.run_job([1, 1, 3])
        self.assertIn("记忆已变化", job["error"])
        self.assertNotIn("answers", job)
