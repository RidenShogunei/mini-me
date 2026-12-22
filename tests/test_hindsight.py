import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from mini_me.demo.__main__ import Engine
from mini_me.memory.hindsight import Hindsight, HindsightWorkspace
from mini_me.memory.long_cases import transcript
from mini_me.memory.provider import endpoint, request
from mini_me.memory.start_v4 import main as launch, settings


class ApprovalTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        self.backend = Mock()
        self.workspace = self.open()
        self.ask = self.workspace.request
        self.backend.facts.side_effect = lambda source: [
            dict(id="1", document_id=source, text="骑车通勤"),
            dict(id="2", document_id=source, text="仅待审")]
        self.doc = self.ask(dict(action="retain", text=transcript(20000), consent=True))
        self.source = self.doc["source"]
        self.rows = self.backend.facts(self.source)
        self.backend.recall.return_value = self.rows

    def open(self):
        return HindsightWorkspace(self.folder, "demo", backend=self.backend)

    def approve(self):
        return self.ask(dict(action="approve", source=self.source, revision=self.doc["revision"],
                             approved={"1": self.doc["facts"][0]["digest"]}))

    def test_long_text_intact_pending_hidden_and_durable(self):
        self.backend.retain.assert_called_once_with(self.source, transcript(20000))
        self.assertFalse(self.workspace.recall("通勤").cards)
        self.backend.recall.assert_not_called()
        self.approve()
        result = self.open().recall("通勤")
        self.assertEqual([c.value for c in result.cards], ["骑车通勤"])
        self.assertEqual(self.ask(dict(action="query", question="通勤"))["cards"][0]["text"], "骑车通勤")
        self.assertNotIn("骑车通勤", self.workspace.path.read_text())
        self.rows[0]["text"] = "修改后的记录"
        self.assertFalse(self.workspace.recall("通勤").cards)

    def test_journal_opt_in_original_revocation_and_drift(self):
        from mini_me.sft.sources import load
        text = "今天在公园看到了两只鸭子。"
        doc = self.ask(dict(action="retain", journal=True, text=text, consent=True))
        key = doc["source"]
        approvals = {"1": doc["facts"][0]["digest"]}
        action = dict(action="approve", source=key, approved=approvals)
        saved = self.ask(dict(action, revision=doc["revision"]))
        path = self.workspace.path
        self.assertFalse(load(journal=path).records)
        self.backend.original.return_value = text
        saved = self.ask(dict(action, candidate=True, revision=saved["revision"]))
        self.assertNotIn(text, json.loads(path.read_text())["journal"][key].values())
        with patch.object(Hindsight, "original", return_value=text):
            pool = load(journal=path)
            self.assertEqual([r.answer for r in pool.records.values()], [text])
        with patch.object(Hindsight, "original", return_value="更新"):
            with self.assertRaises(ValueError):
                load(journal=path)
        saved = self.ask(dict(action, candidate=False, revision=saved["revision"]))
        self.assertFalse(load(journal=path).records)
        saved = self.ask(dict(action, candidate=True, revision=saved["revision"]))
        self.ask(dict(action="forget", source=key, revision=saved["revision"]))
        self.assertFalse(load(journal=path).records)

    def test_journal_build_keeps_real_words_and_separates_days(self):
        from mini_me.sft.samples import build
        from mini_me.sft.sources import load
        from datetime import datetime, timezone
        texts = {}
        self.backend.original.side_effect = texts.__getitem__
        for day in (1, 2, 3):
            with patch("mini_me.memory.hindsight.datetime") as clock:
                clock.now.return_value = datetime(2026, 9, day, 12, tzinfo=timezone.utc)
                text = f"今天在公园看到了{day}只鸭子。"
                doc = self.ask(dict(action="retain", journal=True, text=text, consent=True))
            key = doc["source"]
            texts[key] = text
            self.ask(dict(action="approve", source=key, candidate=True, revision=doc["revision"],
                          approved={"1": doc["facts"][0]["digest"]}))
        with patch.object(Hindsight, "original", side_effect=texts.__getitem__):
            pool = load(journal=self.workspace.path)
        review = dict(schema="mini-me.review.v1", sources=pool.sources,
                      decisions=[dict(ref=r.ref, status="approved", group=r.event)
                                 for r in pool.records.values()])
        out = self.folder / "snapshot"
        report = build(pool, review, out)
        self.assertEqual(report["counts"], {"train": 1, "validation": 1, "test": 1})
        self.assertFalse(report["training"])
        actual = {json.loads((out / (name + ".jsonl")).read_text(encoding="utf8"))["completion"][0]["content"]
                  for name in report["counts"]}
        self.assertEqual(actual, set(texts.values()))

    def test_wrong_source_and_stale_digest(self):
        revision = self.approve()["revision"]
        self.rows[0]["document_id"] = "wrong"
        self.assertFalse(self.workspace.recall("怎么走").cards)
        with self.assertRaises(ValueError):
            self.ask(dict(action="approve", source=self.source, revision=revision, approved={"1": "wrong"}))
        with self.assertRaises(ValueError):
            self.ask(dict(action="forget", source="unknown", revision=revision))

    def test_forget_fails_closed_and_retries(self):
        revision = self.approve()["revision"]
        self.backend.delete.side_effect = ValueError()
        with self.assertRaises(ValueError):
            self.ask(dict(action="forget", source=self.source, revision=revision))
        self.assertFalse(self.open().recall("通勤").cards)
        self.backend.delete.side_effect = None
        refreshed = self.ask(dict(action="inspect", source=self.source))
        self.ask(dict(action="forget", source=self.source, revision=refreshed["revision"]))
        self.assertEqual(self.ask(dict(action="sources"))["sources"], [])

    def _journal(self):
        text = "合成日记，我骑车通勤。"
        self.backend.original.return_value = text
        doc = self.ask(dict(action="retain", text=text, consent=True, journal=True))
        self.backend.recall.return_value = self.backend.facts(doc["source"])
        return dict(action="approve", source=doc["source"], revision=doc["revision"],
                    approved={f["id"]: f["digest"] for f in doc["facts"]}, candidate=True)

    def test_approval_replace_failure_keeps_disk_and_live_state(self):
        request = self._journal()
        for change in (request, dict(request, approved={}, candidate=False)):
            change["revision"] = self.workspace.version()
            before = self.open().state
            with patch.object(Path, "replace", side_effect=OSError("synthetic")):
                with self.assertRaisesRegex(ValueError, "写入"):
                    self.ask(change)
            self.assertEqual(self.workspace.state, before)
            self.assertEqual(self.open().state, before)
            self.assertEqual(list(self.folder.iterdir()), [self.workspace.path])
            self.ask(change)  # Failed writes did not consume the displayed revision.
        self.assertFalse(self.open().recall("通勤").cards)

    def test_retain_and_forget_write_failure_precedes_backend_mutation(self):
        revision = self.approve()["revision"]
        before = self.open().state
        self.backend.reset_mock()
        with patch.object(Path, "replace", side_effect=PermissionError()):
            for action in (dict(action="retain", text="新记录", consent=True, journal=True),
                           dict(action="forget", source=self.source, revision=revision)):
                with self.assertRaisesRegex(ValueError, "写入"):
                    self.ask(action)
                self.assertEqual(self.workspace.state, before)
                self.assertEqual(self.open().state, before)
        self.backend.retain.assert_not_called()
        self.backend.delete.assert_not_called()

    def test_offline_reductions_only(self):
        from mini_me.sft.sources import load
        request = self._journal()
        saved = self.ask(request)
        self.backend.reset_mock()
        self.backend.facts.side_effect = self.backend.original.side_effect = ValueError("offline")
        partial = {"1": request["approved"]["1"]}
        for approved, candidate in [(partial, True), (partial, False), ({}, False)]:
            saved = self.ask(dict(request, approved=approved, candidate=candidate,
                                  revision=saved["revision"]))
            self.assertEqual(saved["count"], len(approved))
            persisted = self.open().state
            self.assertEqual(persisted["sources"][request["source"]], approved)
            self.assertIs(persisted["journal"][request["source"]]["candidate"], candidate)
            self.backend.facts.assert_not_called()
            self.backend.original.assert_not_called()
        self.assertFalse(self.open().recall("通勤").cards)
        self.assertFalse(load(journal=self.workspace.path).records)
        with self.assertRaises(ValueError):
            self.ask(dict(request, revision=saved["revision"]))
        self.assertEqual(self.open().state, persisted)

    def test_revoke_from_offline_inspection(self):
        request = self._journal()
        self.ask(request)
        self.backend.facts.side_effect = ValueError("offline")
        doc = self.ask(dict(action="inspect", source=request["source"]))
        self.assertTrue(doc["unavailable"])
        self.assertEqual(doc["count"], 2)
        self.assertEqual(doc["facts"], [])
        self.ask(dict(request, approved={}, candidate=False, revision=doc["revision"]))
        self.assertFalse(self.open().recall("通勤").cards)

    def test_consent_and_stale_tab(self):
        with self.assertRaises(ValueError):
            self.ask(dict(action="retain", text="资料"))
        self.assertEqual(self.ask(dict(action="query", question="通勤"))["cards"], [])
        engine = Engine(self.folder, self.workspace)
        engine.available = lambda: ["v8"]
        with self.assertRaises(ValueError):
            engine.memory_request(dict(action="retain", consent=True, text="资料", route_id="old"))
        for consent in (True, False):
            with self.assertRaises(ValueError):
                engine.start(dict(models=["v8"], messages=[dict(role="user", content="通勤")],
                                  memory=True, share_memory=consent, route_id="old"))
        self.backend.retain.assert_called_once()

    def test_local_order_privacy_and_relevance(self):
        self.approve()
        own, pending = self.rows
        self.backend.recall.return_value = [
            pending, dict(own, scores=dict(semantic=0.39, reranker=0.01))]
        self.assertFalse(self.workspace.recall("无关问题").cards)
        for scores in [dict(semantic=0.6, reranker=0.01), dict(semantic=None, reranker=0.8)]:
            self.backend.recall.return_value = [pending, dict(own, scores=scores)]
            self.assertEqual([card.id for card in self.workspace.recall("通勤").cards], ["1"])

    def test_local_followup_revision(self):
        engine = Engine(self.folder, self.workspace)
        engine.available = lambda: ["v8"]
        payload = dict(models=["v8"], memory=True, route_id=engine.route_id, messages=[
            dict(role="user", content="怎么通勤？"), dict(role="assistant", content="骑车。"),
            dict(role="user", content="那辆车叫什么？")])
        revision = self.workspace.version()
        with patch("mini_me.demo.__main__.threading.Thread") as thread:
            with self.assertRaises(ValueError):
                engine.start(dict(payload, share_memory=True))
            self.approve()
            with self.assertRaises(ValueError):
                engine.start(dict(payload, memory_revision=revision))
            engine.start(dict(payload, memory_revision=self.workspace.version()))
            thread.return_value.start.assert_called_once()


class ProviderTests(unittest.TestCase):
    def test_launcher_passes_options_without_overwriting_argv(self):
        with tempfile.TemporaryDirectory() as folder:
            argv = ["launcher", "--config", str(Path(folder) / "test.json"), "--no-browser"]
            with patch.object(sys, "argv", argv), patch("mini_me.demo.__main__.main") as serve, \
                    patch("mini_me.memory.start_v4.settings", return_value={"MINIME_HS_URL": "local"}), \
                    patch("mini_me.memory.start_v4.request", side_effect=[None, {"status": "healthy"}]), \
                    patch("shutil.which", return_value="docker"), patch.dict(os.environ), \
                    patch("subprocess.run", return_value=Mock(returncode=0)):
                launch()
                self.assertIs(sys.argv, argv)
                options, = serve.call_args.args
                self.assertEqual(options[-2:], ["--hindsight", "mini-me-personal"])
                self.assertNotIn("--open", options)

    @patch.dict(os.environ, {"TEST_HS_PROVIDER": "dummy-value"})
    def test_retain_only_config_ignores_legacy_chat(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "profile.json"
            config = dict(retain=dict(provider="minimax", model="MiniMax-M3",
                                      url="https://example.com/v1", key_env="TEST_HS_PROVIDER"),
                          chat=dict(url="http://127.0.0.1:11434/v1", model="local"))
            path.write_text(json.dumps(config), encoding="utf8")
            env = settings(path)
            del config["chat"]
            path.write_text(json.dumps(config), encoding="utf8")
            self.assertEqual(env, settings(path))
            self.assertFalse(any(key.startswith("MINIME_CHAT") for key in env))
            self.assertEqual(env["HINDSIGHT_API_LLM_MODEL"], "MiniMax-M3")
            self.assertNotIn("dummy-value", env["MINIME_RETAIN_LABEL"])
            self.assertNotIn("dummy-value", path.read_text())

    @patch("mini_me.memory.provider.urllib.request.build_opener")
    def test_local_list_supports_document_filter(self, opener):
        opener.return_value.open.return_value.__enter__.return_value.read.return_value = b"{}"
        url = "http://127.0.0.1:8894/memories/list?document_id=xyz&limit=100"
        self.assertEqual(request(url), {})
        self.assertEqual(opener.return_value.open.call_args.args[0].full_url, url)

    def test_destinations(self):
        for url in ("http://outside.test", "https://user@host", "file:///x", "https://host?q=1"):
            with self.assertRaises(ValueError):
                endpoint(url)
        with self.assertRaises(ValueError):
            Hindsight("https://remote.test", "demo")
        with self.assertRaises(ValueError):
            Hindsight("http://localhost:8888", "../other")

    def test_hindsight_transport_is_local_only(self):
        with self.assertRaises(ValueError):
            request("https://example.com/v1")

    def test_document_isolation(self):
        h = Hindsight("http://localhost:8888", "demo")
        h.api = Mock(return_value=dict(items=[dict(document_id="x", text="1"),
                                            dict(document_id="y", text="2")], total=2))
        self.assertEqual([r["text"] for r in h.facts("x")], ["1"])
