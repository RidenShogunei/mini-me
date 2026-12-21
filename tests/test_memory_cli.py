import importlib.util
import io
import tempfile
import json
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import MagicMock

from mini_me.memory import cli

REPO = Path(__file__).resolve().parents[1]


def run(argv, workspace):
    buf = io.StringIO()
    with redirect_stdout(buf):
        code = cli.main(argv, workspace=workspace)
    return code, buf.getvalue()


class MemoryCliTest(unittest.TestCase):
    def test_parse_and_failures(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        OUT = Path(tmp.name)
        store = OUT / "note.txt"
        store.parent.mkdir(exist_ok=True)
        store.write_text("我住在杭州\n", encoding="utf-8")
        ws = MagicMock()
        ws.return_value.request.return_value = {"ok": True}
        base = ["--memory-dir", str(OUT)]
        code, out = run(base + ["query", "我住哪", "--day", "3"], ws)
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(out)["ok"], True)
        ws.assert_called_with(OUT.resolve(), graph=False, extract_model=None)
        ws.return_value.request.assert_called_with(
            {"action": "query", "question": "我住哪", "day": 3})
        run(base + ["--graph", "query", "我住哪"], ws)
        self.assertEqual(ws.call_args.kwargs["graph"], True)
        self.assertEqual(ws.return_value.request.call_args.args[0],
                         {"action": "query", "question": "我住哪"})
        run(base + ["timeline", "--key", "城市"], ws)
        self.assertEqual(ws.return_value.request.call_args.args[0],
                         {"action": "timeline", "key": "城市"})
        for action in ("list", "conflicts", "pending"):
            run(base + [action], ws)
            self.assertEqual(ws.return_value.request.call_args.args[0], {"action": action})
        run(base + ["propose", "--confirm", "--from-file", str(store), "--extract-model", "local"], ws)
        self.assertEqual(ws.call_args.kwargs["extract_model"], "local")
        self.assertEqual(ws.return_value.request.call_args.args[0]["text"], "我住在杭州")
        run(base + ["review", "c1", "--confirm", "--reject", "--replaces", "c0"], ws)
        self.assertEqual(ws.return_value.request.call_args.args[0],
                         {"action": "review", "id": "c1", "approve": False, "replaces": "c0"})
        run(base + ["review", "c1", "--confirm", "--approve"], ws)
        self.assertEqual(ws.return_value.request.call_args.args[0]["approve"], True)
        run(base + ["revoke", "src", "--confirm"], ws)
        self.assertEqual(ws.return_value.request.call_args.args[0],
                         {"action": "revoke", "source": "src"})
        ws.reset_mock()
        code, out = run(["--memory-dir", str(REPO), "list"], ws)
        self.assertEqual(code, 1)
        self.assertNotIn(str(REPO), out)
        ws.assert_not_called()
        code, out = run(base + ["revoke", "src"], ws)
        self.assertEqual(code, 1)
        ws.assert_not_called()
        ws.return_value.request.side_effect = RuntimeError("secret-detail")
        code, out = run(base + ["pending"], ws)
        self.assertEqual(code, 1)
        self.assertNotIn("secret-detail", out)
        self.assertEqual(json.loads(out), {"error": "failed"})
        ws.return_value.close.assert_called()


@unittest.skipUnless(importlib.util.find_spec("jieba"), "optional Chinese index")
class LocalCliTests(unittest.TestCase):
    def test_one_store_between_clients(self):
        from mini_me.memory.workspace import Workspace
        from mini_me.memory.manager import Claim
        with tempfile.TemporaryDirectory() as folder:
            def call(*args):
                code, out = run(["--memory-dir", folder, *args], None)
                self.assertEqual(code, 0, out)
                return json.loads(out)

            owner = Workspace(Path(folder))
            try:
                def propose():
                    owner.manager.propose("我的城市是杭州", scope="personal", source="source",
                                          day=1, speaker="本人", authorized=True,
                                          extract=lambda t: [Claim("城市", "杭州", t)])
                owner.pool.submit(propose).result()
                pending, = call("pending")["claims"]
                self.assertFalse(call("list")["cards"])
                call("review", pending["id"], "--approve", "--confirm")
                self.assertEqual(call("query", "城市", "--day", "1")["cards"][0]["value"], "杭州")
                self.assertEqual(call("timeline", "--key", "城市")["cards"][0]["source"], "source")
                self.assertEqual(owner.recall("城市").cards[0].value, "杭州")
                updated = owner.request(dict(action="save", key="城市", value="深圳",
                                             replaces=pending["id"]))["cards"][0]
                self.assertEqual(len(call("timeline", "--key", "城市")["cards"]), 2)
                call("revoke", "source", "--confirm")
                self.assertFalse(call("query", "城市", "--day", "1")["cards"])
                self.assertEqual(call("timeline", "--key", "城市")["cards"], [updated])
                call("revoke", updated["source"], "--confirm")
                self.assertFalse(call("timeline", "--key", "城市")["cards"])
                self.assertFalse(owner.recall("城市").cards)
            finally:
                owner.close()
