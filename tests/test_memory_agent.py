import importlib.util
import tempfile
import unittest
from datetime import date
from pathlib import Path
from unittest.mock import Mock, patch

from mini_me.memory.agent import LocalModel, grounded_reply
from mini_me.memory.store import Card, Evidence
from mini_me.memory.workspace import Workspace


def call(action, query="", *ids):
    return dict(action=action, query=query, ids=list(ids))


class GuardTests(unittest.TestCase):
    def test_output_failure_can_only_use_verified_agent_records(self):
        from mini_me.demo.__main__ import _chat_with_evidence
        with patch("mini_me.demo.__main__.chat_reply") as reply:
            reply.side_effect = ValueError("思考未正常结束，消息已保留。")
            failed = _chat_with_evidence(agent_recall=True)
            self.assertTrue(failed["generation_failed"])
            self.assertEqual(failed["text"], "")
            with self.assertRaises(ValueError):
                _chat_with_evidence(agent_recall=False)
            reply.side_effect = ValueError("无效的参数")
            with self.assertRaises(ValueError):
                _chat_with_evidence(agent_recall=True)

    def test_reply(self):
        a = Card("a", "local", "personal", "出游/装备", "帽子", occurred_at=3)
        b = Card("b", "local", "personal", "出游/装备", "手套", occurred_at=4)
        self.assertEqual(grounded_reply(Evidence((a,)), "帽子。"), ("帽子。", False))
        for ans in ["帽子更轻", "不是帽子", "帽子或鞋", ""]:
            self.assertEqual(grounded_reply(Evidence((a,)), ans), ("帽子", True))
        bird = Card("b", "local", "personal", "观鸟/物种", "夜鹭")
        self.assertEqual(grounded_reply(Evidence((bird,)), "我的物种是夜鹭。"), ("夜鹭", True))
        text, fallback = grounded_reply(Evidence((b, a)), "手套更重")
        self.assertTrue(fallback)
        self.assertNotIn("重", text)
        self.assertLess(text.index("帽子"), text.index("手套"))

    def test_local_model_only(self):
        for name in ("", "  ", "model:cloud", "https://other"):
            with self.assertRaises(ValueError):
                LocalModel(name)


@unittest.skipUnless(importlib.util.find_spec("jieba"), "Chinese text index")
class AgentTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.w = Workspace(Path(folder.name), agent_model="test")
        self.addCleanup(self.w.close)
        self.w.agent = Mock()

    def save(self, key, value, **fields):
        cards = self.w.request(dict(action="save", key=key, value=value, **fields))["cards"]
        return next(c for c in cards if c["value"] == value)

    def test_open_vocabulary_and_followup(self):
        self.save("观星/地点", "海岬")
        self.save("观星/器材", "双筒镜")
        self.save("游泳/器材", "护目镜")
        self.w.agent.side_effect = [call("search", "观星/地点"), call("related", "", 1),
                                    call("finish", "", 2)]
        result = self.w.request(dict(action="query", question="在海岬看星星我一般用啥？"))
        self.assertEqual([c["value"] for c in result["cards"]], ["双筒镜"])
        self.assertEqual(result["trace"], ["search", "related", "finish"])

    def test_unknown_ids_and_malformed_calls_fail_closed(self):
        self.save("别名", "早早")
        for bad in (call("write"), call("finish", "", 1), call("search", ""),
                    {"action": "search", "query": "别名", "ids": [], "scope": "other"}):
            self.w.agent.return_value = bad
            with self.assertRaises(ValueError):
                self.w.recall("我叫什么")
        self.w.agent.side_effect = [call("search", "别名"), call("finish", "", True)]
        with self.assertRaises(ValueError):
            self.w.recall("怎么称呼我")

    def test_scope_and_visibility(self):
        c = self.save("住处", "新城")
        self.w.request(dict(action="revoke", id=c["id"]))
        self.w.pool.submit(self.w.store.put, [
            Card("a", "a", "other", "其他库", "甲"),
            Card("b", "b", "personal", "他人", "乙", subject="邻居"),
            Card("c", "c", "personal", "过期", "丙", until=9),
            Card("d", "d", "personal", "将来", "丁", since=date.today().toordinal()+1),
        ]).result()
        self.assertFalse(self.w.recall("谁住哪？").cards)
        self.w.agent.assert_not_called()
        self.save("运动", "滑雪")
        self.w.agent.return_value = call("abstain")
        self.assertFalse(self.w.recall("邻居住哪？").cards)
        self.assertEqual(self.w.agent.call_args.args[1]["keys"], ["运动"])

    def test_bounded_search(self):
        self.save("乐器", "小提琴")
        self.w.agent.return_value = call("search", "乐器")
        self.assertFalse(self.w.recall("喜欢哪种？").cards)
        self.assertEqual(self.w.agent.call_count, 4)

    def test_timeline(self):
        for i in (3, 2):
            self.save("旅行/地点", str(i), event_id=str(i), occurred_at=i)
        self.w.agent.side_effect = [call("timeline", "旅行/地点"), {"operation": "compare"}]
        self.assertEqual([c.value for c in self.w.recall("两次去哪了？").cards], ["2", "3"])

    def test_pending_then_review_and_revoke(self):
        self.w.agent.side_effect = [{"claims": [dict(key="代号", value="山雀", quote="我的代号是山雀")]},
                                    {"labels": ["self"]}]
        proposal, = self.w.request(dict(action="propose", text="上周见面了。\n我的代号是山雀"))["claims"]
        self.assertFalse(self.w.recall("代号？").cards)
        self.w.request(dict(action="review", id=proposal["id"], approve=True))
        self.w.agent.side_effect = [call("search", "代号"), call("finish", "", 1)]
        self.assertEqual(self.w.recall("怎么叫我？").cards[0].value, "山雀")
        self.w.request(dict(action="revoke", id=proposal["id"]))
        self.assertFalse(self.w.recall("怎么叫我？").cards)


    def test_focus_and_changed_snapshot(self):
        self.save("音乐节/场地", "南苑")
        self.save("音乐节/服装", "风衣")
        self.w.agent.side_effect = [call("search", "音乐节/场地"), call("finish", "", 1, 2),
                                    {"ids": [2]}]
        self.assertEqual([c.value for c in self.w.recall("南苑穿了啥").cards], ["风衣"])
        self.w.agent.side_effect = [call("search", "音乐节/场地"), call("finish", "", 1, 2),
                                    {"ids": [3]}]
        with self.assertRaises(ValueError):
            self.w.recall("南苑穿了啥")

        def withdraw(*args):
            c = self.w.store.visible(**self.w._view())[0][0]
            self.w.store.revoke(c.source)
            return call("finish", "", 1)
        self.w.agent.side_effect = withdraw
        self.assertFalse(self.w.recall("南苑穿了啥").cards)

    def test_unrelated_time_and_missing_newest(self):
        for i in (2, 3):
            self.save("爬山/鞋子", str(i), event_id=str(i), occurred_at=i)
        for mode, want in [("first", ["2"]), ("last", ["3"]), ("unclear", []), ("unrelated", [])]:
            self.w.agent.side_effect = [call("search", "爬山/鞋子"), {"operation": mode}]
            answer = self.w.recall("爬山穿的鞋")
            self.assertFalse(answer.conflict)
            self.assertEqual([c.value for c in answer.cards], want)
        self.save("爬山/地点", "青山", event_id="later", occurred_at=4)
        self.w.agent.side_effect = [call("timeline", "爬山/鞋子")]
        self.assertTrue(self.w.recall("最近一次爬山穿的鞋").conflict)

    def test_secondary_review_is_not_permission_to_write(self):
        self.w.agent.side_effect = [
            {"claims": [dict(key="院子", value="红砖", quote="他的院子是红砖"),
                        dict(key="花卉", value="月季", quote="我种了月季")]},
            {"labels": ["other", "self"]}]
        claims = self.w.request(dict(action="propose", text="他的院子是红砖，我种了月季"))["claims"]
        self.assertEqual([c["value"] for c in claims], ["月季"])
        self.assertEqual(self.w.request(dict(action="list"))["cards"], [])
        self.w.agent.side_effect = [
            {"claims": [dict(key="花卉", value="月季", quote="我种了月季")]},
            {"labels": ["unknown"]}]
        with self.assertRaises(ValueError):
            self.w.request(dict(action="propose", text="我种了月季"))
        self.assertEqual(len(self.w.request(dict(action="pending"))["claims"]), 1)

    def test_unseen_search_term_retry_selects_only_existing_keys(self):
        self.save("惯用编辑器", "Vim")
        self.w.agent.side_effect = [call("search", "编程软件"), {"key": "惯用编辑器"},
                                    call("finish", "", 1)]
        self.assertEqual(self.w.recall("平时拿啥敲代码").cards[0].value, "Vim")
        self.assertEqual(self.w.trace, ["search", "resolve", "finish"])
        self.w.agent.side_effect = [call("search", "编程软件"), {"key": "不存在"}]
        with self.assertRaises(ValueError):
            self.w.recall("平时拿啥敲代码")
        self.w.agent.side_effect = [call("search", "菜谱"), {"key": ""}]
        self.assertFalse(self.w.recall("最爱吃啥").cards)

    def test_stale_model_cannot_resolve(self):
        self.save("称呼", "小林")
        def change(system, payload, schema):
            self.w.store.revoke(self.w.store.visible(**self.w._view())[0][0].source)
            return {"key": "称呼"}
        self.w.agent.side_effect = lambda s, p, f: (change(s, p, f) if "available" in p
                                                    else call("search", "名字"))
        self.assertFalse(self.w.recall("叫什么").cards)
