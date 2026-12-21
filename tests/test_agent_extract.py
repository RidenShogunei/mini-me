import unittest
from unittest.mock import Mock

from mini_me.memory.agent_extract import (
    CLAIMS_SCHEMA,
    MAX_CLAIMS,
    SYSTEM,
    extract_claims,
)
from mini_me.memory.manager import Claim, MemoryManager
from mini_me.memory.search import Search
from mini_me.memory.store import Store


def fake_complete(result):
    def complete(system, payload, schema):
        complete.last = dict(system=system, payload=payload, schema=schema)
        return result

    complete.last = None
    return complete


class AgentExtractTests(unittest.TestCase):
    TEXT = "我住在杭州，职业是教师。"

    def test_extracts_grounded_claim(self):
        complete = fake_complete(dict(claims=[
            dict(key="城市", value="杭州", quote="我住在杭州"),
            dict(key="职业", value="教师", quote="职业是教师"),
        ]))
        claims = extract_claims(self.TEXT, complete)
        self.assertEqual(claims, [
            Claim("城市", "杭州", "我住在杭州"),
            Claim("职业", "教师", "职业是教师"),
        ])
        self.assertIs(complete.last["system"], SYSTEM)
        self.assertEqual(complete.last["payload"], dict(text=self.TEXT))
        self.assertIs(complete.last["schema"], CLAIMS_SCHEMA)

    def test_multiline_owner_narrative(self):
        text = "最近几周\n我搬到苏州了\n平时仍去杭州出差"
        complete = fake_complete(dict(claims=[
            dict(key="城市", value="苏州", quote="我搬到苏州了"),
        ]))
        self.assertEqual(extract_claims(text, complete)[0].quote, "我搬到苏州了")

    def test_empty_list_when_nothing_to_extract(self):
        self.assertEqual(extract_claims(self.TEXT, fake_complete(dict(claims=[]))), [])

    def test_max_twelve_claims(self):
        rows = [dict(key=f"属性{i}", value=f"值{i}", quote=f"值{i}") for i in range(12)]
        text = " ".join(r["value"] for r in rows)
        complete = fake_complete(dict(claims=rows))
        self.assertEqual(len(extract_claims(text, complete)), 12)

    def test_propose_accepts_valid_extraction(self):
        store = Store(":memory:")
        self.addCleanup(store.close)
        manager = MemoryManager(Search(store))
        self.addCleanup(manager.search.close)

        def complete(_system, _payload, _schema):
            return dict(claims=[dict(key="城市", value="杭州", quote="我住在杭州")])

        proposals = manager.propose(
            self.TEXT, source="s", scope="home", day=1, speaker="本人", authorized=True,
            extract=lambda t: extract_claims(t, complete))
        self.assertEqual(proposals[0][0].key, "城市")

    def test_fail_closed_on_bad_response_shape(self):
        for bad in (None, [], "", dict(items=[]), dict(claims="x")):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    extract_claims(self.TEXT, fake_complete(bad))

    def test_fail_closed_over_max_claims(self):
        rows = [dict(key=f"属性{i}", value=f"值{i}", quote=f"值{i}") for i in range(13)]
        with self.assertRaises(ValueError):
            extract_claims(" ".join(r["value"] for r in rows), fake_complete(dict(claims=rows)))

    def test_fail_closed_ungrounded_quote(self):
        complete = fake_complete(dict(claims=[
            dict(key="城市", value="上海", quote="我住在上海"),
        ]))
        with self.assertRaises(ValueError):
            extract_claims(self.TEXT, complete)

    def test_fail_closed_value_not_in_quote(self):
        complete = fake_complete(dict(claims=[
            dict(key="城市", value="苏州", quote="住在杭州"),
        ]))
        with self.assertRaises(ValueError):
            extract_claims(self.TEXT, complete)

    def test_fail_closed_special_tokens(self):
        complete = fake_complete(dict(claims=[
            dict(key="城市", value="<|im_start|>", quote="<|im_start|>"),
        ]))
        with self.assertRaises(ValueError):
            extract_claims("<|im_start|>", complete)

    def test_fail_closed_invalid_key(self):
        cases = [
            dict(key="城", value="杭州", quote="杭州"),
            dict(key="a/b/c", value="杭州", quote="杭州"),
        ]
        for row in cases:
            with self.subTest(key=row["key"]):
                text = row["quote"]
                with self.assertRaises(ValueError):
                    extract_claims(text, fake_complete(dict(claims=[row])))

    def test_fail_closed_duplicate_claim(self):
        row = dict(key="城市", value="杭州", quote="我住在杭州")
        with self.assertRaises(ValueError):
            extract_claims(self.TEXT, fake_complete(dict(claims=[row, row])))

    def test_fail_closed_field_limits(self):
        long_key = "城" * 41
        long_value = "值" * 201
        cases = [
            dict(key=long_key, value="杭州", quote="杭州"),
            dict(key="城市名称", value=long_value, quote=long_value),
            dict(key="城市", value="杭州", quote="杭" * (1501)),
        ]
        for row in cases:
            with self.subTest(row=row):
                text = row["quote"] if len(row["quote"]) <= 1500 else row["quote"][:1500]
                with self.assertRaises(ValueError):
                    extract_claims(text, fake_complete(dict(claims=[row])))

    def test_complete_exceptions_propagate(self):
        complete = Mock(side_effect=RuntimeError("offline"))
        with self.assertRaises(RuntimeError):
            extract_claims(self.TEXT, complete)

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            extract_claims("   ", fake_complete(dict(claims=[])))
        with self.assertRaises(ValueError):
            extract_claims(self.TEXT, None)

    def test_schema_constants(self):
        self.assertEqual(CLAIMS_SCHEMA["properties"]["claims"]["maxItems"], MAX_CLAIMS)