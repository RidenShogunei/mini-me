import base64
import unittest
from unittest.mock import Mock

from mini_me.demo.speech import Dictation


class SpeechTests(unittest.TestCase):
    def test_session_and_order(self):
        asr = Mock()
        asr.is_endpoint.return_value = asr.is_ready.return_value = False
        asr.get_result.return_value = "今天"
        api = Dictation(None)
        api.model = asr
        key = api.process({"op": "start"})["session"]
        block = dict(session=key, seq=0, op="audio", pcm=base64.b64encode(bytes(1024)).decode())
        for change in (dict(session="other"), dict(seq=1), dict(pcm="!")):
            with self.assertRaises(ValueError):
                api.process({**block, **change})
        with self.assertRaises(ValueError):
            api.process({"op": "start"})
        self.assertEqual(api.process(block)["partial"], "今天")
        with self.assertRaises(ValueError):
            api.process(block)
        result = api.process(dict(op="finish", session=key, seq=1))
        self.assertEqual(result["final"], "今天")
        with self.assertRaises(ValueError):
            api.process(block)

    def test_cancel_only_own(self):
        api = Dictation(None)
        api.model = Mock()
        key = api.process({"op": "start"})["session"]
        with self.assertRaises(ValueError):
            api.process(dict(op="cancel", session="wrong"))
        api.process(dict(op="cancel", session=key))
        self.assertNotEqual(api.process({"op": "start"})["session"], key)
