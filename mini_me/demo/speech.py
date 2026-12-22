"""Loopback dictation. One short-lived decoder stream, no stored audio."""

import base64
import secrets
import struct
import threading
import time


MODEL = "sherpa-onnx-x-asr-160ms-streaming-zipformer-transducer-zh-en-punct-int8-2026-06-05"


def load_model(folder):
    try:
        import sherpa_onnx
        path = folder / MODEL
        files = {part: str(next(path.glob(part + "*.onnx")))
                 for part in ("encoder", "decoder", "joiner")}
        return sherpa_onnx.OnlineRecognizer.from_transducer(
            tokens=str(path / "tokens.txt"), **files, enable_endpoint_detection=True,
            rule2_min_trailing_silence=0.85, rule3_min_utterance_length=45)
    except (ImportError, StopIteration, OSError, RuntimeError, ValueError):
        raise ValueError("本机语音模型未就绪，请检查语音依赖和模型文件。仍可直接打字。") from None


class Dictation:
    def __init__(self, folder):
        self.folder = folder
        self.lock = threading.Lock()
        self.model = self.session = self.stream = None
        self.last = 0

    def process(self, data):
        with self.lock:
            if time.monotonic() - self.last > 30:
                self.session = self.stream = None
            if data.get("op") in ("start", "prepare"):
                if self.session:
                    raise ValueError("已有正在进行的录音，请先结束或等待 30 秒")
                self.model = self.model or load_model(self.folder)
                if data["op"] == "prepare":
                    return {}
                self.stream = self.model.create_stream()
                self.session = secrets.token_hex(16)
                self.seq = 0
                self.last = time.monotonic()
                return dict(session=self.session)
            if not self.session or data.get("session") != self.session:
                raise ValueError("录音连接已过期，请重新开始")
            if data.get("op") == "cancel":
                self.session = self.stream = None
                return {}
            if data.get("seq") != self.seq or data.get("op") not in ("audio", "finish"):
                raise ValueError("录音顺序不完整，已停止")
            try:
                return self._decode(data)
            except RuntimeError:
                self.session = self.stream = None
                raise ValueError("语音解码中断，请核对末尾内容") from None

    def _decode(self, data):
        finish = data["op"] == "finish"
        if finish:
            self.stream.accept_waveform(16000, [0.0] * 12800)
            self.stream.input_finished()
        else:
            pcm = base64.b64decode(data.get("pcm", ""), validate=True)
            if not 0 < len(pcm) <= 32000 or len(pcm) % 2:
                raise ValueError("无效的音频片段")
            samples = [s / 32768 for (s,) in struct.iter_unpack("<h", pcm)]
            self.stream.accept_waveform(16000, samples)
        while self.model.is_ready(self.stream):
            self.model.decode_stream(self.stream)
        text = self.model.get_result(self.stream).strip()
        self.last = time.monotonic()
        self.seq += 1
        if finish:
            self.session = self.stream = None
        elif self.model.is_endpoint(self.stream):
            self.model.reset(self.stream)
        else:
            return dict(partial=text, final="")
        return dict(final=text, partial="")
