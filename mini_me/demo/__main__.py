"""Serve the local model workbench on loopback. Models load on first generation."""

import argparse
import json
import os
import secrets
import socket
import threading
import time
import webbrowser
from contextlib import nullcontext
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from mini_me.clean.pipeline import _digest
from mini_me.demo.repetition import chat_reply, repair_history
from mini_me.sft.compare import decode, read
from mini_me.sft.preflight import tokenizer

HERE = Path(__file__).resolve().parent
MODELS = {"v5": "qlora-high", "v6": "qlora-v6"}


class LocalServer(ThreadingHTTPServer):
    allow_reuse_address = os.name != "nt"

    def server_bind(self):
        if os.name == "nt":
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        super().server_bind()


def validate_request(payload, available):
    models, messages = payload["models"], payload["messages"]
    if not isinstance(models, list) or models not in (["base"], ["v5"], ["v6"], ["v5", "v6"]):
        raise ValueError("请选择模型")
    if any(name not in available for name in models):
        raise ValueError("所选权重尚未就绪")
    if not isinstance(messages, list) or len(messages) % 2 != 1 or len(messages) > 15:
        raise ValueError("请提供完整的交替对话，并以对方消息结束")
    for i, message in enumerate(messages):
        if (not isinstance(message, dict) or message.get("role") != ("user", "assistant")[i % 2]
                or not isinstance(message.get("content"), str) or not message["content"].strip()
                or len(message["content"]) > 24000 or "<|" in message["content"]):
            raise ValueError("消息内容或角色无效")
    return models, messages


class Engine:
    def __init__(self, root):
        self.root = root
        self.guard = threading.Lock()
        self.job = {}
        self.model = self.tok = None

    def available(self):
        base = ["base"] if (self.root / "Qwen3-4B" / "config.json").is_file() else []
        return base + [name for name, folder in MODELS.items()
                if (self.root / folder / "run.json").is_file()]

    def start(self, payload):
        models, messages = validate_request(payload, self.available())
        chat = payload.get("mode", "chat" if len(models) == 1 else "evaluation") == "chat"
        with self.guard:
            if self.job.get("running"):
                raise ValueError("已有生成任务正在运行")
            self.started = time.monotonic()
            self.job = dict(id=secrets.token_hex(12), running=True, stage="排队",
                            answers={}, seconds=0, events=[{"stage": "排队", "elapsed": 0}])
            job_id = self.job["id"]
        threading.Thread(target=self.generate, args=(models, messages, chat), daemon=True).start()
        return job_id

    def update(self, **values):
        with self.guard:
            if "stage" in values and values["stage"] != self.job["stage"]:
                event = dict(stage=values["stage"], elapsed=round(time.monotonic()-self.started, 1))
                self.job["events"] = [*self.job["events"], event]
            self.job.update(values)

    def generate(self, models, messages, chat):
        started = time.monotonic()
        answers = {}
        try:
            from peft import PeftModel
            import torch
            from mini_me.sft.adapter import quantized
            self.update(stage="加载分词器")
            base = self.root / "Qwen3-4B"
            self.tok = self.tok or tokenizer(base)
            sampled_chat = chat and models == ["v6"]
            prompt = repair_history(messages) if chat and not sampled_chat else messages
            ids = self.tok.apply_chat_template(prompt, tokenize=True, add_generation_prompt=True,
                                                enable_thinking=False)
            if len(ids) + 192 > 4096:
                raise ValueError("前文超过窗口。请缩短对话并为回复预留 192 个 token。")
            self.update(tokens=len(ids))
            if self.model is None:
                self.update(stage="加载 Qwen3-4B 基座")
                self.model = quantized(base)
            for name in models:
                if name != "base" and name not in getattr(self.model, "peft_config", {}):
                    path = self.root / MODELS[name]
                    self.update(stage="校验 " + name.upper() + " 权重")
                    manifest = read(path / "run.json")
                    if any(_digest(path / file) != manifest[key] for file, key in
                           [("adapter_model.safetensors", "adapter"), ("adapter_config.json", "adapter_config")]):
                        raise ValueError("适配器校验失败")
                    self.update(stage="挂载 " + name.upper() + " 适配器")
                    if not isinstance(self.model, PeftModel):
                        self.model = PeftModel.from_pretrained(self.model, path, adapter_name=name,
                                                              local_files_only=True)
                    else:
                        self.model.load_adapter(path, adapter_name=name, local_files_only=True)
                scope = nullcontext()
                if name != "base":
                    self.model.set_adapter(name)
                elif isinstance(self.model, PeftModel):
                    scope = self.model.disable_adapter()
                self.model.eval()
                self.update(stage="生成 " + name.upper() + " 回答")
                with scope, torch.inference_mode(), torch.autocast("cuda", dtype=(
                        torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16)):
                    if sampled_chat:
                        answers[name] = decode(self.model, self.tok, [ids], 192, sample=True)[0]
                    elif chat:
                        previous = prompt[-2]["content"] if len(prompt) > 2 and prompt[0]["role"] == "system" else ""
                        answers[name] = chat_reply(self.model, self.tok, ids, 192, self.update, previous)
                    else:
                        answers[name] = decode(self.model, self.tok, [ids], 192)[0]
                self.update(answers=dict(answers))
            self.update(stage="已完成")
        except Exception as exc:
            self.update(stage="生成失败", error=str(exc) if isinstance(exc, ValueError)
                        else "模型加载或生成失败，请检查显存和本地权重。" + type(exc).__name__)
        finally:
            self.update(running=False, seconds=round(time.monotonic() - started, 1))


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def send(self, status, value, mime="application/json"):
        body = value if isinstance(value, bytes) else json.dumps(value, ensure_ascii=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", mime + "; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Security-Policy", "default-src 'self'; frame-ancestors 'none'; object-src 'none'")
        self.end_headers()
        self.wfile.write(body)

    def local(self):
        return self.headers.get("Host") == self.server.host

    def do_GET(self):
        if not self.local():
            return self.send(403, {})
        engine = self.server.engine
        if self.path == "/api/status":
            return self.send(200, dict(app="mini-me", models=engine.available(), chat="/chat"))
        if self.path == "/api/examples":
            path = engine.root / "context-v6" / "examples.json"
            return self.send(200, read(path) if path.is_file() else [])
        if self.path.startswith("/api/job/"):
            with engine.guard:
                job = dict(engine.job)
            return self.send(200, job) if self.path == "/api/job/" + job.get("id", "?") else self.send(404, {})
        assets = {"/": ("index.html", "text/html"), "/app.css": ("app.css", "text/css"),
                  "/app.js": ("app.js", "text/javascript"), "/chat": ("chat.html", "text/html"),
                  "/chat.js": ("chat.js", "text/javascript")}
        if self.path not in assets:
            return self.send(404, {})
        asset, mime = assets[self.path]
        self.send(200, (HERE / asset).read_bytes(), mime)

    def do_POST(self):
        if not self.local() or self.headers.get("Origin") != "http://" + self.server.host:
            return self.send(403, {})
        if self.path != "/api/generate" or self.headers.get_content_type() != "application/json":
            return self.send(404, {})
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= 131072:
                return self.send(413, {})
            job = self.server.engine.start(json.loads(self.rfile.read(length)))
            self.send(202, {"id": job})
        except (ValueError, KeyError, TypeError) as exc:
            self.send(400, {"error": str(exc)})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=os.getenv("SFT_LOCAL",
                        str(HERE.parents[2] / "Mini-Me-Local" / "sft")))
    parser.add_argument("--port", type=int, default=8786)
    parser.add_argument("--open", action="store_true")
    args = parser.parse_args()
    os.environ.update(HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1", TOKENIZERS_PARALLELISM="false")
    from urllib.request import urlopen
    for port in (args.port, args.port + 1):
        url = f"http://127.0.0.1:{port}"
        try:
            server = LocalServer(("127.0.0.1", port), Handler)
            break
        except OSError:
            with urlopen(url + "/api/status", timeout=2) as resp:
                status = json.load(resp)
            if status.get("app") != "mini-me":
                raise RuntimeError("端口已被其他程序使用")
            if status.get("chat") == "/chat":
                if args.open:
                    webbrowser.open(url + "/chat")
                return
    else:
        raise RuntimeError("两个端口都在运行早期版本的工作台")
    server.host = f"127.0.0.1:{server.server_port}"
    server.engine = Engine(args.root.resolve())
    print("Mini-Me  " + url, flush=True)
    if args.open:
        webbrowser.open(url + "/chat")
    with server:
        server.serve_forever()


if __name__ == "__main__":
    main()
