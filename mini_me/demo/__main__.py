"""Serve the local model workbench on loopback. Models load on first generation."""

import argparse
import gc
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
from mini_me.demo.prompts import prompt_ids
from mini_me.demo.speech import Dictation
from mini_me.demo.repetition import chat_reply
from mini_me.sft.compare import decode
from mini_me.sft.results import read
from mini_me.sft.preflight import tokenizer, tokenizer_id

HERE = Path(__file__).resolve().parent
MODELS = {"v5": "qlora-high", "v6": "qlora-v6", "v7": "qlora-v7", "v8": "qlora-v8"}


class LocalServer(ThreadingHTTPServer):
    allow_reuse_address = os.name != "nt"

    def server_bind(self):
        if os.name == "nt":
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        super().server_bind()


def validate_request(payload, available):
    models, messages = payload["models"], payload["messages"]
    if models != ["v5", "v6"] and models not in [[name] for name in ("base", *MODELS)]:
        raise ValueError("请选择模型")
    if any(name not in available for name in models):
        raise ValueError("所选权重尚未就绪")
    if not isinstance(messages, list) or len(messages) % 2 != 1 or len(messages) > 15:
        raise ValueError("请提供完整的交替对话，并以对方消息结束")
    for i, message in enumerate(messages):
        if (not isinstance(message, dict) or message.get("role") != ("user", "assistant")[i % 2]
                or not isinstance(message.get("content"), str) or not message["content"].strip()
                or len(message["content"]) > 24000
                or any(tag in message["content"] for tag in ("<|", "<think>", "</think>"))):
            raise ValueError("消息内容或角色无效")
    return models, messages


def chat_options(payload):
    models = payload["models"]
    mode = payload.get("mode", "chat" if len(models) == 1 else "evaluation")
    chat = mode == "chat"
    if mode not in ("chat", "evaluation") or (chat and len(models) != 1):
        raise ValueError("请选择有效的对话模式")
    thinking = payload.get("thinking", chat and models == ["v8"])
    protection = payload.get("protection", chat)
    if not isinstance(thinking, bool) or not isinstance(protection, bool):
        raise ValueError("聊天开关必须为布尔值")
    if (thinking and models != ["v8"]) or (not chat and (thinking or protection)):
        raise ValueError("所选模式不支持此聊天设置")
    return chat, thinking, protection


def _chat_with_evidence(*args, agent_recall, **kwargs):
    try:
        return chat_reply(*args, **kwargs)
    except ValueError as exc:
        # Only recover from known output failures. The caller must still recheck
        # the snapshot before rendering any stored value.
        if not agent_recall or not str(exc).startswith(
                ("思考未正常结束，", "回复格式异常，", "模型仍在重复，")):
            raise
        return dict(text="", ended=True, generation_failed=True)


def _validated_loopback_ui_port(memory):
    raw = str(memory.info().get("ui", "9994"))
    if 1 <= len(raw) <= 5 and raw.isascii() and raw.isdecimal() and raw[0] != "0" and int(raw) <= 65535:
        return int(raw)
    return 9994


def _expose_hindsight_evidence(revision, memory, evidence):
    if revision != memory.version():
        raise ValueError("记忆已变化，请重新查询")
    return [dict(id=card.id, source=card.source, text=card.value) for card in evidence.cards]


def _memory_prompt(memory, evidence, tok):
    if getattr(memory, "hindsight", False):
        from mini_me.memory.hindsight import local_context
        return local_context(evidence, tok)
    limited = evidence.limited(tok, changes=True)
    if memory.agent and len(limited.cards) != len(evidence.cards):
        raise ValueError("证据超出窗口，请缩小查询范围")
    if not limited.cards:
        raise ValueError("没有适合当前窗口的记忆")
    return limited, limited.context(changes=True)


class Engine:
    def __init__(self, root, memory=None):
        self.memory = memory
        self.hindsight = bool(getattr(memory, "hindsight", False))
        # A stale tab must not authorize a different endpoint after restart.
        self.route_id = secrets.token_hex(16)
        self.root = root
        self.speech = Dictation(root.parent / "memory-v4") if self.hindsight else None
        self.v8_base = root.parent / "base-check" / "models" / "Qwen3.5-4B"
        self.base = None
        self.guard = threading.Lock()
        self.job = {}
        self.model = self.tok = None

    def available(self):
        ready = ["base"] if (self.root / "Qwen3-4B" / "config.json").is_file() else []
        for name, folder in MODELS.items():
            if not ((self.v8_base / "config.json").is_file() if name == "v8" else "base" in ready):
                continue
            if all((self.root / folder / file).is_file() for file in
                   ("run.json", "adapter_config.json", "adapter_model.safetensors")):
                ready.append(name)
        return ready

    def start(self, payload):
        models, messages = validate_request(payload, self.available())
        chat, thinking, protection = chat_options(payload)
        recall = payload.get("memory", False)
        consent = payload.get("share_memory", False)
        if type(consent) is not bool or consent and not recall:
            raise ValueError("外发同意仅适用于本轮记忆查询")
        if self.hindsight and recall:
            if consent or payload.get("route_id") != self.route_id:
                raise ValueError("本地记忆模式已变更，请刷新页面")
        elif consent and (payload.get("route_id") != self.route_id
                        or not self.memory or not self.memory.router or not self.memory.router.external):
            raise ValueError("排序服务已变化，请刷新页面并重新确认")
        if type(recall) is not bool or (recall and (
                not self.memory or not chat or models != ["v8"] or (not self.hindsight and len(messages) != 1))):
            raise ValueError("记忆查询仅支持 V8 对话，旧版记忆仅支持单条提问")
        with self.guard:
            if self.job.get("running"):
                raise ValueError("已有生成任务正在运行")
            if recall and self.hindsight and "memory_revision" in payload:
                revision = payload["memory_revision"]
                if type(revision) is not int or revision != self.memory.version():
                    raise ValueError("记忆已变化，请重新开始对话")
            agent = getattr(self.memory, "agent", None)
            if (agent and agent.serial
                    and self.memory.job is not None and not self.memory.job.done()):
                raise ValueError("本机正在整理记忆，等待整理完成后再发送")
            self.started = time.monotonic()
            self.job = dict(id=secrets.token_hex(12), running=True, stage="排队",
                            answers={}, seconds=0, thinking=thinking, protection=protection,
                            events=[{"stage": "排队", "elapsed": 0}])
            job_id = self.job["id"]
        threading.Thread(target=self.generate, args=(models, messages, chat, thinking, protection, recall, consent),
                         daemon=True).start()
        return job_id

    def update(self, **values):
        with self.guard:
            if "stage" in values and values["stage"] != self.job["stage"]:
                event = dict(stage=values["stage"], elapsed=round(time.monotonic()-self.started, 1))
                self.job["events"] = [*self.job["events"], event]
            self.job.update(values)

    def _release_for_agent(self):
        if self.model is not None and self.memory.agent and self.memory.agent.serial:
            import torch
            if self.job.get("running"):
                self.update(stage="释放 V8 显存")
            self.model = self.base = self.tok = None
            gc.collect()
            torch.cuda.empty_cache()

    def memory_request(self, payload):
        with self.guard:
            if not self.memory or self.job.get("running"):
                raise ValueError("请先启用记忆并等待生成完成")
            if not isinstance(payload, dict):
                raise ValueError("记忆请求格式无效")
            if self.hindsight and payload.get("route_id") != self.route_id:
                raise ValueError("记忆库配置已变化，请刷新页面")
            if payload.get("action") in ("query", "extract", "propose", "organize"):
                self._release_for_agent()
            result = self.memory.request(payload)
            if payload.get("action") in ("save", "revoke", "review", "batch", "approve", "forget"):
                self.job = {}
            return result

    def _recall(self, question, consent):
        self._release_for_agent()
        self.update(stage="Hindsight 本机检索" if self.hindsight else
                    "本地大模型检索记忆" if self.memory.agent else "核对本人记忆")
        revision = self.memory.version()
        if self.hindsight:
            self.update(memory_revision=revision)
            evidence = self.memory.recall(question)
        else:
            evidence = self.memory.recall(question, consent=consent)
        if self.memory.agent or self.hindsight:
            self.update(memory_trace=self.memory.trace.copy())
        return revision, evidence

    def _fit_prompt(self, messages, v8, thinking, protection, local_rag):
        budget = 768 if thinking else 192
        while True:
            ids = prompt_ids(self.tok, messages, v8=v8, thinking=thinking, protection=protection)
            if len(ids) + budget <= 4096:
                break
            if not local_rag or len(messages) <= 2:
                raise ValueError(f"前文超过窗口。请缩短对话并为回复预留 {budget} 个 token。")
            # Retain the memory instruction and latest question, evict one complete turn.
            messages = [messages[0], *messages[3:]]
        if local_rag:
            self.update(history_turns=(len(messages) - 2) // 2)
        return messages, ids, budget

    def generate(self, models, messages, chat, thinking, protection, recall=False, consent=False):
        started = time.monotonic()
        answers = {}
        try:
            if recall:
                revision, evidence = self._recall(messages[-1]["content"], consent)
                if not evidence.cards and not self.hindsight:
                    self.update(stage="缺少可核实的记忆", memory_count=0,
                                answers={"v8": dict(text=evidence.guard(""), ended=True)})
                    return
            if self.memory and self.memory.agent and self.memory.agent.serial and self.model is None:
                self.update(stage="释放记忆模型显存")
                self.memory.agent.unload()
            from peft import PeftModel
            import torch
            from mini_me.sft.adapter import quantized
            v8 = models == ["v8"]
            base = self.v8_base if v8 else self.root / "Qwen3-4B"
            if self.base != base:
                if self.model is not None:
                    self.update(stage="释放上一基座的显存")
                    self.model = None
                    gc.collect()
                    torch.cuda.empty_cache()
                self.base, self.tok = base, None
            self.update(stage="加载分词器")
            self.tok = self.tok or tokenizer(base)
            if recall:
                evidence, context = _memory_prompt(self.memory, evidence, self.tok)
                self.update(memory_count=len(evidence.cards))
                messages = [dict(role="system", content=context), *messages]
            messages, ids, budget = self._fit_prompt(messages, v8, thinking, protection, recall and self.hindsight)
            self.update(tokens=len(ids))
            if self.model is None:
                self.update(stage=f"加载 {base.name} 基座")
                self.model = quantized(base)
            for name in models:
                if name != "base" and name not in getattr(self.model, "peft_config", {}):
                    path = self.root / MODELS[name]
                    self.update(stage="校验 " + name.upper() + " 权重")
                    manifest = read(path / "run.json")
                    if v8 and (manifest["tokenizer"] != tokenizer_id(base)
                               or manifest["base"]["config.json"] != _digest(base / "config.json")):
                        raise ValueError("V8 基座配置或分词器不匹配")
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
                self.update(stage="V8 正在思考并生成回复" if thinking else "生成 " + name.upper() + " 回答")
                with scope, torch.inference_mode(), torch.autocast("cuda", dtype=(
                        torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16)):
                    if chat:
                        previous = messages[-2]["content"] if len(messages) > 2 else ""
                        answers[name] = _chat_with_evidence(
                            self.model, self.tok, ids, budget, self.update, previous,
                            agent_recall=recall and bool(self.memory.agent),
                            sample=name in ("v6", "v7", "v8"), thinking=thinking, protection=protection)
                    else:
                        answers[name] = decode(self.model, self.tok, [ids], 192)[0]
                if recall:
                    if revision != self.memory.version():
                        raise ValueError("记忆已变化，请重新查询")
                    if self.hindsight:
                        answers[name]["evidence"] = _expose_hindsight_evidence(
                            revision, self.memory, evidence)
                    elif self.memory.agent:
                        from mini_me.memory.agent import grounded_reply
                        text, fallback = grounded_reply(evidence, answers[name]["text"])
                        answers[name].update(text=text, evidence_fallback=fallback)
                    else:
                        answers[name]["text"] = evidence.guard(answers[name]["text"])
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

    def security_policy(self, *, chat_page=False):
        policy = "default-src 'self'; frame-ancestors 'none'; object-src 'none'"
        engine = self.server.engine
        if chat_page and engine.hindsight:
            port = _validated_loopback_ui_port(engine.memory)
            policy += f"; frame-src http://127.0.0.1:{port}; media-src 'self' blob:"
        return policy

    def send(self, status, value, mime="application/json", *, chat_page=False):
        body = value if isinstance(value, bytes) else json.dumps(value, ensure_ascii=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", mime if mime.startswith("image/") else mime + "; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Security-Policy", self.security_policy(chat_page=chat_page))
        self.end_headers()
        self.wfile.write(body)

    def local(self):
        return self.headers.get("Host") == self.server.host

    def do_GET(self):
        if not self.local():
            return self.send(403, {})
        engine = self.server.engine
        if self.path == "/api/status":
            router = engine.memory.router if engine.memory else None
            return self.send(200, dict(route_id=engine.route_id,
                                       destination=router.destination if router and router.external else "",
                                       app="mini-me", models=engine.available(), chat="/chat",
                                       chat_options=True, memory=engine.memory is not None,
                                       hindsight=engine.memory.info() if engine.hindsight else None,
                                       agent=bool(engine.memory and engine.memory.agent),
                                       extract=bool(engine.memory and engine.memory.extract)))
        if self.path == "/api/examples":
            path = engine.root / "context-v6" / "examples.json"
            return self.send(200, read(path) if path.is_file() else [])
        if self.path.startswith("/api/job/"):
            with engine.guard:
                job = dict(engine.job)
            return self.send(200, job) if self.path == "/api/job/" + job.get("id", "?") else self.send(404, {})
        assets = {"/": ("index.html", "text/html"), "/app.css": ("app.css", "text/css"),
                  "/app.js": ("app.js", "text/javascript"), "/chat": ("chat.html", "text/html"),
                  "/chat-request.js": ("chat-request.js", "text/javascript"),
                  "/mark.svg": ("mark.svg", "image/svg+xml"), "/ink-cat.webp": ("ink-cat.webp", "image/webp"),
                  "/chat.js": ("chat.js", "text/javascript"),
                  "/journal.js": ("journal.js", "text/javascript"),
                  "/capture.js": ("capture.js", "text/javascript"),
                  "/journal.css": ("journal.css", "text/css"),
                  "/routes.js": ("hindsight/routes.js", "text/javascript"),
                  "/workspace.js": ("workspace.js", "text/javascript"),
                  "/workspace.css": ("workspace.css", "text/css")}
        if self.path not in assets:
            return self.send(404, {})
        asset, mime = assets[self.path]
        path = HERE / asset
        if not path.is_file():
            return self.send(404, {})
        self.send(200, path.read_bytes(), mime, chat_page=self.path == "/chat")

    def do_POST(self):
        if not self.local() or self.headers.get("Origin") != "http://" + self.server.host:
            return self.send(403, {})
        if (self.path not in ("/api/generate", "/api/memory", "/api/speech")
                or self.headers.get_content_type() != "application/json"):
            return self.send(404, {})
        try:
            length = int(self.headers.get("Content-Length", "0"))
            limit = 1000000 if self.path == "/api/memory" and self.server.engine.hindsight else 131072
            if not 0 < length <= limit:
                return self.send(413, {})
            payload = json.loads(self.rfile.read(length))
            if self.path == "/api/speech":
                engine = self.server.engine
                if not engine.speech or not isinstance(payload, dict) or payload.get("route_id") != engine.route_id:
                    raise ValueError("语音服务已变化，请刷新页面")
                return self.send(200, engine.speech.process(payload))
            if self.path == "/api/memory":
                return self.send(200, self.server.engine.memory_request(payload))
            job = self.server.engine.start(payload)
            self.send(202, {"id": job})
        except (ValueError, KeyError, TypeError) as exc:
            self.send(400, {"error": str(exc)})


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=os.getenv("SFT_LOCAL",
                        str(HERE.parents[2] / "Mini-Me-Local" / "sft")))
    parser.add_argument("--port", type=int, default=8786)
    parser.add_argument("--open", action="store_true")
    parser.add_argument("--memory-dir", type=Path, help="启用个人记忆，指定仓库外的私有目录")
    parser.add_argument("--graph", action="store_true", help="使用本地临时图索引")
    parser.add_argument("--rank-model", help="根据证据编号排序的模型")
    parser.add_argument("--rank-url", help="自选 HTTPS 聊天接口，默认使用本机服务")
    parser.add_argument("--rewrite-model", help="使用本机模型对难以识别的本人问题提取属性")
    parser.add_argument("--extract-model", help="使用本机 127.0.0.1:11434 的工具调用模型提取候选")
    parser.add_argument("--agent-model", help="启用本机 Ollama 自主提取与检索")
    parser.add_argument("--hindsight", metavar="BANK", help="V4.0 本机 Hindsight 独立记忆库")
    parser.add_argument("--serial-models", action="store_true", help="记忆模型和 V8 分时使用显存")
    parser.add_argument("--memory-encoder", type=Path, help="本机 BGE 检索模型目录")
    args = parser.parse_args(argv)
    if args.hindsight and (not args.memory_dir or args.agent_model or args.graph or
                           args.rank_model or args.extract_model or args.rewrite_model):
        parser.error("Hindsight 要求单独的审核目录，不可混用其他记忆引擎")
    if args.agent_model and (not args.memory_dir or args.rank_model or args.extract_model or args.rewrite_model):
        parser.error("自主记忆模式需要独立记忆目录，不能与其他记忆模型混用")
    if (args.serial_models or args.memory_encoder) and not args.agent_model:
        parser.error("分时加载和语义编码需要指定 --agent-model")
    if args.rank_url and not args.rank_model:
        parser.error("需要 --rank-model")
    if (args.graph or args.extract_model or args.rewrite_model or args.rank_model) and not args.memory_dir:
        parser.error("图谱或提取模型需要 --memory-dir")
    if args.memory_dir and (args.memory_dir.resolve().is_relative_to(HERE.parents[1])
                            or (args.memory_dir / "personal.sqlite").is_symlink()):
        parser.error("记忆目录必须位于项目之外")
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
            if status.get("chat_options") and not args.memory_dir and not status.get("memory"):
                if args.open:
                    webbrowser.open(url + "/chat")
                return
    else:
        raise RuntimeError("两个端口都在运行早期版本的工作台")
    server.host = f"127.0.0.1:{server.server_port}"
    with server:
        memory = None
        if args.hindsight:
            from mini_me.memory.hindsight import HindsightWorkspace
            memory = HindsightWorkspace(args.memory_dir.resolve(), args.hindsight)
        elif args.memory_dir:
            from mini_me.memory.workspace import Workspace
            from mini_me.memory.router import chat_router
            router = chat_router(args.rank_model, args.rank_url) if args.rank_model else None
            from mini_me.memory.search import Encoder
            memory = Workspace(args.memory_dir.resolve(), graph=args.graph, router=router,
                               agent_model=args.agent_model, serial=args.serial_models,
                               encoder=Encoder(args.memory_encoder) if args.memory_encoder else None,
                               extract_model=args.extract_model, rewrite_model=args.rewrite_model)
        try:
            server.engine = Engine(args.root.resolve(), memory)
            print("Mini-Me  " + url, flush=True)
            if args.open:
                webbrowser.open(url + "/chat")
            server.serve_forever()
        finally:
            if memory:
                memory.close()


if __name__ == "__main__":
    main()
