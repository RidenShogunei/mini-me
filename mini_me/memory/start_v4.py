"""Launch Hindsight and the V4 workbench with a local, secret-free JSON profile."""
import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from urllib.parse import urlsplit

from .provider import Chat, endpoint, request

REPO = Path(__file__).resolve().parents[2]
DEFAULT = REPO.parent / "Mini-Me-Local" / "memory-v4"


def settings(path):
    cfg = json.loads(path.read_text(encoding="utf-8-sig"))
    chat = cfg["chat"]
    retain = cfg["retain"]
    Chat(chat["url"], chat["model"], chat.get("key_env", ""))
    url = retain["url"].rstrip("/")
    parts = urlsplit(url)
    if parts.hostname == "host.docker.internal" and not retain.get("key_env"):
        endpoint(url.replace("host.docker.internal", "127.0.0.1"), local=True)
    else:
        endpoint(url)
    key = os.environ.get(retain.get("key_env", ""), "")
    if not key and parts.hostname != "host.docker.internal":
        raise ValueError("缺少提取模型的密钥环境变量")
    model = retain["model"]
    extra = {}
    if model == "MiniMax-M3":
        extra = {"thinking": {"type": "disabled"}}
    elif model == "MiniMax-M3.1-Flash":
        extra = {"reasoning_effort": "low"}
    return dict(MINIME_MODEL_DIR=path.parent.resolve().as_posix(),
                MINIME_CHAT_URL=chat["url"], MINIME_CHAT_MODEL=chat["model"],
                MINIME_CHAT_KEY_ENV=chat.get("key_env", ""),
                MINIME_RETAIN_LABEL=f"{model} @ {parts.netloc}",
                MINIME_HS_URL="http://127.0.0.1:8894", MINIME_CONTROL_PORT="9994",
                HINDSIGHT_API_LLM_PROVIDER=retain["provider"],
                HINDSIGHT_API_LLM_MODEL=model, HINDSIGHT_API_LLM_BASE_URL=url,
                HINDSIGHT_API_LLM_API_KEY=key or "ollama",
                HINDSIGHT_API_LLM_EXTRA_BODY=json.dumps(extra, separators=(",", ":")))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=DEFAULT / "settings.local.json")
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()
    folder = args.config.resolve().parent
    if folder.is_relative_to(REPO):
        parser.error("请在仓库外配置模型和审核目录")
    env = settings(args.config.resolve())
    try:
        existing = request("http://127.0.0.1:8804/api/status", timeout=2, local=True)
    except ValueError:
        existing = None
    if existing is not None:
        if not existing.get("hindsight"):
            raise SystemExit("端口 8804 已占用")
        print("V4.0 已在运行。如已修改配置，先停止原工作台再启动。")
        if not args.no_browser:
            import webbrowser
            webbrowser.open("http://127.0.0.1:8804/chat")
        return
    docker = shutil.which("docker")
    if not docker:
        raise SystemExit("请先安装 Docker Desktop")
    if subprocess.run([docker, "info", "--format", "{{.ServerVersion}}"],
                      stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode:
        subprocess.run([docker, "desktop", "start"], check=True)
    print("启动本机 Hindsight、向量模型与重排模型…", flush=True)
    subprocess.run([docker, "compose", "-f", str(REPO / "compose.hindsight.yaml"), "up", "-d"],
                   env=dict(os.environ, **env), check=True)
    for _ in range(180):
        try:
            if request(env["MINIME_HS_URL"] + "/health", local=True, timeout=4).get("status") == "healthy":
                break
        except ValueError:
            pass
        time.sleep(2)
    else:
        raise SystemExit("Hindsight 未就绪，请检查 Docker 日志")
    os.environ.update({k: v for k, v in env.items() if k.startswith("MINIME_")})
    from mini_me.demo.__main__ import main as serve
    sys.argv = ["mini_me.demo", "--root", str(folder.parent / "sft"), "--port", "8804",
                "--memory-dir", str(folder / "approvals"), "--hindsight", "mini-me-personal"]
    if not args.no_browser:
        sys.argv.append("--open")
    serve()


if __name__ == "__main__":
    main()
