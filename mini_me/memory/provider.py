"""Provider for evidence selection and post-generation review. Secrets stay in env."""
import json
import os
import re
import urllib.error
import urllib.request
from urllib.parse import urlsplit


def endpoint(url, *, local=False):
    parts = urlsplit(url)
    loopback = parts.hostname in ("localhost", "127.0.0.1", "::1")
    if (not parts.hostname or parts.username is not None or parts.fragment or parts.query
            or (local and not loopback) or "\\" in url or any(c.isspace() for c in url)
            or parts.scheme not in (("https", "http") if loopback else ("https",))):
        raise ValueError("请使用本机服务或 HTTPS 模型地址")
    return parts


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args):
        return None


def request(url, method="GET", data=None, *, token="", timeout=180, local=False):
    endpoint(url.partition("?")[0] if local else url, local=local)
    headers = {"Content-Type": "application/json"}
    if token:
        headers["Authorization"] = "Bearer " + token
    body = None if data is None else json.dumps(data, ensure_ascii=False).encode()
    client = urllib.request.build_opener(NoRedirect(), *([urllib.request.ProxyHandler({})] if local else []))
    req = urllib.request.Request(url, headers=headers, method=method, data=body)
    try:
        with client.open(req, timeout=timeout) as response:
            raw = response.read(8 * 1024 * 1024)
            return json.loads(raw) if raw else {}
    except urllib.error.HTTPError as error:
        raise ValueError(f"服务请求失败 HTTP {error.code}，请检查配置和额度") from None
    except (OSError, ValueError):
        raise ValueError("服务未返回有效结果，请检查服务状态") from None


class Chat:
    """OpenAI chat completions including MiniMax, DashScope and local Ollama."""
    def __init__(self, url, model, key_env=""):
        self.url = url.rstrip("/")
        parts = endpoint(self.url)
        self.local = parts.hostname in ("localhost", "127.0.0.1", "::1")
        self.model = model
        self.destination = parts.netloc
        self.key = os.environ.get(key_env, "") if key_env else ""
        if not model or (not self.local and not self.key):
            raise ValueError("模型或密钥环境变量未配置")

    def __call__(self, system, payload, *, max_tokens=2048):
        body = dict(model=self.model, temperature=0.1, max_tokens=max_tokens,
                    messages=[dict(role="system", content=system),
                              dict(role="user", content=json.dumps(payload, ensure_ascii=False))])
        if self.model == "MiniMax-M3":
            body["thinking"] = {"type": "disabled"}
        elif self.model == "MiniMax-M3.1-Flash":
            body["reasoning_effort"] = "low"
        result = request(self.url + "/chat/completions", "POST", body, token=self.key, local=self.local)
        if not isinstance(result, dict) or not result.get("choices"):
            raise ValueError("模型未返回候选，请检查额度、模型名称及接口配置")
        try:
            choice = result["choices"][0]
            if choice.get("finish_reason") == "length":
                raise ValueError
            text = choice["message"]["content"].strip()
            text = re.sub(r"^<think>.*?</think>", "", text, flags=re.S).strip()
            if text.startswith("```") and text.endswith("```"):
                text = text.split("\n", 1)[1][:-3]
            out = json.loads(text)
            if isinstance(out, dict):
                return out
        except (ValueError, TypeError, IndexError, KeyError, AttributeError):
            pass
        raise ValueError("模型未返回完整 JSON 对象")
