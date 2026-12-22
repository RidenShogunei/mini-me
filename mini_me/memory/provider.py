"""Local Hindsight HTTP transport and write-endpoint validation."""
import json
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


def request(url, method="GET", data=None, *, timeout=180):
    endpoint(url.partition("?")[0], local=True)
    headers = {"Content-Type": "application/json"}
    body = None if data is None else json.dumps(data, ensure_ascii=False).encode()
    client = urllib.request.build_opener(NoRedirect(), urllib.request.ProxyHandler({}))
    req = urllib.request.Request(url, headers=headers, method=method, data=body)
    try:
        with client.open(req, timeout=timeout) as response:
            raw = response.read(8 * 1024 * 1024)
            return json.loads(raw) if raw else {}
    except urllib.error.HTTPError as error:
        raise ValueError(f"服务请求失败 HTTP {error.code}，请检查配置和额度") from None
    except (OSError, ValueError):
        raise ValueError("服务未返回有效结果，请检查服务状态") from None
