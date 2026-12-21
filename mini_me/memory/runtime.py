"""Verify local weights and disable Python networking before model imports."""

import json
import os
import sys


def offline():
    os.environ.update(HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1",
                      TOKENIZERS_PARALLELISM="false")
    attempts = []

    def audit(event, args):
        if event in {"socket.connect", "socket.getaddrinfo", "socket.sendto"}:
            attempts.append(event)
            raise PermissionError("offline only")

    sys.addaudithook(audit)
    return attempts


def write(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf8")


def load_v8(root):
    from peft import PeftModel
    from mini_me.clean.pipeline import _digest
    from mini_me.sft.adapter import quantized
    from mini_me.sft.preflight import tokenizer, tokenizer_id

    base = root / "base-check/models/Qwen3.5-4B"
    adapter = root / "sft/qlora-v8"
    run = json.loads((adapter / "run.json").read_text("utf8"))
    if (tokenizer_id(base) != run["tokenizer"] or
            any(_digest(base / name) != sha for name, sha in run["base"].items()) or
            _digest(adapter / "adapter_model.safetensors") != run["adapter"] or
            _digest(adapter / "adapter_config.json") != run["adapter_config"]):
        raise ValueError("model hash mismatch")
    model = PeftModel.from_pretrained(quantized(base), adapter, adapter_name="v8",
                                      local_files_only=True, is_trainable=False)
    return tokenizer(base), model.eval().requires_grad_(False), run["adapter"]
