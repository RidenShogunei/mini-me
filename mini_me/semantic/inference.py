"""Local GPU worker for guided, single-field classification with Qwen2.5.

Only the next-token vocabulary is restricted. IDs and JSON scaffolding are
fixed by the caller. Different examples never share any variable context.
"""

import json
import os
import sys
from pathlib import Path


class Decoder:
    def __init__(self, folder):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable")
        folder = Path(folder).resolve(strict=True)
        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(
            folder, trust_remote_code=False, local_files_only=True
        )
        self.llm = AutoModelForCausalLM.from_pretrained(
            folder, trust_remote_code=False, local_files_only=True, use_safetensors=True,
            torch_dtype=torch.bfloat16, attn_implementation="sdpa", device_map={"": 0}
        ).eval()
        self.keys = None
        self.kv = None
        self.small = self.llm.config.hidden_size < 2000

    def encode(self, prompt, suffix):
        # Text from input files must not be interpreted as chat protocol.
        prompt = prompt.replace("<|", "<\u200b|")
        return self.tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True
        ) + suffix

    def _prefix(self, tokens):
        if self.keys != tokens:
            self.kv = None
            if tokens:
                ids = self.torch.tensor([tokens], device="cuda")
                states = self.llm.model(input_ids=ids, use_cache=True).past_key_values
                self.kv = tuple((k, v) for k, v in states)
            self.keys = tokens

    def _batch(self, batch, weight):
        from transformers import DynamicCache

        torch = self.torch
        n = len(batch)
        width = max(map(len, batch))
        pad = self.tokenizer.pad_token_id
        ids = torch.tensor([x + [pad] * (width - len(x)) for x in batch], device="cuda")
        last = torch.tensor([len(x) - 1 for x in batch], device="cuda")
        cache = DynamicCache()
        if self.kv:
            for i, (key, value) in enumerate(self.kv):
                cache.update(key.expand(n, -1, -1, -1), value.expand(n, -1, -1, -1), i)
        hidden = self.llm.model(input_ids=ids, past_key_values=cache, use_cache=True).last_hidden_state
        # Causal attention prevents right padding from affecting an earlier position.
        final = hidden[torch.arange(n, device="cuda"), last].float()
        return (final @ weight.T).cpu().tolist()

    def classify(self, prompts, suffixes, choices, *, shared=True):
        torch = self.torch
        ids = [self.tokenizer.encode(s, add_special_tokens=False) for s in choices]
        if not all(len(i) == 1 for i in ids) or len(set(i[0] for i in ids)) != len(ids):
            raise ValueError("选项需要互异的单个 token")
        full = [self.encode(p, s) for p, s in zip(prompts, suffixes, strict=True)]
        encoded = self.tokenizer(full, add_special_tokens=False, truncation=False).input_ids
        if not encoded or max(map(len, encoded)) > self.llm.config.max_position_embeddings:
            raise ValueError("无输入或超出上下文")
        prefix = os.path.commonprefix(encoded)[:-1] if shared and len(encoded) > 1 else []
        result = [None] * len(full)
        order = sorted(range(len(encoded)), key=lambda i: len(encoded[i]))
        with torch.inference_mode():
            self._prefix(prefix)
            weight = self.llm.get_output_embeddings().weight[[i[0] for i in ids]].float()
            pos = 0
            while pos < len(order):
                total = len(encoded[order[pos]])
                width = max(1, total - len(prefix))
                size = max(1, min((40000 if self.small else 13200) // total,
                                  (4200 if self.small else 1480) // width, 96))
                size = min(size, len(order) - pos)
                while size > 1 and len(encoded[order[pos + size - 1]]) > total + max(8, width // 4):
                    size = max(1, size // 2)
                while True:
                    indexes = order[pos:pos + size]
                    try:
                        logits = self._batch([encoded[i][len(prefix):] for i in indexes], weight)
                        break
                    except torch.cuda.OutOfMemoryError:
                        if size == 1:
                            raise
                        size = max(1, size // 2)
                        torch.cuda.empty_cache()
                for i, values in zip(indexes, logits, strict=True):
                    result[i] = values
                pos += size
        return result


def main():
    import traceback

    try:
        model = Decoder(sys.argv[1])
        print(json.dumps({"ready": True, "model": model.llm.config.model_type}), flush=True)
        for line in sys.stdin:
            packet = json.loads(line)
            answer = model.classify(**packet)
            print(json.dumps(answer, allow_nan=False), flush=True)
    except Exception as exc:
        print(json.dumps({"error": type(exc).__name__,
                          "lines": [f.lineno for f in traceback.extract_tb(exc.__traceback__)]}), flush=True)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
