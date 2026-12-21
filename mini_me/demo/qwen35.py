"""Qwen3.5 prompt for short conversational judgments."""

from mini_me.demo.thinking_parser import parse_thinking_output


def brief_prompt(tokenizer, messages):
    """Prefill a neutral cue inside the native open block. Never force a close."""
    prompt = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=True
    )
    if not prompt.endswith("<|im_start|>assistant\n<think>\n"):
        raise ValueError("需要由 Qwen3.5 聊天模板打开思考块")
    return tokenizer.encode(prompt, add_special_tokens=False) + tokenizer.encode(
        "简短判断：", add_special_tokens=False
    )


class _PresencePenalty:
    """Subtract once per distinct generated token, including inside the open block."""

    def __init__(self, width):
        self.width = width

    def __call__(self, input_ids, scores):
        generated = input_ids[:, self.width:]
        return scores.scatter(1, generated, scores.gather(1, generated) - 1.5)


class _ThinkingLimit:
    """Reserve room for a reply, once per batch, only on still-open rows."""

    def __init__(self, width, transition):
        self.width = width
        self.transition = transition
        self.intervened = None

    def __call__(self, input_ids, scores):
        step = input_ids.shape[1] - self.width - 256
        if step < 0 or step >= len(self.transition):
            return scores
        if step == 0:
            self.intervened = (input_ids[:, self.width:] != self.transition[1]).all(dim=1)
        forced = scores.new_full(scores.shape, float("-inf"))
        forced[:, self.transition[step]] = 0
        return forced.where(self.intervened[:, None], scores)


def brief_options(tokenizer, width, *, bounded=False):
    """Use the model card's general Thinking sampling settings on Transformers 5."""
    from transformers import GenerationConfig

    pad = tokenizer.pad_token_id
    config = GenerationConfig(
        pad_token_id=pad, eos_token_id=list(dict.fromkeys([tokenizer.eos_token_id, pad])),
        max_new_tokens=768, use_cache=True, do_sample=True, temperature=1.0,
        top_k=20, top_p=0.95, repetition_penalty=1.0,
    )
    processors = [_PresencePenalty(width)]
    if bounded:
        transition = tokenizer.encode("\n</think>\n\n", add_special_tokens=False)
        if len(transition) != 3 or tokenizer.decode(transition[1:2]) != "</think>":
            raise ValueError("结束标记必须对应一个独立 token，并保留模板换行")
        processors.append(_ThinkingLimit(width, transition))
    return dict(generation_config=config, logits_processor=processors)


def brief_result(text, *, ended):
    """Never display an unfinished answer or a malformed reasoning block."""
    if not ended:
        return "limit", ""
    status, answer = parse_thinking_output(text, open_in_prompt=True)
    if status != "complete":
        return status, ""
    if "<think>" in text or text.count("</think>") != 1 or not text.partition("</think>")[0].strip():
        return "invalid_block", ""
    return status, answer


def brief_decode(model, tokenizer, ids, *, bounded=True, stopping_criteria=None, logits_processor=None):
    """Decode one prepared prompt. Only the visible reply can enter chat history."""
    import torch

    inputs = torch.tensor([ids], device=model.device)
    options = brief_options(tokenizer, len(ids), bounded=bounded)
    if logits_processor:
        options["logits_processor"][:0] = logits_processor
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        output = model.generate(input_ids=inputs, attention_mask=torch.ones_like(inputs),
                                stopping_criteria=stopping_criteria, **options)
    tokens = output[0, len(ids):].tolist()
    ended = bool(tokens and tokens[-1] in options["generation_config"].eos_token_id)
    if ended:
        tokens.pop()
    text = tokenizer.decode(tokens, skip_special_tokens=False)
    stopped = any(rule.stopped for rule in stopping_criteria or ())
    status, answer = brief_result(text, ended=ended or stopped)
    if bounded and status == "complete":
        flags = options["logits_processor"][-1].intervened
        if flags is not None and flags[0].item():
            status = "budgeted"
    return dict(status=status, text=answer, ended=ended, generated_tokens=len(tokens))


def brief_reply(model, tokenizer, messages, *, bounded=False):
    """Run one local text-only turn with an already loaded Qwen3.5-4B on CUDA."""
    result = brief_decode(model, tokenizer, brief_prompt(tokenizer, messages), bounded=bounded)
    return result["status"], result["text"]
