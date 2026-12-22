"""Shared chat input encoding for the workbench, memory CLI and benchmarks."""

from .qwen35 import brief_prompt
from .repetition import repair_history

V8_ROLE = ("你是对话中原先的回复者。请用自然的中文口语直接接对方最后一句，优先回应最新条件，通常一两句话就够。"
           "只根据对话和记录说自己的具体经历、近况、计划或承诺。分清自己和别人、过去和现在。"
           "有冲突先核实，没依据就别编，不要代替对方说话。不要解释自己的回答。")


def prompt_ids(tok, messages, *, v8, thinking, protection):
    prompt = repair_history(messages) if protection else messages
    if v8:
        role = V8_ROLE
        while prompt and prompt[0]["role"] == "system":
            role += "\n" + prompt[0]["content"]
            prompt = prompt[1:]
        prompt = [dict(role="system", content=role), *prompt]
    if thinking:
        return brief_prompt(tok, prompt)
    encoded = tok.apply_chat_template(prompt, tokenize=True, add_generation_prompt=True,
                                      enable_thinking=False)
    return encoded if isinstance(encoded, list) else encoded["input_ids"]
