"""Apply verified, chronological exchanges to a frozen sample index."""

from .sources import read_checked
from mini_me.clean.pipeline import _digest
from mini_me.clean.privacy import CREDENTIAL, _normalized


def read_context(path, index):
    checksum = _digest(path)
    records = read_checked(path, checksum)
    by_ref = {}
    for record, entry in zip(records, index, strict=True):
        ref = entry["ref"]
        if ref in by_ref or record["ref"] != ref or record["split"] != entry["split"]:
            raise ValueError("多轮记录与冻结分区不匹配")
        prefix = record["prefix"]
        if len(prefix) > 6 or len(prefix) != 2 * len(record["evidence"]):
            raise ValueError("多轮来源或轮数不完整")
        for i, message in enumerate(prefix):
            value = message["content"]
            if (message["role"] != ("user", "assistant")[i % 2] or not value.strip()
                    or any(mark in value for mark in ("<|", "<think>", "</think>", "<tool_", "<begin_chat>"))
                    or CREDENTIAL.search(_normalized(value.replace("\n", ""))[0].strip())):
                raise ValueError("多轮消息角色或内容异常")
        by_ref[ref] = prefix
    return checksum, by_ref


def fitted_prompt(tok, prefix, latest, limit, reserve=512):
    """Drop oldest complete exchanges. Budget depends only on the visible prompt."""
    def fits(messages):
        encoded = tok.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                          enable_thinking=False)
        ids = encoded["input_ids"] if hasattr(encoded, "keys") else encoded
        return len(ids) + reserve <= limit

    if prefix:
        prefix = list(prefix)
        while prefix:
            messages = prefix + latest
            if fits(messages):
                return messages
            if len(prefix) == 2:
                # Preserve the person's full earlier reply. Shorten only a long
                # interlocutor message, showing the omission to both models.
                content = prefix[0]["content"]
                if len(content) > 512:
                    excerpt = content[:256] + "\n〔中段省略〕\n" + content[-256:]
                    messages = [dict(role="user", content=excerpt), prefix[1], *latest]
                    if fits(messages):
                        return messages
            prefix = prefix[2:]
    return latest
