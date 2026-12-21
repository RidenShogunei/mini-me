"""Separate explicit reasoning blocks from displayable model text."""


def parse_thinking_output(text, *, open_in_prompt=False):
    """Return a status and displayable answer, without exposing unfinished reasoning."""
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    close = "</think>"
    opening = "<think>"
    if close in text:
        answer = text.rsplit(close, 1)[1].strip()
        if opening in answer:
            return "incomplete_thinking", ""
        return ("complete", answer) if answer else ("empty_answer", "")
    if open_in_prompt or opening in text:
        return "incomplete_thinking", ""
    answer = text.strip()
    return ("direct_answer", answer) if answer else ("empty_answer", "")
