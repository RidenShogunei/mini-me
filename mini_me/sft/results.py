"""Read evaluation results and replace them atomically after serialization."""

import json


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def store(path, obj):
    tmp = path.with_suffix(".partial")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, allow_nan=False), encoding="utf8")
    tmp.replace(path)
