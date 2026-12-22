"""Read-only checks on the Git index. Run at the Mini-Me repository root."""

import argparse
import json
import os
import subprocess
import sys
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory


def snapshot(root):
    """Materialize only regular source files. Do not follow tracked symlinks."""
    entries = subprocess.check_output(["git", "ls-files", "--stage", "-z"])
    sources = []
    copies = defaultdict(list)
    for entry in entries.split(b"\0"):
        if not entry:
            continue
        metadata, name = entry.split(b"\t", 1)
        mode, oid, stage = metadata.split()
        if stage != b"0":
            raise SystemExit("Resolve the unmerged index before checking.")
        if mode not in (b"100644", b"100755"):
            continue
        if name.endswith((b".py", b".js", b".css", b".html", b".cmd", b".sh")):
            copies[oid].append(os.fsdecode(name))
        if name.endswith((b".py", b".js")):
            sources.append(name)
    if sources:
        subprocess.run(["git", "checkout-index", "--prefix=" + root.as_posix() + "/", "-z", "--stdin"],
                       input=b"\0".join(sources) + b"\0", check=True)
    for paths in copies.values():
        if len(paths) > 1:
            print("Review identical files:", ", ".join(paths))
    return [root / os.fsdecode(name) for name in sources]


def review(root):
    # Only the application is checked for architectural duplication. Synthetic
    # tests deliberately repeat similar fixtures to make expected behavior clear.
    result = subprocess.run([
        sys.executable, "-I", "-B", "-m", "pylint", "--persistent=no", "--reports=no",
        "--disable=all", "--enable=cyclic-import,duplicate-code,unused-private-member,too-many-branches",
        "--min-similarity-lines=8", "--output-format=json", "mini_me",
    ], cwd=root, stdout=subprocess.PIPE)
    if result.returncode < 0 or result.returncode & (1 | 2 | 32):
        raise SystemExit(f"Pylint failed ({result.returncode}). Check requirements/quality.txt.")
    cycles = 0
    for item in json.loads(result.stdout):
        blocking = item["symbol"] == "cyclic-import"
        cycles += blocking
        message = item["message"].splitlines()
        # Keep locations for duplicate blocks without printing the code itself.
        detail = " ".join(line for line in message[1:] if line.startswith("=="))
        print("BLOCK" if blocking else "Review", item["path"], item["line"], message[0], detail)
    if cycles:
        raise SystemExit(f"Found {cycles} import cycle(s).")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true", help="local pre-commit checks only")
    args = parser.parse_args()
    with TemporaryDirectory(prefix="mini-me-check-") as tmp:
        root = Path(tmp)
        paths = snapshot(root)
        for path in paths:
            if path.suffix == ".py":
                compile(path.read_bytes(), str(path.relative_to(root)), "exec")
            elif not args.quick:
                subprocess.run(["node", "--check", str(path)], check=True)
        ruff = [sys.executable, "-I", "-B", "-m", "ruff"]
        if args.quick and subprocess.run(ruff + ["--version"], stdout=subprocess.DEVNULL,
                                         stderr=subprocess.DEVNULL).returncode:
            print("Ruff unavailable. Only Python syntax checked locally. Install requirements/quality.txt.")
        else:
            subprocess.run(ruff + ["check", "--isolated", "--no-cache", "--select", "F",
                                   "--output-format", "concise", "."], cwd=root, check=True)
        if not args.quick:
            review(root)
        print(f"Checked {len(paths)} staged source files ({'quick' if args.quick else 'full'}).")


if __name__ == "__main__":
    main()
