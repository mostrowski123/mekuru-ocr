#!/usr/bin/env python
"""Fail if version pins shared by requirements.txt and modal_app.py disagree.

Dependabot only updates requirements.txt; the Modal image in modal_app.py
duplicates those pins and must be bumped in the same change. This check
compares every package that carries a version specifier in both files.

Usage: check_pin_sync.py [requirements.txt] [modal_app.py]
"""

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

REQ_RE = re.compile(r"^([A-Za-z0-9][A-Za-z0-9._-]*)(\[[^\]]*\])?\s*([<>=!~].*)$")


def canon(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def parse_requirements(text: str) -> "dict[str, str]":
    pins = {}
    for line in text.splitlines():
        line = line.split("#", 1)[0].strip()
        m = REQ_RE.match(line)
        if m:
            pins[canon(m.group(1))] = m.group(3).replace(" ", "")
    return pins


def parse_modal(text: str) -> "dict[str, str]":
    pins = {}
    literals = re.findall(r'"([^"\n]+)"', text) + re.findall(r"'([^'\n]+)'", text)
    for lit in literals:
        m = REQ_RE.match(lit.strip())
        if m:
            pins[canon(m.group(1))] = m.group(3).replace(" ", "")
    return pins


def main() -> int:
    req_path = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "requirements.txt"
    modal_path = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "modal_app.py"
    req = parse_requirements(req_path.read_text(encoding="utf-8"))
    modal = parse_modal(modal_path.read_text(encoding="utf-8"))
    shared = sorted(req.keys() & modal.keys())
    drift = {name: (req[name], modal[name]) for name in shared if req[name] != modal[name]}
    if drift:
        print(f"Pin drift between {req_path.name} and {modal_path.name}:")
        for name, (r_spec, m_spec) in drift.items():
            print(f"  {name}: {req_path.name} has {r_spec!r}, {modal_path.name} has {m_spec!r}")
        return 1
    print(f"OK: {len(shared)} shared pins in sync: {', '.join(shared)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
