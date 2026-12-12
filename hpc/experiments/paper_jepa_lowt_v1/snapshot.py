"""Verify the immutable PBS source snapshot before any worker imports it."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            value.update(block)
    return value.hexdigest()


def main():
    root = Path(os.environ["LSS_CODE_ROOT"]).resolve()
    manifest = json.loads((root / "hashes.json").read_text())
    actual = {str(path.relative_to(root)): digest(path) for path in root.rglob("*")
              if path.is_file() and path.name != "hashes.json" and "__pycache__" not in path.parts}
    if actual != manifest:
        raise ValueError("PBS source snapshot hash manifest changed")
    print("SNAPSHOT_OK", len(actual), digest(root / "hashes.json"), flush=True)


if __name__ == "__main__":
    main()
