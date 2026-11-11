"""Manage the CineMatch keyring. Key material is never printed.

    python -m cinematch.security.keys init     # create secrets/keyring.json (no-op if present)
    python -m cinematch.security.keys rotate   # new key for new files; old keys kept for reading
    python -m cinematch.security.keys list     # key ids + creation dates
    python -m cinematch.security.keys check    # loads, permissions are 600, encrypt/decrypt works

The keyring lives at $CINEMATCH_KEYRING or <project>/secrets/keyring.json. Keep a copy of
it somewhere off this machine (password manager, USB stick): without it, encrypted models
and backups cannot be read.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

from cinematch.security.crypto import (
    DecryptionError,
    Keyring,
    KeyringError,
    decrypt,
    default_keyring_path,
    encrypt,
)


def cmd_init(args) -> dict:
    """Create the keyring if there is none (an existing one is never overwritten)."""
    path = default_keyring_path()
    if path.exists():
        ring = Keyring.load(path)
        return {"created": False, "path": str(path), "current": ring.current,
                "keys": len(ring.keys)}  # fmt: skip
    ring = Keyring.create(path)
    print(f"created {path} (key {ring.current}, mode 600). Keep a copy of this file "
          "somewhere safe - without it encrypted models and backups cannot be read.",
          file=sys.stderr)  # fmt: skip
    return {"created": True, "path": str(path), "current": ring.current, "keys": 1}


def cmd_rotate(args) -> dict:
    """Add a new key and make it current; old keys stay for old files."""
    ring = Keyring.load()
    old = ring.current
    new = ring.rotate()
    return {"previous": old, "current": new, "keys": len(ring.keys), "path": str(ring.path)}


def cmd_list(args) -> dict:
    """Key ids and creation dates (never the keys themselves)."""
    ring = Keyring.load()
    return {"path": str(ring.path), "current": ring.current,
            "keys": [{"id": kid, "created": ring.created.get(kid, ""),
                      "current": kid == ring.current} for kid in ring.keys]}  # fmt: skip


def cmd_check(args) -> dict:
    """Check the keyring: loads, file mode 600, and an encrypt/decrypt/tamper round trip works."""
    ring = Keyring.load()
    problems = []
    if ring.loose_permissions():
        problems.append(f"{ring.path} is readable by other users - run: chmod 600 {ring.path}")
    blob = encrypt(b"cinematch", "keyring-check", ring)
    if decrypt(blob, "keyring-check", ring) != b"cinematch":
        problems.append("encrypt/decrypt round trip failed")
    try:
        decrypt(blob[:-1] + bytes([blob[-1] ^ 1]), "keyring-check", ring)
        problems.append("a modified ciphertext was accepted")
    except DecryptionError:
        pass
    return {"ok": not problems, "path": str(ring.path), "current": ring.current,
            "keys": len(ring.keys), "problems": problems}  # fmt: skip


COMMANDS = {"init": cmd_init, "rotate": cmd_rotate, "list": cmd_list, "check": cmd_check}


def main(argv: list[str] | None = None) -> int:
    """CLI: init, rotate, list or check; returns the exit code."""
    parser = argparse.ArgumentParser(description="Manage the CineMatch encryption keyring")
    parser.add_argument("command", choices=COMMANDS)
    args = parser.parse_args(argv)
    try:
        out = COMMANDS[args.command](args)
    except KeyringError as exc:
        print(json.dumps({"ok": False, "error": str(exc)}))
        return 1
    print(json.dumps(out))
    return 0 if out.get("ok", True) else 1


if __name__ == "__main__":
    os.umask(0o077)
    sys.exit(main())
