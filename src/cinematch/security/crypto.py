"""Authenticated encryption for CineMatch artifacts: AES-256-GCM with a rotating keyring.

Why AES-GCM: it gives confidentiality *and* integrity. A model file that was modified
on disk (or swapped for another file) fails authentication and is refused, instead of
silently serving something else.

Keyring (secrets/keyring.json, never in git, mode 600):
    {"format": 1, "current": "<kid>", "keys": {"<kid>": {"key": "<base64>", "created": ...}}}
Every ciphertext records the id of the key that produced it, so after `rotate` new files
use the new key while files written with older keys stay readable.
Location: $CINEMATCH_KEYRING, otherwise <project>/secrets/keyring.json. In Docker the
keyring is a compose secret mounted at /run/secrets/cinematch_keyring.

Two formats
  blob    MAGIC "CMENC1" | key id (12) | nonce (12) | ciphertext+tag
          for files that fit in memory (model factors); AAD = header + purpose
  stream  MAGIC "CMSTR1" | key id (12) | nonce prefix (7) | records
          record = final flag (1) | length (4) | ciphertext+tag of a <=1 MiB chunk
          nonce = prefix | chunk counter (4) | final flag (1); AAD = header + purpose
          for backups of any size, without a plaintext copy on disk. Reordering,
          dropping, truncating or appending chunks all fail authentication.
The `purpose` (e.g. "model-factors", "backup") is authenticated too, so a backup file
can never be accepted as a model and vice versa.
"""

from __future__ import annotations

import base64
import hashlib
import io
import json
import os
import stat
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import BinaryIO

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

MAGIC = b"CMENC1"
STREAM_MAGIC = b"CMSTR1"
KID_LEN = 12
NONCE_LEN = 12
CHUNK = 1 << 20
PURPOSE_FACTORS = "model-factors"
PURPOSE_BACKUP = "backup"


class KeyringError(RuntimeError):
    """No usable keyring (missing, unreadable, malformed)."""


class DecryptionError(RuntimeError):
    """Not our format, unknown key, or the data failed authentication (tampered / wrong key)."""


def default_keyring_path() -> Path:
    """Keyring location: $CINEMATCH_KEYRING, else secrets/keyring.json in the repo."""
    env = os.environ.get("CINEMATCH_KEYRING")
    if env:
        return Path(env)
    from cinematch.utils.config import PROJECT_ROOT

    return PROJECT_ROOT / "secrets" / "keyring.json"


def key_id(key: bytes) -> str:
    """Short public id of a key (first characters of its SHA-256), stored in every encrypted
    file.
    """
    return hashlib.sha256(key).hexdigest()[:KID_LEN]


@dataclass
class Keyring:
    """The AES-256 keys: the current one encrypts, all of them can decrypt (so rotation keeps old
    files readable).
    """
    current: str
    keys: dict[str, bytes]
    created: dict[str, str] = field(default_factory=dict)
    path: Path | None = None

    # ---------------------------------------------------------------- files
    @classmethod
    def load(cls, path: str | Path | None = None) -> "Keyring":
        """Load the keyring file; raise KeyringError with a fix if it is missing or broken."""
        path = Path(path) if path else default_keyring_path()
        try:
            raw = json.loads(path.read_text())
            keys = {kid: base64.b64decode(v["key"]) for kid, v in raw["keys"].items()}
            ring = cls(raw["current"], keys, {k: v.get("created", "") for k, v in
                                              raw["keys"].items()}, path)  # fmt: skip
        except FileNotFoundError:
            raise KeyringError(f"no keyring at {path} - create one with `make keys`") from None
        except (OSError, ValueError, KeyError, TypeError) as exc:
            raise KeyringError(f"keyring {path} is unreadable or malformed: {exc}") from exc
        for kid, key in ring.keys.items():
            if len(key) != 32 or key_id(key) != kid:
                raise KeyringError(f"keyring {path}: key {kid} is corrupt")
        if ring.current not in ring.keys:
            raise KeyringError(f"keyring {path}: current key {ring.current} missing")
        return ring

    @classmethod
    def create(cls, path: str | Path | None = None) -> "Keyring":
        """Create a new keyring with one random key, readable only by the owner (mode 600)."""
        path = Path(path) if path else default_keyring_path()
        if path.exists():
            raise KeyringError(f"{path} already exists - use `rotate` to add a new key")
        key = AESGCM.generate_key(bit_length=256)
        ring = cls(key_id(key), {key_id(key): key}, {key_id(key): _now()}, path)
        ring._write(new=True)
        return ring

    def rotate(self) -> str:
        """New current key; old keys stay so existing files remain readable."""
        key = AESGCM.generate_key(bit_length=256)
        kid = key_id(key)
        self.keys[kid], self.created[kid], self.current = key, _now(), kid
        self._write(new=False)
        return kid

    def _write(self, new: bool) -> None:
        assert self.path is not None
        if not self.path.parent.exists():
            self.path.parent.mkdir(mode=0o700, parents=True)
        data = {"format": 1, "current": self.current,
                "keys": {kid: {"key": base64.b64encode(k).decode(),
                               "created": self.created.get(kid, "")}
                         for kid, k in self.keys.items()}}  # fmt: skip
        tmp = self.path.with_name(f".{self.path.name}.{os.getpid()}.tmp")
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)  # never world-readable
        try:
            with os.fdopen(fd, "w") as fh:
                json.dump(data, fh, indent=2)
                fh.flush()
                os.fsync(fh.fileno())
            if new:
                os.link(tmp, self.path)  # atomic and fails if the file appeared meanwhile
            else:
                tmp.replace(self.path)
        except FileExistsError:
            raise KeyringError(f"{self.path} already exists") from None
        finally:
            tmp.unlink(missing_ok=True)

    def key(self, kid: str) -> bytes:
        """The key with this id; KeyringError if the keyring does not have it."""
        try:
            return self.keys[kid]
        except KeyError:
            raise DecryptionError(f"key {kid} is not in the keyring (was it removed?)") from None

    def loose_permissions(self) -> bool:
        """True if group/others can read the keyring file (it should be 600)."""
        if self.path is None or not self.path.exists():
            return False
        return bool(self.path.stat().st_mode & (stat.S_IRWXG | stat.S_IRWXO))


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _ring(keyring: Keyring | None) -> Keyring:
    return keyring or Keyring.load()


# ------------------------------------------------------------------ blob format
def encrypt(data: bytes, purpose: str, keyring: Keyring | None = None) -> bytes:
    """Encrypt bytes with AES-256-GCM; `purpose` is authenticated, so a file only opens for its
    own use.
    """
    ring = _ring(keyring)
    header = MAGIC + ring.current.encode() + os.urandom(NONCE_LEN)
    nonce = header[-NONCE_LEN:]
    return header + AESGCM(ring.key(ring.current)).encrypt(nonce, data, header + purpose.encode())


def is_encrypted(blob: bytes) -> bool:
    """True if the bytes start with the CineMatch encryption header."""
    return blob[: len(MAGIC)] == MAGIC


def decrypt(blob: bytes, purpose: str, keyring: Keyring | None = None) -> bytes:
    """Decrypt and verify bytes from `encrypt`; any change to the data, header or purpose raises
    DecryptionError.
    """
    if not is_encrypted(blob):
        raise DecryptionError("not an encrypted CineMatch artifact")
    head_len = len(MAGIC) + KID_LEN + NONCE_LEN
    if len(blob) < head_len + 16:
        raise DecryptionError("encrypted artifact is truncated")
    header = blob[:head_len]
    kid = header[len(MAGIC): len(MAGIC) + KID_LEN].decode("ascii", "replace")
    try:
        key = _ring(keyring).key(kid)
        return AESGCM(key).decrypt(header[-NONCE_LEN:], blob[head_len:],
                                   header + purpose.encode())  # fmt: skip
    except InvalidTag:
        raise DecryptionError(
            "authentication failed: the file was modified, or it is not a "
            f"'{purpose}' artifact"
        ) from None


def write_encrypted(path: str | Path, data: bytes, purpose: str,
                    keyring: Keyring | None = None) -> Path:  # fmt: skip
    """Atomic write: readers never see a half-written file."""
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(encrypt(data, purpose, keyring))
    tmp.replace(path)
    return path


def read_maybe_encrypted(path: str | Path, purpose: str, keyring: Keyring | None = None,
                         allow_plaintext: bool = True) -> bytes:  # fmt: skip
    """Read a file and decrypt it; plaintext is accepted only when `allow_plaintext` is True."""
    blob = Path(path).read_bytes()
    if is_encrypted(blob):
        return decrypt(blob, purpose, keyring)
    if not allow_plaintext:
        raise DecryptionError(f"{path} is not encrypted")
    return blob


# ------------------------------------------------------------------ npz helpers
def save_npz(path: str | Path, keyring: Keyring | None = None, **arrays) -> Path:
    """np.savez_compressed, encrypted (purpose model-factors)."""
    import numpy as np

    buf = io.BytesIO()
    np.savez_compressed(buf, **arrays)
    return write_encrypted(path, buf.getvalue(), PURPOSE_FACTORS, keyring)


def load_npz(path: str | Path, keyring: Keyring | None = None, allow_plaintext: bool = True):
    """np.load for encrypted (or, for models from before Phase 9, plain) factor files."""
    import numpy as np

    data = read_maybe_encrypted(path, PURPOSE_FACTORS, keyring, allow_plaintext)
    return np.load(io.BytesIO(data), allow_pickle=False)


# ------------------------------------------------------------------ stream format
class EncryptingWriter(io.RawIOBase):
    """File-like object: write() plaintext, encrypted records go to `dst`. close() seals."""

    def __init__(self, dst: BinaryIO, purpose: str, keyring: Keyring | None = None):
        ring = _ring(keyring)
        self._dst, self._aes = dst, AESGCM(ring.key(ring.current))
        self._header = STREAM_MAGIC + ring.current.encode() + os.urandom(7)
        self._aad = self._header + purpose.encode()
        self._buf, self._counter, self.bytes_in = bytearray(), 0, 0
        dst.write(self._header)

    def writable(self) -> bool:
        """Always True (file-like object)."""
        return True

    def write(self, data) -> int:
        """Buffer data and encrypt every full 1 MiB chunk as it fills."""
        self._buf += data
        self.bytes_in += len(data)
        while len(self._buf) > CHUNK:  # keep >=1 byte back: the last chunk is the final one
            self._record(bytes(self._buf[:CHUNK]), final=False)
            del self._buf[:CHUNK]
        return len(data)

    def _record(self, chunk: bytes, final: bool) -> None:
        flag = b"\x01" if final else b"\x00"
        nonce = self._header[-7:] + self._counter.to_bytes(4, "big") + flag
        ct = self._aes.encrypt(nonce, chunk, self._aad)
        self._dst.write(flag + len(ct).to_bytes(4, "big") + ct)
        self._counter += 1

    def close(self) -> None:
        """Encrypt the last chunk with the final flag, so truncation is detectable."""
        if not self.closed:
            self._record(bytes(self._buf), final=True)
            self._buf.clear()
        super().close()


class DecryptingReader(io.RawIOBase):
    """File-like object over an encrypted stream; raises DecryptionError on any tampering."""

    def __init__(self, src: BinaryIO, purpose: str, keyring: Keyring | None = None):
        head_len = len(STREAM_MAGIC) + KID_LEN + 7
        head = src.read(head_len)
        if head[: len(STREAM_MAGIC)] != STREAM_MAGIC or len(head) < head_len:
            raise DecryptionError("not an encrypted CineMatch stream")
        kid = head[len(STREAM_MAGIC): len(STREAM_MAGIC) + KID_LEN].decode("ascii", "replace")
        self._src, self._header = src, head
        self._aes = AESGCM(_ring(keyring).key(kid))
        self._aad = head + purpose.encode()
        self._buf, self._counter, self._done = b"", 0, False

    def readable(self) -> bool:
        """Always True (file-like object)."""
        return True

    def _next(self) -> None:
        meta = self._src.read(5)
        if len(meta) < 5:
            raise DecryptionError("stream is truncated (final chunk missing)")
        flag, size = meta[:1], int.from_bytes(meta[1:], "big")
        ct = self._src.read(size)
        if len(ct) != size or flag not in (b"\x00", b"\x01"):
            raise DecryptionError("stream is truncated or corrupt")
        nonce = self._header[-7:] + self._counter.to_bytes(4, "big") + flag
        try:
            self._buf += self._aes.decrypt(nonce, ct, self._aad)
        except InvalidTag:
            raise DecryptionError(
                "authentication failed: the stream was modified, reordered or "
                "encrypted for another purpose"
            ) from None
        self._counter += 1
        if flag == b"\x01":
            self._done = True
            if self._src.read(1):
                raise DecryptionError("unexpected data after the final chunk")

    def readinto(self, b) -> int:
        """Fill `b` with decrypted bytes, decrypting the next chunk when needed."""
        while not self._buf and not self._done:
            self._next()
        n = min(len(b), len(self._buf))
        b[:n] = self._buf[:n]
        self._buf = self._buf[n:]
        return n


def encrypt_file(src: str | Path, dst: str | Path, purpose: str,
                 keyring: Keyring | None = None) -> None:  # fmt: skip
    """Encrypt a file chunk by chunk into `dst` (stream format, any size)."""
    with open(src, "rb") as fin, open(dst, "wb") as fout:
        writer = EncryptingWriter(fout, purpose, keyring)
        while chunk := fin.read(CHUNK):
            writer.write(chunk)
        writer.close()


def decrypt_file(src: str | Path, dst: str | Path, purpose: str,
                 keyring: Keyring | None = None) -> None:  # fmt: skip
    """Decrypt a stream-format file into `dst`, verifying every chunk."""
    with open(src, "rb") as fin, open(dst, "wb") as fout:
        reader = DecryptingReader(fin, purpose, keyring)
        while chunk := reader.read(CHUNK):
            fout.write(chunk)
