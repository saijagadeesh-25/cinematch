"""Encrypted backups of CineMatch's state (Phase 9).

    python -m cinematch.security.backup create [--no-verify]  # new backup (+ verify)
    python -m cinematch.security.backup verify [NAME|latest]  # decrypt + read every file
    python -m cinematch.security.backup list
    python -m cinematch.security.backup prune                 # keep security.keep_backups newest
    python -m cinematch.security.backup restore [NAME|latest] [--target DIR]
    python -m cinematch.security.backup restore latest --in-place [--force]

What is backed up (params.yaml -> security.backup_sources): the MLflow store (runs, model
registry, model artifacts), the app database (profiles, ratings, PIN hashes),
monitoring_state, params.yaml and dvc.lock. Training data is not included - DVC already
versions it and `dvc pull` restores it - and neither is the Qdrant index, which the
search_index stage rebuilds. The keyring is never put in a backup.

Format: a gzip tar, streamed straight into the encrypted stream format of crypto.py
(AES-256-GCM, 1 MiB authenticated chunks) - no unencrypted copy ever touches the disk.
Live SQLite databases (MLflow, app) are copied with SQLite's online-backup API, so a
backup taken while the services run is still consistent. The archive ends with
MANIFEST.json (every file + size); `verify` checks the archive against it. A small
plaintext <name>.json next to each backup holds only metadata (date, size, file count).

Each successful backup pushes cinematch_backup_last_success_timestamp_seconds to the
Pushgateway; the BackupStale alert fires when no backup succeeded for 36 hours.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import socket
import sqlite3
import sys
import tarfile
import tempfile
import time
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

from cinematch.security.crypto import (
    CHUNK,
    PURPOSE_BACKUP,
    DecryptingReader,
    DecryptionError,
    EncryptingWriter,
    Keyring,
    KeyringError,
)
from cinematch.utils.config import PROJECT_ROOT, load_params, resolve_path
from cinematch.utils.logging_utils import get_logger

log = get_logger("cinematch.backup")

SUFFIX = ".tar.gz.cmenc"
MANIFEST = "MANIFEST.json"
SQLITE_HEADER = b"SQLite format 3\x00"
SQLITE_SIDECARS = ("-wal", "-shm", "-journal")
NEVER = {"secrets", "backups", ".git", ".dvc", "__pycache__"}  # never inside a backup
DEFAULTS = {
    "backup_dir": "backups",
    "backup_sources": ["mlflow_store", "data/app", "monitoring_state", "params.yaml",
                       "dvc.lock"],
    "keep_backups": 7,
}  # fmt: skip
LIVE_SERVICES = {"mlflow": 5000, "backend": 8000}  # write to the backed-up files


class BackupError(RuntimeError):
    """A backup could not be created, verified, found or restored."""
    pass


def settings(params: dict[str, Any]) -> dict[str, Any]:
    """The security: section of params.yaml with defaults (sources, backup folder, how many to
    keep).
    """
    return {**DEFAULTS, **(params.get("security") or {})}


# ------------------------------------------------------------------ helpers
def _is_sqlite(path: Path) -> bool:
    try:
        with open(path, "rb") as fh:
            return fh.read(16) == SQLITE_HEADER
    except OSError:
        return False


def _source_root(rel: str, root: Path) -> Path:
    p = Path(rel)
    if p.is_absolute() or ".." in p.parts or not p.parts:
        raise BackupError(f"backup source {rel!r} must be a path inside the project")
    if p.parts[0] in NEVER:
        raise BackupError(f"backup source {rel!r} may never be backed up")
    return root / p


def iter_files(sources: list[str], root: Path, skip: set[Path]) -> Iterator[tuple[Path, str]]:
    """(absolute path, archive name) of every regular file to back up, sorted."""
    for rel in sources:
        base = _source_root(rel, root)
        if base.is_file():
            yield base, rel
            continue
        if not base.is_dir():
            log.warning("backup source %s does not exist - skipped", rel)
            continue
        found = []
        for dirpath, dirnames, filenames in os.walk(base):
            dirnames[:] = sorted(d for d in dirnames if d not in NEVER)
            for name in filenames:
                p = Path(dirpath) / name
                if p.is_symlink() or not p.is_file() or p.resolve() in skip:
                    continue
                if name.endswith(SQLITE_SIDECARS) and _is_sqlite(
                        p.with_name(name.rsplit("-", 1)[0])):  # fmt: skip
                    continue  # part of a live database, copied via the backup API instead
                found.append(p)
        for p in sorted(found):
            yield p, p.relative_to(root).as_posix()


def _sqlite_copy(src: Path, dst: Path) -> None:
    """Consistent snapshot of a database that may be in use (SQLite online backup)."""
    with closing(sqlite3.connect(f"file:{src}?mode=ro", uri=True, timeout=30)) as s, \
            closing(sqlite3.connect(dst)) as d:  # fmt: skip
        s.backup(d)


def _backup_files(cfg: dict[str, Any], root: Path) -> list[Path]:
    folder = resolve_path(cfg["backup_dir"])
    return sorted(folder.glob(f"cinematch-*{SUFFIX}")) if folder.is_dir() else []


def find(cfg: dict[str, Any], name: str = "latest") -> Path:
    """Path of a backup by name, or the newest one for "latest"."""
    files = _backup_files(cfg, PROJECT_ROOT)
    if name == "latest":
        if not files:
            raise BackupError(f"no backups in {resolve_path(cfg['backup_dir'])}")
        return files[-1]
    p = Path(name)
    if p.exists():
        return p
    for f in files:
        if f.name in (name, name + SUFFIX):
            return f
    raise BackupError(f"backup {name!r} not found")


# ------------------------------------------------------------------ create
def create(params: dict[str, Any], verify_after: bool = True, root: Path | None = None,
           keyring: Keyring | None = None) -> dict[str, Any]:  # fmt: skip
    """Create an encrypted backup of the configured sources and (by default) verify it end to end.

    The tar stream is encrypted while it is written, so no plaintext copy touches the disk. SQLite
    databases are copied with SQLite's online-backup API first.
    """
    cfg = settings(params)
    root = root or PROJECT_ROOT
    ring = keyring or Keyring.load()
    folder = resolve_path(cfg["backup_dir"])
    folder.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out = folder / f"cinematch-{stamp}{SUFFIX}"
    if out.exists():
        raise BackupError(f"{out} already exists (two backups in the same second?)")
    partial = out.with_name(out.name + ".partial")
    skip = {p.resolve() for p in (ring.path, out, partial) if p}
    started = time.perf_counter()
    entries: list[dict[str, Any]] = []
    try:
        fd = os.open(partial, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)  # owner only
        with os.fdopen(fd, "wb") as raw, tempfile.TemporaryDirectory() as tmp:
            writer = EncryptingWriter(raw, PURPOSE_BACKUP, ring)
            with tarfile.open(fileobj=writer, mode="w|gz") as tar:
                for path, arcname in iter_files(cfg["backup_sources"], root, skip):
                    src = path
                    if _is_sqlite(path):
                        src = Path(tmp) / "db.sqlite"
                        src.unlink(missing_ok=True)
                        _sqlite_copy(path, src)
                    try:
                        info = tar.gettarinfo(str(src), arcname=arcname)
                        with open(src, "rb") as fh:
                            tar.addfile(info, fh)
                    except FileNotFoundError:
                        log.warning("%s disappeared during the backup - skipped", arcname)
                        continue
                    entries.append({"path": arcname, "size": info.size,
                                    "sqlite_snapshot": src != path})  # fmt: skip
                manifest = {"format": 1, "created_at": stamp, "key_id": ring.current,
                            "sources": cfg["backup_sources"], "files": entries}  # fmt: skip
                data = json.dumps(manifest, indent=1).encode()
                info = tarfile.TarInfo(MANIFEST)
                info.size, info.mtime = len(data), int(time.time())
                tar.addfile(info, _BytesReader(data))
            writer.close()
            raw.flush()
            os.fsync(raw.fileno())
        partial.replace(out)
    finally:
        partial.unlink(missing_ok=True)
    meta = {"name": out.name, "created_at": stamp, "files": len(entries),
            "plain_bytes": sum(e["size"] for e in entries), "bytes": out.stat().st_size,
            "key_id": ring.current, "seconds": round(time.perf_counter() - started, 1)}  # fmt: skip
    if verify_after:
        try:
            meta["verified"] = verify(params, str(out), keyring=ring)["ok"]
        except (BackupError, DecryptionError):
            out.unlink(missing_ok=True)  # never leave a backup behind that can't be restored
            raise
    out.with_suffix(".json").write_text(json.dumps(meta, indent=2))
    log.info("backup %s: %d files, %.1f MB -> %.1f MB encrypted in %.1fs", out.name,
             meta["files"], meta["plain_bytes"] / 1e6, meta["bytes"] / 1e6, meta["seconds"])
    return meta


class _BytesReader:
    def __init__(self, data: bytes):
        self._data, self._pos = data, 0

    def read(self, n: int = -1) -> bytes:
        """Read up to n bytes (all of the rest for n < 0)."""
        end = len(self._data) if n < 0 else self._pos + n
        chunk, self._pos = self._data[self._pos:end], min(end, len(self._data))
        return chunk


# ------------------------------------------------------------------ verify / restore
def _open_archive(path: Path, keyring: Keyring | None):
    fh = open(path, "rb")
    try:
        reader = DecryptingReader(fh, PURPOSE_BACKUP, keyring)
        return fh, reader, tarfile.open(fileobj=reader, mode="r|gz")
    except BaseException:
        fh.close()
        raise


def _drain(reader: DecryptingReader) -> None:
    """tar stops reading at its end marker; read the rest so the final chunk is
    authenticated too (detects a truncated or extended file)."""
    while reader.read(CHUNK):
        pass


def verify(params: dict[str, Any], name: str = "latest",
           keyring: Keyring | None = None) -> dict[str, Any]:  # fmt: skip
    """Decrypt the whole archive and check it against its manifest."""
    path = find(settings(params), name)
    seen: dict[str, int] = {}
    manifest = None
    fh, reader, tar = _open_archive(path, keyring)
    try:
        with fh, tar:
            for member in tar:
                f = tar.extractfile(member)
                data = f.read() if f else b""  # reading = authenticating every chunk
                if member.name == MANIFEST:
                    manifest = json.loads(data)
                else:
                    seen[member.name] = len(data)
            _drain(reader)
    except (tarfile.TarError, EOFError, OSError) as exc:
        raise BackupError(f"{path.name}: archive is corrupt: {exc}") from exc
    if manifest is None:
        raise BackupError(f"{path.name}: no manifest - incomplete backup")
    expected = {e["path"]: e["size"] for e in manifest["files"]}
    if seen != expected:
        diff = sorted(set(seen.items()) ^ set(expected.items()))[:5]
        raise BackupError(f"{path.name}: contents differ from the manifest: {diff}")
    return {"ok": True, "name": path.name, "files": len(seen), "key_id": manifest["key_id"],
            "created_at": manifest["created_at"]}  # fmt: skip


def _services_running() -> list[str]:
    running = []
    for name, port in LIVE_SERVICES.items():
        with socket.socket() as s:
            s.settimeout(0.5)
            if s.connect_ex(("127.0.0.1", port)) == 0:
                running.append(f"{name} (:{port})")
    return running


def restore(params: dict[str, Any], name: str = "latest", target: str | None = None,
            in_place: bool = False, force: bool = False, root: Path | None = None,
            keyring: Keyring | None = None) -> dict[str, Any]:  # fmt: skip
    """Restore into a new folder (default restore/<backup>), or replace the live state.

    In-place restores first extract everything to a staging folder; only when the whole
    archive decrypted and authenticated is anything live touched. The replaced state is
    kept as <path>.pre-restore-<time>, so a restore can be undone by hand."""
    cfg = settings(params)
    root = root or PROJECT_ROOT
    path = find(cfg, name)
    stem = path.name[: -len(SUFFIX)]
    if in_place:
        running = _services_running()
        if running and not force:
            raise BackupError("stop the services first (`make down`): still running: "
                              + ", ".join(running) + " - or pass --force")  # fmt: skip
        dest = root / f".restore-{stem}"
    else:
        dest = Path(target) if target else root / "restore" / stem
    if dest.exists() and any(dest.iterdir()):
        raise BackupError(f"{dest} is not empty")
    dest.mkdir(parents=True, exist_ok=True)
    files = 0
    try:
        fh, reader, tar = _open_archive(path, keyring)
        with fh, tar:
            for member in tar:
                tar.extract(member, dest, filter="data")  # no absolute paths, .., devices
                files += member.isfile()
            _drain(reader)
        if not (dest / MANIFEST).is_file():
            raise BackupError("archive has no manifest (incomplete backup)")
    except (BackupError, DecryptionError, tarfile.TarError, EOFError, OSError) as exc:
        shutil.rmtree(dest, ignore_errors=True)
        raise BackupError(f"restore of {path.name} failed, nothing changed: {exc}") from exc
    manifest = json.loads((dest / MANIFEST).read_text())
    (dest / MANIFEST).unlink()
    result = {"name": path.name, "files": files - 1, "target": str(dest), "in_place": in_place}
    if in_place:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        moved = []
        for rel in manifest["sources"]:
            staged = dest / rel
            if not staged.exists():
                continue
            live = _source_root(rel, root)
            if live.exists():
                old = live.with_name(f"{live.name}.pre-restore-{stamp}")
                live.rename(old)
                moved.append(str(old.relative_to(root)))
            live.parent.mkdir(parents=True, exist_ok=True)
            staged.rename(live)
        shutil.rmtree(dest, ignore_errors=True)
        result.update(target=str(root), previous_state_kept_as=moved)
    log.info("restored %s (%d files) into %s", path.name, result["files"], result["target"])
    return result


# ------------------------------------------------------------------ list / prune / metrics
def list_backups(params: dict[str, Any]) -> list[dict[str, Any]]:
    """All backups with their manifest details, oldest first."""
    out = []
    for f in _backup_files(settings(params), PROJECT_ROOT):
        meta_file = f.with_suffix(".json")
        meta = json.loads(meta_file.read_text()) if meta_file.exists() else {}
        out.append({"name": f.name, "bytes": f.stat().st_size, "files": meta.get("files"),
                    "key_id": meta.get("key_id"), "verified": meta.get("verified")})  # fmt: skip
    return out


def prune(params: dict[str, Any]) -> dict[str, Any]:
    """Delete the oldest backups so that only the newest `keep_backups` remain."""
    cfg = settings(params)
    keep = max(1, int(cfg["keep_backups"]))
    files = _backup_files(cfg, PROJECT_ROOT)
    removed = []
    for f in files[:-keep]:
        f.unlink()
        f.with_suffix(".json").unlink(missing_ok=True)
        removed.append(f.name)
    return {"kept": len(files) - len(removed), "removed": removed}


def push_metrics(meta: dict[str, Any], gateway: str) -> bool:
    """Push the last backup's time and size to the Pushgateway (for the BackupStale alert)."""
    from prometheus_client import CollectorRegistry, Gauge, push_to_gateway

    reg = CollectorRegistry()
    Gauge("cinematch_backup_last_success_timestamp_seconds",
          "Unix time of the last verified backup", registry=reg).set(time.time())  # fmt: skip
    Gauge("cinematch_backup_last_size_bytes", "Encrypted size of the last backup",
          registry=reg).set(meta["bytes"])  # fmt: skip
    Gauge("cinematch_backup_last_files", "Files in the last backup",
          registry=reg).set(meta["files"])  # fmt: skip
    try:
        push_to_gateway(gateway, job="cinematch_backup", registry=reg, timeout=5)
        return True
    except OSError as exc:
        log.warning("could not push backup metrics to %s: %s", gateway, exc)
        return False


def main(argv: list[str] | None = None) -> int:
    """CLI: create, verify, list, prune or restore; returns the exit code."""
    parser = argparse.ArgumentParser(description="Encrypted CineMatch backups")
    parser.add_argument("command", choices=["create", "verify", "list", "prune", "restore"])
    parser.add_argument("name", nargs="?", default="latest", help="backup name or 'latest'")
    parser.add_argument("--params", default="params.yaml")
    parser.add_argument("--no-verify", action="store_true", help="create: skip verification")
    parser.add_argument("--no-push", action="store_true", help="create: no Pushgateway metric")
    parser.add_argument("--target", help="restore: folder to restore into")
    parser.add_argument("--in-place", action="store_true", help="restore: replace live state")
    parser.add_argument("--force", action="store_true", help="restore: even if services run")
    args = parser.parse_args(argv)
    os.umask(0o077)  # backups and restored files: owner only
    params = load_params(args.params)
    try:
        if args.command == "create":
            out = create(params, verify_after=not args.no_verify)
            if not args.no_push and out.get("verified", True):
                out["pushed"] = push_metrics(out, params["monitoring"]["pushgateway_url"])
        elif args.command == "verify":
            out = verify(params, args.name)
        elif args.command == "list":
            out = {"backups": list_backups(params)}
        elif args.command == "prune":
            out = prune(params)
        else:
            out = restore(params, args.name, args.target, args.in_place, args.force)
    except (BackupError, KeyringError, DecryptionError) as exc:
        log.error(str(exc))
        print(json.dumps({"ok": False, "error": str(exc)}))
        return 1
    print(json.dumps(out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
