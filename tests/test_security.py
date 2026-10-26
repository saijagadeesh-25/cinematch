"""Phase 9: encryption of model artifacts, the keyring, and encrypted backups."""

from __future__ import annotations

import base64
import io
import json
import os
import sqlite3
import stat
import subprocess
import sys

import numpy as np
import pytest

from cinematch.security import backup, keys
from cinematch.security.crypto import (
    CHUNK,
    PURPOSE_BACKUP,
    PURPOSE_FACTORS,
    DecryptingReader,
    DecryptionError,
    EncryptingWriter,
    Keyring,
    KeyringError,
    decrypt,
    encrypt,
    is_encrypted,
    load_npz,
    read_maybe_encrypted,
    save_npz,
)
from cinematch.serve.recommender import ModelArtifactError, Recommender, RecommenderConfig


@pytest.fixture()
def ring(tmp_path):
    return Keyring.create(tmp_path / "secrets" / "keyring.json")


# ------------------------------------------------------------------ keyring
def test_keyring_file_is_private_and_reloads(ring):
    mode = stat.S_IMODE(ring.path.stat().st_mode)
    assert mode == 0o600 and not ring.loose_permissions()
    assert stat.S_IMODE(ring.path.parent.stat().st_mode) == 0o700
    again = Keyring.load(ring.path)
    assert again.current == ring.current and again.keys == ring.keys


def test_keyring_errors(tmp_path, ring):
    with pytest.raises(KeyringError, match="make keys"):
        Keyring.load(tmp_path / "missing.json")
    with pytest.raises(KeyringError, match="already exists"):
        Keyring.create(ring.path)
    bad = tmp_path / "bad.json"
    bad.write_text("{not json")
    with pytest.raises(KeyringError, match="malformed"):
        Keyring.load(bad)
    raw = json.loads(ring.path.read_text())
    raw["keys"][ring.current]["key"] = base64.b64encode(os.urandom(32)).decode()  # kid mismatch
    bad.write_text(json.dumps(raw))
    with pytest.raises(KeyringError, match="corrupt"):
        Keyring.load(bad)
    raw = json.loads(ring.path.read_text())
    raw["current"] = "0" * 12
    bad.write_text(json.dumps(raw))
    with pytest.raises(KeyringError, match="current key"):
        Keyring.load(bad)


def test_rotation_keeps_old_files_readable(ring):
    old_blob = encrypt(b"v1 model", PURPOSE_FACTORS, ring)
    old_kid = ring.current
    new_kid = ring.rotate()
    reloaded = Keyring.load(ring.path)
    assert new_kid != old_kid and reloaded.current == new_kid and len(reloaded.keys) == 2
    new_blob = encrypt(b"v2 model", PURPOSE_FACTORS, reloaded)
    assert new_kid.encode() in new_blob[:20] and old_kid.encode() in old_blob[:20]
    assert decrypt(old_blob, PURPOSE_FACTORS, reloaded) == b"v1 model"
    assert decrypt(new_blob, PURPOSE_FACTORS, reloaded) == b"v2 model"


def test_unknown_key_is_reported(ring, tmp_path):
    blob = encrypt(b"x", PURPOSE_FACTORS, ring)
    other = Keyring.create(tmp_path / "other.json")
    with pytest.raises(DecryptionError, match="not in the keyring"):
        decrypt(blob, PURPOSE_FACTORS, other)


# ------------------------------------------------------------------ blob format
def test_blob_roundtrip_and_every_tamper_is_detected(ring):
    data = os.urandom(300)
    blob = encrypt(data, PURPOSE_FACTORS, ring)
    assert is_encrypted(blob) and data not in blob
    assert decrypt(blob, PURPOSE_FACTORS, ring) == data
    assert encrypt(data, PURPOSE_FACTORS, ring) != blob  # fresh nonce every time
    for pos in (8, 20, 40, len(blob) // 2, len(blob) - 1):  # nonce, body, tag
        bad = bytearray(blob)
        bad[pos] ^= 0x01
        with pytest.raises(DecryptionError):
            decrypt(bytes(bad), PURPOSE_FACTORS, ring)
    with pytest.raises(DecryptionError, match="truncated"):
        decrypt(blob[:35], PURPOSE_FACTORS, ring)
    with pytest.raises(DecryptionError):
        decrypt(blob[:-1], PURPOSE_FACTORS, ring)
    with pytest.raises(DecryptionError, match="not an encrypted"):
        decrypt(b"PK\x03\x04 plain zip", PURPOSE_FACTORS, ring)


def test_purpose_is_authenticated(ring):
    blob = encrypt(b"backup bytes", PURPOSE_BACKUP, ring)
    with pytest.raises(DecryptionError, match="model-factors"):
        decrypt(blob, PURPOSE_FACTORS, ring)


def test_npz_helpers_and_plaintext_policy(ring, tmp_path):
    path = save_npz(tmp_path / "f.npz.enc", ring, a=np.arange(5), b=np.eye(2))
    assert is_encrypted(path.read_bytes())
    assert not list(tmp_path.glob("*.tmp"))  # atomic write leaves nothing behind
    data = load_npz(path, ring, allow_plaintext=False)
    assert data["a"].tolist() == [0, 1, 2, 3, 4] and data["b"].shape == (2, 2)
    plain = tmp_path / "old.npz"
    np.savez(plain, a=np.arange(3))
    assert load_npz(plain, ring)["a"].tolist() == [0, 1, 2]  # pre-Phase-9 models
    with pytest.raises(DecryptionError, match="not encrypted"):
        read_maybe_encrypted(plain, PURPOSE_FACTORS, ring, allow_plaintext=False)


# ------------------------------------------------------------------ stream format
def _stream(data: bytes, ring, purpose=PURPOSE_BACKUP, pieces=7777) -> bytes:
    out = io.BytesIO()
    writer = EncryptingWriter(out, purpose, ring)
    for i in range(0, len(data), pieces):
        writer.write(data[i:i + pieces])
    writer.close()
    return out.getvalue()


def _read(blob: bytes, ring, purpose=PURPOSE_BACKUP) -> bytes:
    return DecryptingReader(io.BytesIO(blob), purpose, ring).read()


@pytest.mark.parametrize("size", [0, 1, CHUNK, CHUNK + 1, 2 * CHUNK + 5])
def test_stream_roundtrip(ring, size):
    data = os.urandom(size)
    assert _read(_stream(data, ring), ring) == data


def _records(blob: bytes) -> tuple[bytes, list[bytes]]:
    head, rest, recs = blob[:25], blob[25:], []
    while rest:
        n = 5 + int.from_bytes(rest[1:5], "big")
        recs.append(rest[:n])
        rest = rest[n:]
    return head, recs


def test_stream_detects_truncation_reordering_and_extension(ring):
    blob = _stream(os.urandom(3 * CHUNK + 10), ring)
    head, recs = _records(blob)
    assert len(recs) == 4
    attacks = {
        "drop final chunk": head + b"".join(recs[:-1]),
        "drop middle chunk": head + recs[0] + b"".join(recs[2:]),
        "swap chunks": head + recs[1] + recs[0] + b"".join(recs[2:]),
        "appended data": blob + b"x",
        "cut mid-record": blob[:-100],
    }
    for name, bad in attacks.items():
        with pytest.raises(DecryptionError):
            _read(bad, ring)
            pytest.fail(name)
    with pytest.raises(DecryptionError):
        _read(blob, ring, purpose=PURPOSE_FACTORS)
    with pytest.raises(DecryptionError, match="not an encrypted"):
        _read(b"plain tar data......................", ring)


# ------------------------------------------------------------------ recommender
def _factors(**extra):
    rng = np.random.default_rng(0)
    return {"user_ids": np.arange(1, 4), "user_factors": rng.normal(size=(3, 4)),
            "item_ids": np.arange(10, 16), "item_factors": rng.normal(size=(6, 4)),
            "pop_item_ids": np.arange(10, 16), "pop_scores": np.linspace(5, 3, 6),
            "pop_counts": np.full(6, 50), **extra}  # fmt: skip


def test_recommender_reads_encrypted_factors_and_refuses_downgrade(tmp_path, test_keyring):
    enc = save_npz(tmp_path / "f.npz.enc", None, **_factors())
    strict = RecommenderConfig(require_encrypted=True)
    assert Recommender(enc, strict).recommend(user_id=1, k=3).strategy == "als"

    plain = tmp_path / "swapped.npz"
    np.savez(plain, **_factors())
    with pytest.raises(ModelArtifactError, match="not encrypted"):
        Recommender(plain, strict)  # someone replaced the file with a plaintext one
    assert Recommender(plain, RecommenderConfig()).recommend(k=2).strategy == "popularity"

    bad = bytearray(enc.read_bytes())
    bad[-5] ^= 1
    (tmp_path / "bad.enc").write_bytes(bytes(bad))
    with pytest.raises(ModelArtifactError, match="authentication failed"):
        Recommender(tmp_path / "bad.enc", strict)


def test_recommender_without_keyring_explains(tmp_path, monkeypatch):
    enc = save_npz(tmp_path / "f.npz.enc", None, **_factors())
    monkeypatch.setenv("CINEMATCH_KEYRING", str(tmp_path / "nowhere.json"))
    with pytest.raises(ModelArtifactError, match="make keys"):
        Recommender(enc, RecommenderConfig(require_encrypted=True))


# ------------------------------------------------------------------ keys CLI
def _cli(module, *args, env_ring=None):
    env = {**os.environ}
    if env_ring:
        env["CINEMATCH_KEYRING"] = str(env_ring)
    proc = subprocess.run([sys.executable, "-m", module, *args], capture_output=True,
                          text=True, env=env, timeout=120)  # fmt: skip
    return proc.returncode, json.loads(proc.stdout.strip().splitlines()[-1]), proc


def test_keys_cli(tmp_path):
    path = tmp_path / "s" / "keyring.json"
    code, out, proc = _cli("cinematch.security.keys", "init", env_ring=path)
    assert code == 0 and out["created"] and "safe" in proc.stderr
    code, again, _ = _cli("cinematch.security.keys", "init", env_ring=path)
    assert code == 0 and not again["created"] and again["current"] == out["current"]
    code, rot, _ = _cli("cinematch.security.keys", "rotate", env_ring=path)
    assert code == 0 and rot["previous"] == out["current"] and rot["keys"] == 2
    code, listed, proc = _cli("cinematch.security.keys", "list", env_ring=path)
    secret = json.loads(path.read_text())["keys"][rot["current"]]["key"]
    assert code == 0 and len(listed["keys"]) == 2 and secret not in proc.stdout + proc.stderr
    code, chk, _ = _cli("cinematch.security.keys", "check", env_ring=path)
    assert code == 0 and chk["ok"]
    path.chmod(0o644)
    code, chk, _ = _cli("cinematch.security.keys", "check", env_ring=path)
    assert code == 1 and "chmod 600" in chk["problems"][0]
    code, err, _ = _cli("cinematch.security.keys", "list", env_ring=tmp_path / "none.json")
    assert code == 1 and "make keys" in err["error"]


def test_keys_functions_in_process(tmp_path, monkeypatch):
    monkeypatch.setenv("CINEMATCH_KEYRING", str(tmp_path / "k.json"))
    assert keys.main(["init"]) == 0 and keys.main(["check"]) == 0
    assert keys.main(["rotate"]) == 0 and keys.main(["list"]) == 0


# ------------------------------------------------------------------ backups
@pytest.fixture()
def project(tmp_path, ring):
    """A small fake project: live SQLite DB (WAL mode, open connection), artifacts,
    state, and a secrets/ folder that must never end up in a backup."""
    root = tmp_path / "proj"
    (root / "mlflow_store" / "mlartifacts" / "1").mkdir(parents=True)
    (root / "mlflow_store" / "mlartifacts" / "1" / "model.bin").write_bytes(os.urandom(3 * CHUNK))
    db = sqlite3.connect(root / "mlflow_store" / "mlflow.db")
    db.execute("PRAGMA journal_mode=WAL")
    db.execute("CREATE TABLE runs (id INTEGER, name TEXT)")
    db.executemany("INSERT INTO runs VALUES (?, ?)", [(i, f"run{i}") for i in range(500)])
    db.commit()  # rows live in the -wal file until a checkpoint: only the backup API sees them
    (root / "monitoring_state").mkdir()
    (root / "monitoring_state" / "state.json").write_text('{"week": 3}')
    (root / "params.yaml").write_text("x: 1\n")
    (root / "secrets").mkdir()
    (root / "secrets" / "keyring.json").write_text("SECRET")
    (root / "mlflow_store" / "secrets").mkdir()
    (root / "mlflow_store" / "secrets" / "x").write_text("SECRET")
    params = {"security": {"backup_dir": str(tmp_path / "backups"), "keep_backups": 2,
                           "backup_sources": ["mlflow_store", "data/app", "monitoring_state",
                                              "params.yaml"]},
              "monitoring": {"pushgateway_url": "127.0.0.1:1"}}  # fmt: skip
    yield root, params, ring
    db.close()


def test_backup_create_verify_restore(project, tmp_path):
    root, params, ring = project
    meta = backup.create(params, root=root, keyring=ring)
    assert meta["verified"] and meta["files"] == 4  # model.bin, mlflow.db, state, params
    enc = backup.find(backup.settings(params))
    assert b"run499" not in enc.read_bytes() and b"week" not in enc.read_bytes()
    assert stat.S_IMODE(enc.stat().st_mode) == 0o600
    assert backup.verify(params, keyring=ring)["files"] == 4
    assert backup.list_backups(params)[0]["verified"] is True

    out = backup.restore(params, target=str(tmp_path / "r"), keyring=ring)
    r = tmp_path / "r"
    assert out["files"] == 4 and not (r / "secrets").exists()
    assert not (r / "mlflow_store" / "secrets").exists()
    assert (r / "mlflow_store/mlartifacts/1/model.bin").read_bytes() == \
        (root / "mlflow_store/mlartifacts/1/model.bin").read_bytes()  # fmt: skip
    assert not list(r.rglob("*-wal")) and not (r / backup.MANIFEST).exists()
    with sqlite3.connect(r / "mlflow_store" / "mlflow.db") as c:  # rows from the -wal file
        assert c.execute("SELECT count(*) FROM runs").fetchone()[0] == 500
    with pytest.raises(backup.BackupError, match="not empty"):
        backup.restore(params, target=str(r), keyring=ring)


def test_tampered_or_truncated_backup_is_refused(project, tmp_path):
    root, params, ring = project
    backup.create(params, root=root, keyring=ring)
    enc = backup.find(backup.settings(params))
    good = enc.read_bytes()
    for bad in (good[:-1], good[: len(good) // 2], good[:2000] + bytes([good[2000] ^ 1]) +
                good[2001:], good + b"extra"):  # fmt: skip
        enc.write_bytes(bad)
        with pytest.raises((backup.BackupError, DecryptionError)):
            backup.verify(params, keyring=ring)
        with pytest.raises(backup.BackupError, match="nothing changed"):
            backup.restore(params, target=str(tmp_path / "r"), keyring=ring)
        assert not (tmp_path / "r").exists()  # half-restored data is removed
    enc.write_bytes(good)
    other = Keyring.create(tmp_path / "other.json")
    with pytest.raises(DecryptionError, match="not in the keyring"):
        backup.verify(params, keyring=other)


def test_in_place_restore_keeps_previous_state(project, monkeypatch):
    root, params, ring = project
    backup.create(params, root=root, keyring=ring)
    (root / "monitoring_state" / "state.json").write_text('{"week": 99}')
    monkeypatch.setattr(backup, "_services_running", lambda: ["mlflow (:5000)"])
    with pytest.raises(backup.BackupError, match="stop the services"):
        backup.restore(params, in_place=True, root=root, keyring=ring)
    monkeypatch.setattr(backup, "_services_running", lambda: [])
    out = backup.restore(params, in_place=True, root=root, keyring=ring)
    assert json.loads((root / "monitoring_state" / "state.json").read_text()) == {"week": 3}
    kept = [p for p in out["previous_state_kept_as"] if p.startswith("monitoring_state")]
    assert json.loads((root / kept[0] / "state.json").read_text()) == {"week": 99}
    assert (root / "secrets" / "keyring.json").read_text() == "SECRET"  # untouched
    assert not list(root.glob(".restore-*"))


def test_prune_and_bad_sources(project, monkeypatch):
    root, params, ring = project
    names = []
    for i in range(4):
        monkeypatch.setattr(backup, "datetime", _FixedClock(i))
        names.append(backup.create(params, root=root, keyring=ring, verify_after=False)["name"])
    out = backup.prune(params)
    assert out["removed"] == names[:2] and out["kept"] == 2
    assert [b["name"] for b in backup.list_backups(params)] == names[2:]
    assert backup.find(backup.settings(params)).name == names[-1]
    for src in ("../etc", "/etc", "secrets", "backups/x"):
        with pytest.raises(backup.BackupError):
            list(backup.iter_files([src], root, set()))
    with pytest.raises(backup.BackupError, match="not found"):
        backup.find(backup.settings(params), "nope")


class _FixedClock:
    def __init__(self, i):
        self.i = i

    def now(self, tz=None):
        from datetime import datetime, timezone

        return datetime(2026, 1, 1, 0, 0, self.i, tzinfo=timezone.utc)


def test_push_metrics_failure_is_not_fatal():
    assert backup.push_metrics({"bytes": 1, "files": 1}, "127.0.0.1:1") is False


def test_backup_cli(project, monkeypatch, tmp_path):
    root, params, ring = project
    import yaml

    params_file = tmp_path / "params.yaml"
    params_file.write_text(yaml.safe_dump(params))
    monkeypatch.setattr(backup, "PROJECT_ROOT", root)
    monkeypatch.setenv("CINEMATCH_KEYRING", str(ring.path))
    assert backup.main(["create", "--params", str(params_file)]) == 0
    assert backup.main(["verify", "latest", "--params", str(params_file)]) == 0
    assert backup.main(["list", "--params", str(params_file)]) == 0
    assert backup.main(["prune", "--params", str(params_file)]) == 0
    assert backup.main(["restore", "--target", str(tmp_path / "rr"),
                        "--params", str(params_file)]) == 0  # fmt: skip
    assert backup.main(["verify", "nope", "--params", str(params_file)]) == 1
