"""Optional encryption at rest, for the journal and exported archives.

AES-256-GCM from the ``cryptography`` package (``pip install
"ai-houkai[crypto]"``). The key is a secret the user keeps: 64 hex characters
used as they are, or any other text taken as a passphrase and stretched with
scrypt. Nothing here encrypts the vector store itself; that is a job for the
disk.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import os
import re
import secrets
from pathlib import Path
from typing import Any, BinaryIO

from ai_houkai.sidecar import read_json, write_json

try:
    from cryptography.exceptions import InvalidTag
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM
except ImportError:  # pragma: no cover — the optional "crypto" extra
    AESGCM = None  # type: ignore[assignment,misc]

    class InvalidTag(Exception):  # type: ignore[no-redef]
        pass

KEY_ENV = "AI_HOUKAI_KEY"
KEY_FILE_ENV = "AI_HOUKAI_KEY_FILE"
KEYCHECK = "keycheck.json"
ARCHIVE_MAGIC = b"AHKAIENC1\n"
_RAW_KEY = re.compile(r"[0-9a-fA-F]{64}")
_SCRYPT = {"n": 1 << 14, "r": 8, "p": 1}
_CHUNK = 1 << 20
_NONCE = 12
_TAG = 16
_KNOWN = b"ai-houkai key check"


class EncryptionError(RuntimeError):
    """Encryption was asked for and cannot be done, or what is on disk is
    encrypted and cannot be read."""


class EncryptionKeyError(EncryptionError):
    """No key was given for something encrypted, or the key is not the one it
    was encrypted with."""


def _aesgcm(key: bytes) -> Any:
    if AESGCM is None:
        raise EncryptionError(
            'encryption needs the cryptography package: pip install "ai-houkai[crypto]"')
    return AESGCM(key)


def generate_key() -> str:
    """A new random key, as the 64 hex characters to keep."""
    return secrets.token_hex(32)


def read_key(value: str | None = None, key_file: str | None = None) -> str | None:
    """The key a process was given: *value*, else ``AI_HOUKAI_KEY``, else the
    first line of *key_file* or of ``AI_HOUKAI_KEY_FILE``. ``None`` for none."""
    key = (value or os.environ.get(KEY_ENV) or "").strip()
    if not key:
        path = key_file or os.environ.get(KEY_FILE_ENV) or ""
        if path:
            return read_key_file(path)
    return key or None


def read_key_file(path: str) -> str:
    """The key on the first line of *path*."""
    try:
        key = Path(os.path.expanduser(path)).read_text("utf-8").split("\n", 1)[0].strip()
    except (OSError, UnicodeDecodeError) as exc:
        raise EncryptionKeyError(f"the key file cannot be read: {exc}") from exc
    if not key:
        raise EncryptionKeyError(f"the key file {path} is empty")
    return key


class Cipher:
    """One secret, and the keys made from it."""

    def __init__(self, secret: str) -> None:
        if not isinstance(secret, str) or not secret.strip():
            raise EncryptionKeyError("the encryption key must be a non-empty string")
        self._secret = secret.strip()
        self._raw = bytes.fromhex(self._secret) if _RAW_KEY.fullmatch(self._secret) else None
        self._keys: dict[bytes, bytes] = {}
        _aesgcm(b"\0" * 32)   # fail now, not on the first write

    def _key(self, salt: bytes) -> bytes:
        """The 32-byte key for *salt*. A passphrase is stretched once per salt."""
        if salt not in self._keys:
            if self._raw is not None:
                self._keys[salt] = hmac.new(self._raw, salt, hashlib.sha256).digest()
            else:
                self._keys[salt] = hashlib.scrypt(
                    self._secret.encode("utf-8"), salt=salt, dklen=32, **_SCRYPT)
        return self._keys[salt]

    def bind(self, salt: bytes) -> "BoundCipher":
        return BoundCipher(_aesgcm(self._key(salt)))

    def encrypt_file(self, source: BinaryIO, target: BinaryIO) -> None:
        """*source* to *target*, in pieces each sealed with its place in the
        file, so one cannot be dropped, repeated or moved unnoticed."""
        salt = os.urandom(16)
        aead = _aesgcm(self._key(salt))
        prefix = os.urandom(_NONCE - 5)
        target.write(ARCHIVE_MAGIC + salt + prefix)
        index, piece = 0, source.read(_CHUNK)
        while True:
            following = source.read(_CHUNK)
            last = not following
            nonce = prefix + index.to_bytes(4, "big") + (b"\1" if last else b"\0")
            sealed = aead.encrypt(nonce, piece, ARCHIVE_MAGIC)
            target.write(len(sealed).to_bytes(4, "big") + sealed)
            if last:
                return
            index, piece = index + 1, following

    def decrypt_file(self, source: BinaryIO, target: BinaryIO, *, name: str = "archive") -> None:
        """The reverse. *target* gets nothing a wrong key or a damaged file
        produced: each piece is checked before it is written, and a file cut
        short raises."""
        head = source.read(len(ARCHIVE_MAGIC) + 16 + _NONCE - 5)
        if not head.startswith(ARCHIVE_MAGIC) or len(head) != len(ARCHIVE_MAGIC) + 16 + _NONCE - 5:
            raise EncryptionError(f"{name}: not an encrypted ai-houkai archive")
        salt, prefix = head[len(ARCHIVE_MAGIC):][:16], head[len(ARCHIVE_MAGIC) + 16:]
        aead = _aesgcm(self._key(salt))
        index = 0
        while True:
            size = source.read(4)
            if len(size) != 4:
                raise EncryptionError(f"{name}: the encrypted archive is cut short")
            length = int.from_bytes(size, "big")
            sealed = source.read(length) if _TAG <= length <= _CHUNK + _TAG else b""
            if len(sealed) != length or not sealed:
                raise EncryptionError(f"{name}: the encrypted archive is cut short or damaged")
            for last in (b"\0", b"\1"):
                try:
                    piece = aead.decrypt(prefix + index.to_bytes(4, "big") + last,
                                         sealed, ARCHIVE_MAGIC)
                except InvalidTag:
                    continue
                target.write(piece)
                if last == b"\1":
                    if source.read(1):
                        raise EncryptionError(f"{name}: data after the end of the archive")
                    return
                break
            else:
                if index == 0:
                    raise EncryptionKeyError(
                        f"{name}: the encryption key does not open this archive")
                raise EncryptionError(f"{name}: the encrypted archive is damaged")
            index += 1


class BoundCipher:
    """A key ready for use on many small values."""

    def __init__(self, aead: Any) -> None:
        self._aead = aead

    def seal(self, data: bytes, aad: bytes = b"") -> str:
        nonce = os.urandom(_NONCE)
        return base64.b64encode(nonce + self._aead.encrypt(nonce, data, aad)).decode("ascii")

    def open(self, token: str, aad: bytes = b"") -> bytes | None:
        """The value sealed in *token*; ``None`` if it was not sealed with this
        key and *aad*, or was altered since."""
        try:
            raw = base64.b64decode(token, validate=True)
            return self._aead.decrypt(raw[:_NONCE], raw[_NONCE:], aad)
        except (InvalidTag, ValueError):
            return None


def is_encrypted_archive(path: str | Path) -> bool:
    try:
        with open(path, "rb") as f:
            return f.read(len(ARCHIVE_MAGIC)) == ARCHIVE_MAGIC
    except OSError:
        return False


def keycheck_path(directory: str | Path) -> Path:
    return Path(directory) / KEYCHECK


def open_store_cipher(directory: str | Path, secret: str | None, *,
                      create: bool = True) -> tuple[Cipher, BoundCipher] | None:
    """The cipher for the journal kept in *directory*, checked against the
    record left there when encryption was first switched on.

    Raises :class:`EncryptionKeyError` when the directory was encrypted and no
    key, or another key, is given. Nothing is written in either case. The first
    use with a key writes the record, unless *create* is false.
    """
    path = keycheck_path(directory)
    record = read_json(path) if path.exists() else None
    if secret is None:
        if record is not None:
            raise EncryptionKeyError(
                f"the journal in {Path(directory)} is encrypted and no key was given: "
                f"set {KEY_ENV} or {KEY_FILE_ENV}")
        return None
    cipher = Cipher(secret)
    if record is None:
        salt = os.urandom(16)
        bound = cipher.bind(salt)
        if create:
            Path(directory).mkdir(parents=True, exist_ok=True)
            write_json(path, {"v": 1, "cipher": "AES-256-GCM",
                              "salt": base64.b64encode(salt).decode("ascii"),
                              "check": bound.seal(_KNOWN, b"keycheck")})
        return cipher, bound
    try:
        salt = base64.b64decode(str(record["salt"]), validate=True)
        check = str(record["check"])
    except (KeyError, ValueError) as exc:
        raise EncryptionError(f"{path}: not a usable key record") from exc
    bound = cipher.bind(salt)
    if bound.open(check, b"keycheck") != _KNOWN:
        raise EncryptionKeyError(
            f"the encryption key does not match the one {Path(directory)} was encrypted with")
    return cipher, bound
