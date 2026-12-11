from __future__ import annotations

import base64
import hashlib
import hmac
import secrets
import time
from typing import Iterable

from cryptography.fernet import Fernet


def _get_fernet(master_key: str) -> Fernet:
    digest = hashlib.sha256(master_key.encode("utf-8")).digest()
    return Fernet(base64.urlsafe_b64encode(digest))


def encrypt_secret(plaintext: str, master_key: str) -> str:
    return _get_fernet(master_key).encrypt(plaintext.encode("utf-8")).decode("utf-8")


def decrypt_secret(ciphertext: str, master_key: str) -> str:
    return _get_fernet(master_key).decrypt(ciphertext.encode("utf-8")).decode("utf-8")


def generate_webhook_secret() -> str:
    return f"whsec_{secrets.token_urlsafe(32)}"


def compute_signature(secret: str, timestamp: int | str, raw_body: bytes | str) -> str:
    body_bytes = raw_body.encode("utf-8") if isinstance(raw_body, str) else raw_body
    message = f"{timestamp}.".encode("utf-8") + body_bytes
    mac = hmac.new(secret.encode("utf-8"), message, hashlib.sha256).hexdigest()
    return f"v1={mac}"


def build_webhook_headers(
    event_id: str,
    delivery_id: str,
    secret: str,
    raw_body: bytes | str,
    timestamp: int | None = None,
) -> dict[str, str]:
    ts = int(timestamp if timestamp is not None else time.time())
    sig = compute_signature(secret, ts, raw_body)
    return {
        "Content-Type": "application/json",
        "X-Asama-Event-Id": event_id,
        "X-Asama-Timestamp": str(ts),
        "X-Asama-Signature": sig,
        "X-Asama-Delivery": delivery_id,
    }


def verify_webhook_signature(
    secrets_to_check: Iterable[str],
    timestamp_header: str,
    signature_header: str,
    raw_body: bytes | str,
    tolerance_seconds: int = 300,
    now: int | None = None,
) -> tuple[bool, str | None]:
    try:
        ts = int(timestamp_header)
    except (TypeError, ValueError):
        return False, "INVALID_TIMESTAMP"

    current_ts = int(now if now is not None else time.time())
    if abs(current_ts - ts) > tolerance_seconds:
        return False, "TIMESTAMP_OUT_OF_TOLERANCE"

    if not signature_header or not signature_header.startswith("v1="):
        return False, "INVALID_SIGNATURE_FORMAT"

    for secret in secrets_to_check:
        if not secret:
            continue
        expected = compute_signature(secret, ts, raw_body)
        if hmac.compare_digest(expected, signature_header):
            return True, None

    return False, "SIGNATURE_MISMATCH"
