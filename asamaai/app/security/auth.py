from __future__ import annotations

import hashlib
import secrets
from dataclasses import dataclass
from typing import Callable

from fastapi import Depends, Header, HTTPException, Request

from app.db.sqlite_store import SQLiteStore


ROLE_HIERARCHY = {
    "VIEWER": 1,
    "OPERATOR": 2,
    "ADMIN": 3,
    "OWNER": 4,
    "PLATFORM_ADMIN": 5,
}


@dataclass
class AuthContext:
    actor_type: str  # USER | AGENT | SYSTEM
    actor_id: str
    organisation_id: str
    role: str = "VIEWER"
    agent_id: str | None = None
    scopes: list[str] | None = None
    credential_id: str | None = None

    @property
    def is_platform_admin(self) -> bool:
        return self.role == "PLATFORM_ADMIN"

    def has_scope(self, scope: str) -> bool:
        if self.actor_type == "USER":
            return True
        return bool(self.scopes and scope in self.scopes)


def generate_api_key() -> tuple[str, str, str]:
    """Returns (plaintext_key, key_prefix, sha256_hash)."""
    raw = f"asama_live_{secrets.token_urlsafe(32)}"
    prefix = raw[:16]
    key_hash = hashlib.sha256(raw.encode("utf-8")).hexdigest()
    return raw, prefix, key_hash


def hash_api_key(plaintext_key: str) -> str:
    return hashlib.sha256(plaintext_key.encode("utf-8")).hexdigest()


def get_store(request: Request) -> SQLiteStore:
    return request.app.state.store


def get_auth_context(
    request: Request,
    authorization: str | None = Header(default=None),
    x_asama_org_id: str | None = Header(default=None),
    x_asama_role: str | None = Header(default=None),
    x_asama_user_id: str | None = Header(default=None),
) -> AuthContext:
    store: SQLiteStore = request.app.state.store

    # 1. Machine Bearer API Key auth
    if authorization and authorization.lower().startswith("bearer "):
        token = authorization[7:].strip()
        # Operator/Console synthetic token format for local/OIDC dev: "oidc:<org_id>:<role>:<user_id>"
        if token.startswith("oidc:"):
            parts = token.split(":")
            if len(parts) >= 3:
                org_id = parts[1]
                role = parts[2].upper()
                user_id = parts[3] if len(parts) > 3 else "console-user"
                if role not in ROLE_HIERARCHY:
                    raise HTTPException(status_code=401, detail={"code": "INVALID_ROLE", "message": "Invalid user role."})
                return AuthContext(
                    actor_type="USER",
                    actor_id=user_id,
                    organisation_id=org_id,
                    role=role,
                    scopes=["*"],
                )

        key_hash = hash_api_key(token)
        cred = store.lookup_credential_by_hash(key_hash)
        if not cred:
            raise HTTPException(status_code=401, detail={"code": "INVALID_CREDENTIAL", "message": "Invalid API credential."})
        if cred["status"] != "ACTIVE":
            raise HTTPException(status_code=401, detail={"code": "CREDENTIAL_REVOKED", "message": "API credential is not active."})
        return AuthContext(
            actor_type="AGENT",
            actor_id=cred["agent_id"],
            organisation_id=cred["organisation_id"],
            role="AGENT_RUNTIME",
            agent_id=cred["agent_id"],
            scopes=cred["scopes"],
            credential_id=cred["id"],
        )

    # 2. Console header-based OIDC dev session fallback (for operator UI in local mode)
    if x_asama_org_id and x_asama_role:
        role = x_asama_role.upper()
        if role not in ROLE_HIERARCHY:
            raise HTTPException(status_code=401, detail={"code": "INVALID_ROLE", "message": "Invalid role header."})
        return AuthContext(
            actor_type="USER",
            actor_id=x_asama_user_id or "operator-console",
            organisation_id=x_asama_org_id,
            role=role,
            scopes=["*"],
        )

    raise HTTPException(
        status_code=401,
        detail={"code": "UNAUTHENTICATED", "message": "Missing Bearer token or operator session headers."},
    )


def require_min_role(min_role: str) -> Callable[[AuthContext], AuthContext]:
    def dependency(ctx: AuthContext = Depends(get_auth_context)) -> AuthContext:
        if ctx.actor_type == "AGENT":
            raise HTTPException(
                status_code=403,
                detail={"code": "INSUFFICIENT_ROLE", "message": "Human operator role required."},
            )
        if ROLE_HIERARCHY.get(ctx.role, 0) < ROLE_HIERARCHY[min_role]:
            raise HTTPException(
                status_code=403,
                detail={"code": "INSUFFICIENT_ROLE", "message": f"Minimum role {min_role} required."},
            )
        return ctx

    return dependency


def enforce_tenant_access(ctx: AuthContext, target_org_id: str) -> None:
    if ctx.is_platform_admin:
        return
    if ctx.organisation_id != target_org_id:
        raise HTTPException(
            status_code=403,
            detail={"code": "TENANT_VIOLATION", "message": "Cross-organisation access is forbidden."},
        )
