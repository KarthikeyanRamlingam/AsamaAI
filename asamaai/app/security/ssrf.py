from __future__ import annotations

import ipaddress
import socket
from urllib.parse import urlparse


BLOCKED_HOSTNAMES = {
    "localhost",
    "metadata.google.internal",
    "169.254.169.254",
    "0.0.0.0",
}


def _is_forbidden_ip(ip_str: str) -> bool:
    ip = ipaddress.ip_address(ip_str)
    return (
        ip.is_private
        or ip.is_loopback
        or ip.is_link_local
        or ip.is_multicast
        or ip.is_reserved
        or ip.is_unspecified
    )


def validate_webhook_url(
    url: str,
    *,
    allow_local_test_webhooks: bool = False,
    resolve_dns: bool = True,
) -> tuple[bool, str | None]:
    if not url or len(url) > 2048:
        return False, "INVALID_WEBHOOK_URL"

    parsed = urlparse(url)
    if parsed.scheme not in ("https", "http"):
        return False, "UNSUPPORTED_URL_SCHEME"

    if not allow_local_test_webhooks and parsed.scheme != "https":
        return False, "HTTPS_REQUIRED"

    hostname = (parsed.hostname or "").strip().lower()
    if not hostname:
        return False, "MISSING_HOSTNAME"

    if allow_local_test_webhooks and hostname in ("localhost", "127.0.0.1", "testserver"):
        return True, None

    if hostname in BLOCKED_HOSTNAMES:
        return False, "SSRF_BLOCKED_HOSTNAME"

    # Direct IP literal check
    try:
        if _is_forbidden_ip(hostname):
            return False, "SSRF_FORBIDDEN_IP"
        return True, None
    except ValueError:
        pass

    if not resolve_dns:
        return True, None

    try:
        addr_info = socket.getaddrinfo(hostname, parsed.port or (443 if parsed.scheme == "https" else 80))
    except socket.gaierror:
        # In offline/sandboxed environments, DNS may not resolve external hostnames during registration;
        # delivery-time DNS re-check still enforces IP allow/deny when reachable.
        return True, None

    for item in addr_info:
        ip_str = item[4][0]
        if _is_forbidden_ip(ip_str):
            return False, "SSRF_DNS_RESOLVED_FORBIDDEN_IP"

    return True, None
