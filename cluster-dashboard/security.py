"""Explicit access policy for LAN dashboard exposure.

The dashboard supports three credential forms:

* Loopback peers and explicitly trusted LAN/Tailscale CIDRs for read-only
  viewer access (kept configurable by the caller).
* A bearer token in the ``Authorization`` header.
* An expiring, randomly generated session identifier stored in an
  ``HttpOnly`` cookie.  The raw bearer token is never a valid cookie value.

Trusted LAN workstations remain read-only viewers by default.  A trusted
workstation that proves the configured token does so by remembering the
resulting valid session cookie (which can use the longer remember TTL); LAN
membership alone never promotes a viewer to admin and never mints a session.

Session identifiers live only in memory, are stored as SHA-256 digests, are
compared in constant time, and expire after a bounded TTL.  The store is
thread-safe because the dashboard serves concurrent requests from a
``ThreadingHTTPServer``.
"""

from __future__ import annotations

import hashlib
import hmac
import ipaddress
import math
import secrets
import threading
import time
from http.cookies import SimpleCookie

LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "::1"}

SESSION_COOKIE_NAME = "compute_kombinat_session"
DEFAULT_SESSION_TTL_SECONDS = 12 * 60 * 60
# A trusted workstation can opt into remembering a valid session cookie for
# one week.  Seven days keeps the convenience window bounded (no permanent
# cookie) while remaining long enough for a dedicated workstation.
REMEMBER_SESSION_TTL_SECONDS = 7 * 24 * 60 * 60
DEFAULT_MAX_SESSIONS = 1024
MAX_SESSION_ID_LENGTH = 512

READ_ONLY_API_PATHS = frozenset(
    {
        "/api/state",
        "/api/models",
        "/api/benchmark/status",
        "/api/benchmark/history",
        # Ephemeral placement computation only; must not mutate coordinator
        # state, so LAN viewers may read/preview it.
        "/api/placement/preview",
        "/api/deployments/history",
    }
)
# Query keys that refresh the adaptive layer optimize preview on GET.
OPTIMIZE_QUERY_KEYS = frozenset({"model", "mode", "auto_distribute", "ctx", "context"})


def is_loopback_host(host: str) -> bool:
    return str(host or "").strip().lower() in LOOPBACK_HOSTS


def validate_bind_configuration(host: str, token: str) -> None:
    if not is_loopback_host(host) and (
        not str(token or "").strip()
        or str(token).strip().lower() in {"change-me-before-start", "changeme"}
    ):
        raise ValueError("a dashboard auth token is required when binding outside loopback")


def validate_tls_configuration(host: str, certificate: str, private_key: str) -> None:
    """Require a complete TLS pair whenever the dashboard leaves loopback."""
    if is_loopback_host(host):
        return
    if not str(certificate or "").strip() or not str(private_key or "").strip():
        raise ValueError("TLS certificate and private key are required for LAN dashboard access")


def resolve_session_ttl(remember: bool, ttl_seconds: float | None = None) -> float:
    """Return the bounded lifetime for a newly issued session.

    An explicit positive ``ttl_seconds`` wins; otherwise ``remember`` selects
    the one-week trusted-workstation lifetime and the default is 12 hours.
    """
    if ttl_seconds is not None:
        ttl = float(ttl_seconds)
    elif remember:
        ttl = float(REMEMBER_SESSION_TTL_SECONDS)
    else:
        ttl = float(DEFAULT_SESSION_TTL_SECONDS)
    if not math.isfinite(ttl) or ttl <= 0:
        raise ValueError("ttl_seconds must be positive")
    return ttl


def session_cookie_attributes(*, secure: bool, max_age: int | None = None) -> str:
    """Return cookie attributes for the dashboard session cookie."""
    attributes = ["HttpOnly", "SameSite=Strict", "Path=/"]
    if secure:
        attributes.append("Secure")
    if max_age is not None:
        age = int(max_age)
        if age < 0:
            raise ValueError("max_age must be non-negative")
        attributes.append(f"Max-Age={age}")
    return "; ".join(attributes)


def session_cookie_header(
    session_id: str,
    *,
    secure: bool,
    max_age: int | None = None,
) -> str:
    """Return a complete ``Set-Cookie`` value for a session identifier."""
    if not _valid_session_id_shape(session_id) or any(
        ch in session_id for ch in "\r\n;"
    ):
        raise ValueError("invalid session id")
    attributes = session_cookie_attributes(secure=secure, max_age=max_age)
    return f"{SESSION_COOKIE_NAME}={session_id}; {attributes}"


def _session_digest(session_id: str) -> str:
    return hashlib.sha256(session_id.encode("utf-8")).hexdigest()


def _constant_time_equals(left: str, right: str) -> bool:
    return hmac.compare_digest(left.encode("utf-8"), right.encode("utf-8"))


def _valid_session_id_shape(session_id: object) -> bool:
    return (
        isinstance(session_id, str)
        and bool(session_id)
        and len(session_id) <= MAX_SESSION_ID_LENGTH
    )


class SessionStore:
    """Thread-safe in-memory expiring session identifier store.

    ``clock`` is injectable so tests can advance time deterministically.  The
    default clock is monotonic, avoiding wall-clock jumps extending sessions.
    """

    def __init__(
        self,
        ttl_seconds: float = DEFAULT_SESSION_TTL_SECONDS,
        max_sessions: int = DEFAULT_MAX_SESSIONS,
        clock=time.monotonic,
    ) -> None:
        if float(ttl_seconds) <= 0:
            raise ValueError("ttl_seconds must be positive")
        if int(max_sessions) <= 0:
            raise ValueError("max_sessions must be positive")
        self.ttl_seconds = float(ttl_seconds)
        self.max_sessions = int(max_sessions)
        self._clock = clock
        self._lock = threading.RLock()
        # digest -> expiry timestamp.  Dict insertion order is the eviction
        # order when the store reaches max_sessions.
        self._sessions: dict[str, float] = {}

    def _now(self, now: float | None) -> float:
        return float(self._clock() if now is None else now)

    def _purge_locked(self, now: float) -> None:
        expired = [key for key, expires_at in self._sessions.items() if now >= expires_at]
        for key in expired:
            self._sessions.pop(key, None)

    def issue(self, ttl_seconds: float | None = None, now: float | None = None) -> str:
        ttl = self.ttl_seconds if ttl_seconds is None else float(ttl_seconds)
        if ttl <= 0:
            raise ValueError("ttl_seconds must be positive")
        current = self._now(now)
        with self._lock:
            self._purge_locked(current)
            while len(self._sessions) >= self.max_sessions:
                oldest = next(iter(self._sessions))
                self._sessions.pop(oldest, None)
            while True:
                raw = secrets.token_urlsafe(32)
                digest = _session_digest(raw)
                if digest not in self._sessions:
                    break
            self._sessions[digest] = current + ttl
            return raw

    def validate(self, session_id: object, now: float | None = None) -> bool:
        if not _valid_session_id_shape(session_id):
            return False
        candidate = _session_digest(session_id)
        current = self._now(now)
        matched = False
        expired: list[str] = []
        with self._lock:
            # Compare against every stored digest rather than using a raw hash
            # table lookup so validation uses constant-time comparisons.
            for stored, expires_at in list(self._sessions.items()):
                matches = hmac.compare_digest(stored, candidate)
                if matches and current < expires_at:
                    matched = True
                elif matches or current >= expires_at:
                    expired.append(stored)
            for key in expired:
                self._sessions.pop(key, None)
        return matched

    def revoke(self, session_id: object) -> bool:
        if not _valid_session_id_shape(session_id):
            return False
        candidate = _session_digest(session_id)
        revoked = False
        with self._lock:
            for stored in list(self._sessions):
                if hmac.compare_digest(stored, candidate):
                    self._sessions.pop(stored, None)
                    revoked = True
        return revoked

    def revoke_all(self) -> None:
        with self._lock:
            self._sessions.clear()

    def purge_expired(self, now: float | None = None) -> int:
        current = self._now(now)
        with self._lock:
            before = len(self._sessions)
            self._purge_locked(current)
            return before - len(self._sessions)

    def active_count(self, now: float | None = None) -> int:
        current = self._now(now)
        with self._lock:
            self._purge_locked(current)
            return len(self._sessions)

    def __len__(self) -> int:
        return self.active_count()


DEFAULT_SESSION_STORE = SessionStore()


def issue_session(
    ttl_seconds: float | None = None,
    now: float | None = None,
    *,
    store: SessionStore | None = None,
) -> str:
    """Issue a fresh random session identifier in the default or given store."""
    target = DEFAULT_SESSION_STORE if store is None else store
    return target.issue(ttl_seconds=ttl_seconds, now=now)


def validate_session(
    session_id: object,
    now: float | None = None,
    *,
    store: SessionStore | None = None,
) -> bool:
    target = DEFAULT_SESSION_STORE if store is None else store
    return target.validate(session_id, now=now)


def revoke_session(session_id: object, *, store: SessionStore | None = None) -> bool:
    target = DEFAULT_SESSION_STORE if store is None else store
    return target.revoke(session_id)


def _bearer_matches(token: str, authorization: str | None) -> bool:
    configured = str(token or "")
    if not configured:
        return False
    scheme, _, supplied = str(authorization or "").strip().partition(" ")
    supplied = supplied.strip()
    return (
        scheme.lower() == "bearer"
        and bool(supplied)
        and _constant_time_equals(supplied, configured)
    )


def _session_cookie_value(cookie_header: str | None) -> str | None:
    cookies = SimpleCookie()
    try:
        cookies.load(str(cookie_header or ""))
    except Exception:  # noqa: BLE001
        return None
    morsel = cookies.get(SESSION_COOKIE_NAME)
    if morsel is None:
        return None
    return str(morsel.value)


def _valid_session_cookie(
    token: str,
    cookie_header: str | None,
    session_store: SessionStore | None,
    clock=None,
) -> bool:
    session_id = _session_cookie_value(cookie_header)
    if not session_id:
        return False
    # Explicitly reject a raw bearer token presented as a cookie, even before
    # consulting the session store.
    configured = str(token or "")
    if configured and _constant_time_equals(session_id, configured):
        return False
    target = DEFAULT_SESSION_STORE if session_store is None else session_store
    now = None if clock is None else float(clock())
    return target.validate(session_id, now=now)


def authorize_api_request(
    host: str,
    token: str,
    authorization: str | None,
    cookie_header: str | None = None,
    client_ip: str | None = None,
    trusted_networks: str = "",
    *,
    session_store: SessionStore | None = None,
    clock=None,
) -> bool:
    """Authorize a viewer/read request.

    Loopback callers and configured trusted LAN/Tailscale CIDRs retain viewer
    access.  Otherwise a matching bearer token or a valid unexpired session
    identifier cookie is required.
    """
    if is_loopback_host(host):
        return True
    # A local updater/health checker talks to a non-loopback listener through
    # 127.0.0.1. Treat that peer as local without requiring a bearer token;
    # LAN and Tailscale clients still follow the CIDR/token policy below.
    if client_ip and is_loopback_host(client_ip):
        return True
    if client_ip and is_trusted_network(client_ip, trusted_networks):
        return True
    if _bearer_matches(token, authorization):
        return True
    return _valid_session_cookie(token, cookie_header, session_store, clock)


def authorize_admin_request(
    host: str,
    token: str,
    authorization: str | None,
    cookie_header: str | None = None,
    client_ip: str | None = None,
    trusted_networks: str = "",
    *,
    allow_trusted_networks_for_admin: bool = False,
    session_store: SessionStore | None = None,
    clock=None,
) -> bool:
    """Authorize an administrative/mutating request.

    Trusted LAN viewers are read-only by default: matching a trusted network
    is not enough for admin access unless the caller explicitly opts in with
    ``allow_trusted_networks_for_admin``.  Loopback peers remain trusted so
    the local updater/health checker keeps working.
    """
    if is_loopback_host(host):
        return True
    if client_ip and is_loopback_host(client_ip):
        return True
    if (
        allow_trusted_networks_for_admin
        and client_ip
        and is_trusted_network(client_ip, trusted_networks)
    ):
        return True
    if _bearer_matches(token, authorization):
        return True
    return _valid_session_cookie(token, cookie_header, session_store, clock)


def authorize_session_issuance(
    host: str,
    token: str,
    supplied_token: str | None = None,
    authorization: str | None = None,
    cookie_header: str | None = None,
    *,
    session_store: SessionStore | None = None,
    clock=None,
) -> bool:
    """Return true only when a session may be issued for this request.

    Session issuance requires proof of the configured bearer token (either
    the login body token or an ``Authorization: Bearer`` header) or an
    already-valid session cookie.  Trusted-network/loopback viewer bypasses
    alone must not mint a session.  An unauthenticated loopback-only server
    with no token configured is allowed to issue a local session.
    """
    configured = str(token or "")
    if not configured.strip():
        return is_loopback_host(host)
    if supplied_token is not None and _constant_time_equals(
        str(supplied_token).strip(), configured
    ):
        return True
    if _bearer_matches(configured, authorization):
        return True
    return _valid_session_cookie(configured, cookie_header, session_store, clock)


def is_admin_route(path: str, method: str = "GET") -> bool:
    """Classify dashboard routes as admin/mutating or read-only/viewer.

    Unknown API routes default to admin (fail closed).  Worker lifecycle
    routes under ``/api/v1/workers`` authenticate with per-worker registration
    tokens and are handled separately by the server, so they are not
    dashboard-admin routes.  ``/api/auth/session`` is the login/session-status
    endpoint: GET/HEAD/OPTIONS report viewer-visible status, while POST
    issuance is separately token-gated and stays non-admin for classification.
    """
    raw = str(path or "")
    route, _, query = raw.partition("?")
    verb = str(method or "GET").strip().upper()
    if route == "/api/auth/session":
        if verb in {"GET", "HEAD", "OPTIONS"}:
            return False
        # Session issuance is special-cased and requires token/session proof.
        if verb == "POST":
            return False
        return route.startswith("/api/")
    if route == "/api/v1/workers" or route.startswith("/api/v1/workers/"):
        return False
    if verb in {"GET", "HEAD", "OPTIONS"}:
        if route in READ_ONLY_API_PATHS:
            return False
        if route == "/api/layers/optimize":
            if not query:
                return False
            for chunk in query.split("&"):
                if not chunk:
                    continue
                key, _, _value = chunk.partition("=")
                if key in OPTIMIZE_QUERY_KEYS:
                    return True
            return False
        # Unknown API reads are admin-by-default until explicitly allowlisted.
        return route.startswith("/api/")
    return route.startswith("/api/")


def authorize_route_request(
    host: str,
    token: str,
    path: str,
    method: str = "GET",
    authorization: str | None = None,
    cookie_header: str | None = None,
    client_ip: str | None = None,
    trusted_networks: str = "",
    *,
    allow_trusted_networks_for_admin: bool = False,
    session_store: SessionStore | None = None,
    clock=None,
) -> bool:
    """Authorize a request using the viewer/admin route classification."""
    if is_admin_route(path, method):
        return authorize_admin_request(
            host,
            token,
            authorization,
            cookie_header,
            client_ip,
            trusted_networks,
            allow_trusted_networks_for_admin=allow_trusted_networks_for_admin,
            session_store=session_store,
            clock=clock,
        )
    return authorize_api_request(
        host,
        token,
        authorization,
        cookie_header,
        client_ip,
        trusted_networks,
        session_store=session_store,
        clock=clock,
    )


def is_trusted_network(client_ip: str, networks: str) -> bool:
    """Return true only when the peer address belongs to configured CIDRs."""
    try:
        address = ipaddress.ip_address(str(client_ip).strip())
    except ValueError:
        return False
    for raw in str(networks or "").split(","):
        try:
            if address in ipaddress.ip_network(raw.strip(), strict=False):
                return True
        except ValueError:
            continue
    return False
