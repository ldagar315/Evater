import logging
import time
from typing import Any, Callable, Optional

import httpx

from supabase import Client, create_client
from supabase.lib.client_options import SyncClientOptions

from .config import get_settings
from .errors import ConfigurationError

logger = logging.getLogger(__name__)


def create_supabase_client(jwt: Optional[str] = None) -> Client:
    settings = get_settings()
    supabase_url = settings.supabase_url
    supabase_key = settings.supabase_api_key

    if not supabase_url or not supabase_key:
        logger.error("Missing SUPABASE_URL or SUPABASE_API_KEY")
        raise ConfigurationError()

    import hashlib
    logger.info("supabase key fingerprint len=%d sha=%s", len(supabase_key), hashlib.sha256(supabase_key.encode()).hexdigest()[:10])
    if jwt:
        # Forward the user's JWT to PostgREST explicitly. Passing it through
        # SyncClientOptions headers makes the gateway reject sb_publishable_
        # keys with "Invalid API key".
        client = create_client(supabase_url, supabase_key)
        client.postgrest.auth(jwt)
        return client

    return create_client(supabase_url, supabase_key)


def create_supabase_service_client() -> Client:
    """Create the trusted backend client used for answer-key reads.

    The service-role key must never be sent to the browser. Keeping this
    separate from create_supabase_client prevents an anon/publishable key from
    being silently promoted to a privileged key.
    """
    settings = get_settings()
    supabase_url = settings.supabase_url
    service_role_key = settings.supabase_service_role_key

    if not supabase_url or not service_role_key:
        logger.error("Missing SUPABASE_URL or SUPABASE_SERVICE_ROLE_KEY")
        raise ConfigurationError()

    return create_client(supabase_url, service_role_key)


# Transient transport failures worth one transparent retry: the Supabase edge
# (or the pooler in front of it) occasionally severs a live HTTP/2 connection
# mid-request ("Server disconnected"), which otherwise surfaces as a 500 even
# though the very next attempt succeeds.
TRANSIENT_TRANSPORT_ERRORS = (
    httpx.RemoteProtocolError,
    httpx.ConnectError,
    httpx.ConnectTimeout,
    httpx.ReadError,
    httpx.ReadTimeout,
    httpx.PoolTimeout,
)


def run_with_retry(operation: Callable[[], Any], *, attempts: int = 3, base_delay: float = 0.3) -> Any:
    """Run a read-only Supabase operation, retrying transient transport drops.

    Only wrap operations that are safe to repeat (reads and idempotent
    upserts); never wrap one-shot inserts.
    """
    for attempt in range(attempts):
        try:
            return operation()
        except TRANSIENT_TRANSPORT_ERRORS:
            if attempt == attempts - 1:
                raise
            time.sleep(base_delay * (attempt + 1))
