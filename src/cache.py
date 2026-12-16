import hashlib
import json
import logging
from typing import Any, Optional
import redis

logger = logging.getLogger(__name__)


class TenantRedisCache:
    """Tenant-namespaced Cache-Aside layer with graceful Redis fallback."""

    def __init__(self, redis_url: str, ttl_seconds: int = 3600):
        self.ttl = ttl_seconds
        try:
            self.client = redis.Redis.from_url(
                redis_url,
                decode_responses=True,
                socket_connect_timeout=2,
                socket_timeout=2,
            )
            self.client.ping()
            self.enabled = True
        except redis.RedisError as exc:
            logger.warning("Redis unavailable; running in graceful fallback mode: %s", exc)
            self.client = None
            self.enabled = False

    @staticmethod
    def _build_key(tenant_id: str, query: str, top_k: int) -> str:
        clean_tenant = tenant_id.strip().lower()
        normalized_query = f"{clean_tenant}::k={top_k}::{query.strip().lower()}"
        digest = hashlib.sha256(normalized_query.encode("utf-8")).hexdigest()
        return f"audit_rag:{clean_tenant}:{digest}"

    def get(self, tenant_id: str, query: str, top_k: int) -> Optional[dict[str, Any]]:
        if not self.enabled or not self.client:
            return None
        try:
            raw = self.client.get(self._build_key(tenant_id, query, top_k))
            return json.loads(raw) if raw else None
        except redis.RedisError as exc:
            logger.warning("Redis GET failed (falling back to DB): %s", exc)
            return None

    def set(self, tenant_id: str, query: str, top_k: int, payload: dict[str, Any]) -> None:
        if not self.enabled or not self.client:
            return
        try:
            self.client.setex(
                self._build_key(tenant_id, query, top_k),
                self.ttl,
                json.dumps(payload),
            )
        except redis.RedisError as exc:
            logger.warning("Redis SET failed: %s", exc)

    def close(self) -> None:
        if self.client:
            try:
                self.client.close()
            except redis.RedisError:
                pass