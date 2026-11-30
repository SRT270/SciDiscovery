"""Small HTTP helper with polite rate limiting and retries."""
from __future__ import annotations

import logging
import threading
import time

import requests

log = logging.getLogger(__name__)

USER_AGENT = "SciDiscovery/1.0 (research assistant; +https://github.com/)"


class RateLimitedSession:
    def __init__(self, min_interval_s: float = 1.0, timeout: float = 30.0, retries: int = 3) -> None:
        self.min_interval = min_interval_s
        self.timeout = timeout
        self.retries = retries
        self._last = 0.0
        self._lock = threading.Lock()
        self.session = requests.Session()
        self.session.headers["User-Agent"] = USER_AGENT

    def get(self, url: str, **kwargs) -> requests.Response:
        last_exc: Exception | None = None
        for attempt in range(1, self.retries + 1):
            with self._lock:
                wait = self.min_interval - (time.time() - self._last)
                if wait > 0:
                    time.sleep(wait)
                self._last = time.time()
            try:
                r = self.session.get(url, timeout=kwargs.pop("timeout", self.timeout), **kwargs)
                if r.status_code in (429, 500, 502, 503, 504):
                    raise requests.HTTPError(f"HTTP {r.status_code}", response=r)
                r.raise_for_status()
                return r
            except requests.RequestException as e:
                last_exc = e
                log.warning("GET %s failed (attempt %d/%d): %s", url[:120], attempt, self.retries, e)
                time.sleep(min(2**attempt, 20))
        raise ConnectionError(f"Request failed after {self.retries} attempts: {last_exc}")
