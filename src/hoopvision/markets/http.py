"""Small JSON client for the public market APIs."""

from __future__ import annotations

import gzip
import json
import time
import urllib.parse
import urllib.request
from typing import Any

USER_AGENT = "hoopvision-markets/0.1 (+https://github.com/dany331x/hoopvision)"


class FetchError(RuntimeError):
    """A market API did not answer with JSON."""


def get_json(
    url: str,
    params: dict[str, Any] | None = None,
    timeout: float = 20.0,
    retries: int = 2,
) -> Any:
    target = url
    if params:
        target = f"{url}?{urllib.parse.urlencode(params)}"
    last: Exception | None = None
    for attempt in range(retries + 1):
        try:
            request = urllib.request.Request(
                target,
                headers={
                    "User-Agent": USER_AGENT,
                    "Accept": "application/json",
                    "Accept-Encoding": "gzip",
                },
            )
            with urllib.request.urlopen(request, timeout=timeout) as response:
                body = response.read()
                if response.headers.get("Content-Encoding") == "gzip":
                    body = gzip.decompress(body)
                return json.loads(body.decode("utf-8"))
        except Exception as error:  # noqa: BLE001 - retry any transport or JSON error
            last = error
            if attempt < retries:
                time.sleep(0.5 * (attempt + 1))
    raise FetchError(f"GET {target} failed: {last}")
