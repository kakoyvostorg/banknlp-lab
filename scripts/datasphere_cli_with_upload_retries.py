from __future__ import annotations

import sys
import time
from typing import BinaryIO

import requests
from datasphere import files as datasphere_files
from datasphere.main import main

_original_put = requests.put


def _put_with_retries(url: str, *, data: BinaryIO, **kwargs: object) -> requests.Response:
    start = data.tell()
    attempts = 4
    for attempt in range(1, attempts + 1):
        data.seek(start)
        try:
            return _original_put(url, data=data, timeout=(20, 300), **kwargs)
        except (requests.exceptions.ConnectionError, requests.exceptions.Timeout):
            if attempt == attempts:
                raise
            delay = 2 ** (attempt - 1)
            print(
                f"DataSphere upload connection failed; retrying in {delay}s "
                f"({attempt}/{attempts})",
                file=sys.stderr,
                flush=True,
            )
            time.sleep(delay)
    raise AssertionError("unreachable")


if __name__ == "__main__":
    datasphere_files.requests.put = _put_with_retries
    raise SystemExit(main())
