"""The data loaders: `Corpus()` and `Instruct()` get their rows from the server.

The server reads the Färdkost folder and sends each row as one line of JSON text (see `fjallstation.server`). The
address of the server is the argument `url`, else the variable `FJALLSTATION_SERVER`, else http://127.0.0.1:8040:
the same rule as for `Env()`.
"""

import json
import os
import time
import urllib.error
import urllib.request
import warnings

from fjallstation.env import DEFAULT_SERVER

BATCH = 1000                             # rows in one request; the server gives 1000 at most
TRIES = 6                                # requests for one batch, one second apart, when the server answers "ask again"


def _address(url: str | None) -> str:
    return (url or os.environ.get("FJALLSTATION_SERVER") or DEFAULT_SERVER).rstrip("/")


def _get(address: str, with_version: bool = False):
    """The body of the answer; with `with_version` also the version of the data that the server names."""
    for attempt in range(1, TRIES + 1):
        try:
            with urllib.request.urlopen(address, timeout=600) as response:
                body = response.read()
                return (body, response.headers.get("X-Data-Version")) if with_version else body
        except urllib.error.HTTPError as e:
            text = e.read().decode(errors="replace")[:300]
            if e.code == 503 and attempt < TRIES:                 # the data of the server changes at this moment
                time.sleep(1.0)
                continue
            raise RuntimeError(f"The server refused the request ({e.code}): {text}") from None
        except urllib.error.URLError as e:
            raise ConnectionError(f"No answer from the server at {address}: {e.reason}. Start it with: fjallstation server --fardkost <folder>") from None


def rows(name: str, url: str | None = None):
    """All rows of `corpus` or `instruct` from the server, in the order of the server, one batch for each request.

    The server can take new data into use during a read. Then the read goes on in the new data at the same row
    number, with one warning: a row can come twice or be missed.
    """
    start, version = 0, None
    while True:
        body, now = _get(f"{_address(url)}/v1/{name}?start={start}&count={BATCH}", with_version=True)
        if version is not None and now != version:
            warnings.warn(f"The {name} data of the server changed during this read (version {version} to {now}). "
                          f"The read goes on in the new data at row {start}; a row can come twice or be missed.", stacklevel=2)
        version, lines = now, body.splitlines()
        if not lines:
            return
        for line in lines:
            yield json.loads(line)
        start += len(lines)


def _count(name: str, url: str | None) -> int:
    """The number of rows that the server has. No row is an error with a clear text."""
    count = json.loads(_get(_address(url) + "/v1/health")).get(name, 0)
    if not count:
        raise LookupError(f"The server at {_address(url)} has no {name} data. Its data folder needs a set in {name}/ (see docs/data.md).")
    return count


def Instruct(url: str | None = None):
    """Chats for supervised fine-tuning.

    Returns a Hugging Face `datasets.Dataset`. Each row has `id` and `messages`.
    `messages` is a list of `{"role": ..., "content": ...}` items.
    """
    import datasets

    _count("instruct", url)
    return datasets.Dataset.from_list(list(rows("instruct", url)))


def Corpus(url: str | None = None):
    """Domain text: raw text of one domain, for training by next-word prediction.

    Returns a Hugging Face `datasets.IterableDataset`, the streaming form: a loop gets the rows from the server
    batch by batch and does not load them all. Each row has `id`, `text` and `source`.
    """
    import datasets

    _count("corpus", url)
    # No `features` here: with them the library converts each row again, and a loop over the texts is 2.5 times slower.
    return datasets.IterableDataset.from_generator(rows, gen_kwargs={"name": "corpus", "url": url})
