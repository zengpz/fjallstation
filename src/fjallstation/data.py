"""The data loaders: `Corpus()` and `Instruct()` get their rows from the server.

The server reads the Färdkost folder and sends each row as one line of JSON text (see `fjallstation.server`). The
address of the server is the argument `url`, else the variable `FJALLSTATION_SERVER`, else http://127.0.0.1:8040:
the same rule as for `Env()`.
"""

import json
import os
import urllib.error
import urllib.request

from fjallstation.env import DEFAULT_SERVER

BATCH = 1000                             # rows in one request; the server gives 1000 at most


def _address(url: str | None) -> str:
    return (url or os.environ.get("FJALLSTATION_SERVER") or DEFAULT_SERVER).rstrip("/")


def _get(address: str) -> bytes:
    try:
        with urllib.request.urlopen(address, timeout=600) as response:
            return response.read()
    except urllib.error.HTTPError as e:
        raise RuntimeError(f"The server refused the request ({e.code}): {e.read().decode(errors='replace')[:300]}") from None
    except urllib.error.URLError as e:
        raise ConnectionError(f"No answer from the server at {address}: {e.reason}. Start it with: fjallstation server --fardkost <folder>") from None


def rows(name: str, url: str | None = None):
    """All rows of `corpus` or `instruct` from the server, in the order of the server, one batch for each request."""
    start = 0
    while True:
        lines = _get(f"{_address(url)}/v1/{name}?start={start}&count={BATCH}").splitlines()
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
