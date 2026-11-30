"""A small example of the data: five texts, five chats and five tasks.

    fjallstation example ./fardkost

The files are a part of the package, so the command needs no Docker and no network. The folder has the format of
docs/data.md, and that document names the source of each example.
"""

import shutil
from pathlib import Path

FARDKOST = Path(__file__).parent / "fardkost"


def make(folder) -> Path:
    """Copy the example data into `folder`. Other sets in the folder stay as they are."""
    folder = Path(folder)
    for part in sorted(FARDKOST.rglob("*.parquet")):
        target = folder / part.relative_to(FARDKOST)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(part, target)
    return folder
