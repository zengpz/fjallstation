"""The server: it sends the texts and the chats, it gives tasks and it scores results. It runs no simulation.

    fjallstation server --fardkost <folder>          (or: python -m fjallstation.server --fardkost <folder>)

`Corpus()` and `Instruct()` of a client get their rows from the server: the texts of all sets of `corpus/` and the
chats of all sets of `instruct/`, each row as one line of JSON text, ready to train on. The server does not hold
this data. It keeps an index (for each Parquet file its row groups and their numbers of rows, from the end of the
file), and it reads from the files only the row groups that a request asks for. So the size of the data is not a
limit for the memory of the server, and the start does not read the data. A cache with a fixed size keeps the row
groups that were read last, as ready lines.

The tasks of `Env()` work in the same way. The index has the ids of the tasks and the place of each task (file, row
group, row). The server reads a task from its file when a client asks for it, checks it at that time, and keeps
the tasks that were used last in the same cache. A task with a fault is not given: a random choice passes over it,
and the health answer counts it. `fjallstation check` reads and checks every task of a folder.

The server looks at the folder again at a fixed interval (`--reload-seconds`). New, changed and removed sets come
into use while the server runs. An open episode keeps the task that it got. Each state of the data has a version,
which the server gives in the health answer and with each answer of rows.
"""

import argparse
import bisect
import glob
import hashlib
import itertools
import json
import math
import os
import random
import re
import secrets
import sys
import threading
import time
from array import array
from collections import OrderedDict, deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs

import numpy as np
import pyarrow.parquet as pq

from fjallstation import score
from fjallstation.image import IMAGE, fjallstation_task

MAX_BODY_BYTES = 50_000_000              # a longer request is refused
MAX_TICKETS = 200_000                    # active and completed records; only completed tickets can be removed
MAX_ROWS = 1000                          # most rows of text or chats in one answer
ROWS = {"corpus": ("id", "text", "source"), "instruct": ("id", "messages")}      # the columns of a row that the server sends
SET_NAME = re.compile(r"[A-Za-z0-9_-]+")  # a folder with another name is not a set (for example a set that is being written: `<set>.new`)
TASK_SET = re.compile(r"tasks(-[a-z0-9-]+)?")       # the name of a task set in `env/`
CACHE_MB = 512                           # memory for the row groups that were read last, as ready lines
RELOAD_SECONDS = 60                      # the time between two looks at the data folder
PICKS = 20                               # random choices of a task before the server gives up, when tasks have a fault


class BadTask(ValueError):
    """A task of the data folder has a fault: its settings, its files or its reference values are not right."""


class StationFull(RuntimeError):
    """No slot for a new episode; all retained tickets are active."""


def check_task(row: dict, spec: dict, table: dict) -> None:
    """Raise ValueError when a task has invalid settings, file definitions or reference values."""
    if not all(isinstance(spec.get(key), list) for key in ("libraries", "hidden_files")) or not isinstance(spec.get("eval"), dict):
        raise ValueError("the settings need msl, libraries, hidden_files and eval")
    if not isinstance(spec["eval"].get("outputs"), list) or not spec["eval"]["outputs"]:
        raise ValueError("the settings name no required output")
    fjallstation_task.check({"model_name": row.get("model_name"), "run": score.run_part(spec)})     # the rules of the image command
    files = spec.get("files", {})
    if not isinstance(files, dict):
        raise ValueError("files must map plain filenames to text")
    for name, text in files.items():
        if not isinstance(name, str) or not name or "/" in name or name.startswith(".") or "\0" in name:
            raise ValueError(f"not a plain file name: {name!r}")
        if not isinstance(text, str):
            raise ValueError(f"the contents of file {name!r} must be text")
    ev = spec["eval"]
    outputs, start, stop, interval = ev["outputs"], ev.get("start_time", 0), ev["stop_time"], ev["interval"]
    limit = spec.get("limit", score.LIMIT)
    limits = [limit.get(name) for name in outputs] if isinstance(limit, dict) else [limit]
    if not all(isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) and x > 0 for x in limits):
        raise ValueError("the limit is not a number above zero, or an output has no limit")
    time_ = table.get("time") if isinstance(table, dict) else None
    if not isinstance(time_, list) or not time_ or not all(isinstance(t, (int, float)) and math.isfinite(t) for t in time_):
        raise ValueError("the reference values have no times, or a time that is not a number")
    if any(a > b for a, b in zip(time_, time_[1:])) or time_[0] > start + 1e-9 * interval or time_[-1] < stop - 1e-6 * interval:
        raise ValueError("the reference values do not cover the time from start_time to stop_time in order")
    for name in outputs:
        if not isinstance(table.get(name), list) or len(table[name]) != len(time_):
            raise ValueError(f"the reference values of {name} are missing, or their count is not the count of the times")


def prepare(row: dict, where: str) -> dict:
    """One row of a task set as a task that is ready to give and to score. BadTask: the row is not right."""
    row = dict(row)
    try:
        spec, table = json.loads(row["spec"]), json.loads(row["reference_outputs"])
        if row.get("files"):
            spec["files"] = json.loads(row.pop("files"))           # the data files of a task with measured data
        check_task(row, spec, table)
        steps = score.time_steps(spec["eval"])            # the scoring needs the fixed time steps only
        reference = {"time": steps} | {n: score.on_steps(table, n, steps) for n in spec["eval"]["outputs"]}
        for name, values in reference.items():
            finite = values[np.isfinite(values)]
            if name != "time" and (not finite.size or finite.max() - finite.min() <= 1e-9):
                raise ValueError(f"the reference values of {name} are constant; the error is measured against their range")
    except (KeyError, TypeError, ValueError) as fault:
        raise BadTask(f"Task {row.get('id')!r} in {where}: {fault}") from None
    return {**row, "spec": spec, "reference_outputs": reference}


def weight(task) -> int:
    """About the bytes of memory that a ready task needs, or the text of its fault."""
    if isinstance(task, str):
        return 200 + len(task)
    texts = sum(len(value) for value in task.values() if isinstance(value, str))
    files = sum(len(text) for text in task["spec"].get("files", {}).values())
    return 4000 + texts + files + sum(values.nbytes for values in task["reference_outputs"].values())


def load_task_set(folder: Path) -> dict:
    """All tasks of one set, by task id, each one checked. This reads the whole set; the server reads single tasks."""
    tasks = {}
    for f in sorted(glob.glob(str(Path(folder) / "part-*.parquet"))):
        for row in pq.read_table(f).to_pylist():
            task = prepare(row, f)
            if task["id"] in tasks:
                raise BadTask(f"Task {task['id']!r} in {f}: another task has the same id")
            tasks[task["id"]] = task
    return tasks


def join_tasks(sets: dict) -> dict:
    """The tasks of all sets in one dict. A task id is in one set only."""
    tasks = {}
    for name in sorted(sets):
        for task_id, task in sets[name].items():
            if task_id in tasks:
                raise ValueError(f"Task {task_id!r} is in two task sets; one of them is {name}.")
            tasks[task_id] = task
    return tasks


def task_look(fardkost: Path) -> tuple | None:
    """The look of the task sets: `env/tasks` and each `env/tasks-<name>`."""
    seen = look(Path(fardkost) / "env")
    return seen if seen is None else tuple(one for one in seen if TASK_SET.fullmatch(one[0]))


def load_tasks(fardkost: Path) -> dict:
    """The tasks of the sets `env/tasks` and `env/tasks-<name>`, by task id."""
    tasks = join_tasks({name: load_task_set(Path(fardkost) / "env" / name) for name, _ in task_look(fardkost) or ()})
    if not tasks:
        raise FileNotFoundError(f"No task in {Path(fardkost) / 'env'}. The server needs a set such as env/tasks-<name> (see docs/data.md).")
    return tasks


def look(folder: Path) -> tuple | None:
    """What a folder with sets looks like now: for each set its name and the name, size and time of each part file.

    This opens no file. Two looks that are equal mean that the sets did not change. None: the folder is not there.
    A set that goes away during the look is left out; the look after it is different, so the server looks again.
    """
    try:
        with os.scandir(folder) as entries:
            names = sorted(e.name for e in entries if SET_NAME.fullmatch(e.name) and e.is_dir())
    except FileNotFoundError:
        return None
    sets = []
    for name in names:
        try:
            with os.scandir(os.path.join(folder, name)) as entries:
                parts = sorted((e.name, e.stat().st_size, e.stat().st_mtime_ns) for e in entries
                               if e.name.startswith("part-") and e.name.endswith(".parquet"))
        except FileNotFoundError:
            continue
        if parts:
            sets.append((name, tuple(parts)))
    return tuple(sets)


def version_of(seen: tuple | None) -> str:
    """A short name for one state of the data. It changes when a part file is added, removed or changed."""
    return hashlib.sha256(repr(seen or ()).encode()).hexdigest()[:12]


class Cache:
    """What was read last, ready to use: row groups as lines, and tasks. The oldest ones go when the limit of bytes is reached."""

    def __init__(self, limit_bytes: int):
        self.limit, self.used, self.items, self.lock, self.making = limit_bytes, 0, OrderedDict(), threading.Lock(), {}

    def get(self, key, make):
        """The value of `key`. For a value that is not here, `make()` gives the value and its size in bytes."""
        with self.lock:
            if key in self.items:
                self.items.move_to_end(key)
                return self.items[key][0]
            gate = self.making.setdefault(key, threading.Lock())
        with gate:                                               # one request reads from the file; the others wait for it
            with self.lock:
                if key in self.items:
                    return self.items[key][0]
            try:
                value, size = make()                             # not under the lock of the cache: reading a file takes time
            finally:
                with self.lock:
                    self.making.pop(key, None)
            self.put(key, value, size)
        return value

    def put(self, key, value, size: int) -> None:
        with self.lock:
            if key not in self.items and size <= self.limit:
                self.items[key] = (value, size)
                self.used += size
                while self.used > self.limit:
                    self.used -= self.items.popitem(last=False)[1][1]


class Rows:
    """The rows of `corpus` or `instruct` as an index of the Parquet files. The rows are read when a request asks for them.

    The order is fixed: the sets by name, the part files by name, the rows as they are in a file. The index has for
    each file its row groups with their numbers of rows, and the number of its first row. A file that did not change
    keeps its entry from the index before, so a new index opens only the new and the changed files.
    """

    def __init__(self, folder: Path | None, name: str, seen: tuple = (), before: "Rows | None" = None):
        self.name, self.version = name, version_of(seen)
        known = {entry[:3]: entry[3] for entry in before.files} if before is not None else {}
        self.files, self.starts, self.total = [], array("q"), 0
        for set_name, parts in seen:
            for part, size, changed in parts:
                path = os.path.join(folder, set_name, part)
                counts = known.get((path, size, changed))
                if counts is None:
                    meta = pq.read_metadata(path)
                    counts = array("q", (meta.row_group(i).num_rows for i in range(meta.num_row_groups)))
                self.files.append((path, size, changed, counts))
                self.starts.append(self.total)
                self.total += sum(counts)

    def group_lines(self, path: str, group: int, rows: int) -> list:
        """One row group of one file as ready lines: each row as one line of JSON text."""
        file = pq.ParquetFile(path)
        columns = [c for c in ROWS[self.name] if c in file.schema_arrow.names]
        table = file.read_row_group(group, columns=columns)
        if table.num_rows != rows:
            raise ValueError(f"{path} is not the file that the index has")
        values = [table.column(c).to_pylist() if c in columns else [None] * rows for c in ROWS[self.name]]
        return [(json.dumps(dict(zip(ROWS[self.name], row)), ensure_ascii=False) + "\n").encode() for row in zip(*values)]

    @staticmethod
    def sized(lines: list) -> tuple:
        return lines, sum(map(len, lines)) + 40 * len(lines)

    def lines(self, start: int, count: int, cache: Cache) -> bytes:
        """The rows from `start`, `count` at most, as lines of JSON text. Past the end: nothing."""
        out, end = [], min(start + count, self.total)
        at = bisect.bisect_right(self.starts, start) - 1
        while start < end:
            path, size, changed, counts = self.files[at]
            first = self.starts[at]
            for group, rows in enumerate(counts):
                if first <= start < min(end, first + rows):      # the next row is in this row group
                    lines = cache.get((path, size, changed, group), lambda: self.sized(self.group_lines(path, group, rows)))
                    out += lines[start - first:end - first]
                    start = min(end, first + rows)
                first += rows
            at += 1
        return b"".join(out)


class Tasks:
    """The tasks of `Env()` as an index of the Parquet files. A task is read and checked when a client asks for it.

    The index has the ids of the tasks and, for each id, its file, row group and row. A file that did not change
    keeps its entry from the index before, so a new index opens only the new and the changed files. `given` holds
    tasks that are ready, for a station with no data folder.
    """

    def __init__(self, folder: Path | None = None, seen: tuple = (), before: "Tasks | None" = None, given: dict | None = None):
        self.version, self.given, self.bad = version_of(seen), dict(given or {}), {}
        known = {entry[:3]: entry[3] for entry in before.files} if before is not None else {}
        self.files, self.where = [], {}
        for set_name, parts in seen:
            for part, size, changed in parts:
                path = os.path.join(folder, set_name, part)
                groups = known.get((path, size, changed))
                if groups is None:
                    groups = self.ids_in(path)
                for group, ids in enumerate(groups):
                    for row, task_id in enumerate(ids):
                        if not isinstance(task_id, str) or not task_id:
                            raise ValueError(f"A task in {path} has no id")
                        if task_id in self.where:
                            raise ValueError(f"Task {task_id!r} is in the data two times: in {self.files[self.where[task_id][0]][0]} and in {path}")
                        self.where[task_id] = (len(self.files), group, row)
                self.files.append((path, size, changed, groups))
        self.ids = sorted({*self.where, *self.given})             # a fixed order, for a random choice with a seed

    @staticmethod
    def ids_in(path: str) -> tuple:
        """The task ids of one part file, for each of its row groups. This reads the id column only."""
        file = pq.ParquetFile(path)
        ids = file.read(columns=["id"]).column("id").to_pylist()
        counts = [file.metadata.row_group(group).num_rows for group in range(file.num_row_groups)]
        return tuple(tuple(ids[end - count:end]) for count, end in zip(counts, itertools.accumulate(counts)))

    def __len__(self) -> int:
        return len(self.ids)

    def __iter__(self):
        return iter(self.ids)

    def __contains__(self, task_id) -> bool:
        return task_id in self.where or task_id in self.given

    def task(self, task_id: str, cache: Cache) -> dict:
        """One task, ready to give and to score. KeyError: no task has this id. BadTask: the task has a fault."""
        if task_id in self.given:
            return self.given[task_id]
        if task_id not in self.where:
            raise KeyError(task_id)
        number, group, row = self.where[task_id]
        path, size, changed, groups = self.files[number]

        def read() -> tuple:                                     # a row group is read as a whole, so all its tasks are made ready
            rows = pq.ParquetFile(path).read_row_group(group).to_pylist()
            if tuple(one.get("id") for one in rows) != groups[group]:
                raise OSError(f"{path} is not the file that the index has")
            made = []
            for one in rows:
                try:
                    made.append(prepare(one, path))
                except BadTask as fault:
                    made.append(str(fault))                      # the text of the fault stands in the place of the task
            for other, task in enumerate(made):
                if other != row:
                    cache.put(("task", path, size, changed, group, other), task, weight(task))
            return made[row], weight(made[row])

        task = cache.get(("task", path, size, changed, group, row), read)
        if isinstance(task, str):
            self.bad[task_id] = task
            raise BadTask(task)
        return task


class Station:
    """The state of the server: the index of the texts and chats, the index of the tasks, the open tickets and the record of the rewards.

    With `fardkost`, the station takes its data from this folder, and `refresh()` looks at the folder again. With no
    folder it has the given tasks only: a dict of tasks that are ready, by task id.
    """

    def __init__(self, tasks: dict, data: Path, image: str = IMAGE, seed: int | None = None,
                 fardkost: Path | None = None, cache_mb: float = CACHE_MB):
        self.tasks, self.image = Tasks(given=tasks), image
        self.fardkost = Path(fardkost) if fardkost is not None else None
        self.rows = {name: Rows(None, name) for name in ROWS}
        self.cache = Cache(int(cache_mb * 1e6))
        self.seen = {}                                # the last look at each part of the folder
        self.faults = {}                              # a part of the data that could not be read at the last look
        self.looks, self.looked, self.looking = 0, 0.0, threading.Lock()
        self.data = Path(data)
        self.data.mkdir(parents=True, exist_ok=True)
        self.random = random.Random(seed)
        self.tickets = {}
        self.completed = deque()        # tickets in completion order, for constant-time cleanup
        self.lock = threading.Lock()
        if self.fardkost is not None:
            self.refresh(first=True)

    def versions(self) -> dict:
        return {**{name: rows.version for name, rows in self.rows.items()}, "tasks": self.tasks.version}

    def refresh(self, first: bool = False, after: int | None = None) -> bool:
        """Look at the data folder again and take into use what changed. True when something changed.

        At the start, a file that cannot be read stops the server. Later, the part with such a file (the texts, the
        chats or the tasks) stays as it was, the fault is in the health answer, and the next look that differs tries
        again. The content of a task is not checked here: the server checks a task when it reads it.
        """
        took = False
        with self.looking:                                        # one look at a time
            if after is not None and (self.looks != after or time.monotonic() - self.looked < 1.0):
                return False                                      # a request asks for a look, and a look was done a moment ago
            for name in (*ROWS, "tasks"):
                folder = self.fardkost / (name if name in ROWS else "env")
                see = (lambda: look(folder)) if name in ROWS else (lambda: task_look(self.fardkost))
                seen, before = see(), self.seen.get(name)
                if not first and before and (seen is None or {one[0] for one in before} - {one[0] for one in seen}):
                    time.sleep(1.0)                               # a set that is put in the place of an old one can be away for a moment
                    seen = see()
                if seen == before:
                    continue
                self.seen[name] = seen
                try:
                    if seen is None and before:                   # for example a disk that is not there: not the same as no data
                        raise FileNotFoundError(f"the folder {folder} is gone")
                    if name in ROWS:
                        self.rows[name] = Rows(folder, name, seen or (), self.rows[name])
                    else:
                        self.tasks = Tasks(folder, seen or (), self.tasks)
                except Exception as fault:
                    if first:
                        raise
                    self.faults[name] = f"{type(fault).__name__}: {fault}"
                    print(f"fjallstation server: the {name} of the data folder stay as they were: {self.faults[name]}", file=sys.stderr, flush=True)
                else:
                    self.faults.pop(name, None)
                    took = True
            self.looks, self.looked = self.looks + 1, time.monotonic()
        return took

    def pick(self, tasks: Tasks, task_id: str | None) -> tuple:
        """A task id and its task. With no id: a random task; a task with a fault is passed over."""
        if task_id is not None:
            return task_id, tasks.task(task_id, self.cache)
        if not len(tasks):
            raise KeyError("a task: the data folder of the server has no task set")
        for _ in range(PICKS):
            with self.lock:
                picked = self.random.choice(tasks.ids)
            if picked in tasks.bad:
                continue
            try:
                return picked, tasks.task(picked, self.cache)
            except BadTask as fault:
                print(f"fjallstation server: a task has a fault and is not given: {fault}", file=sys.stderr, flush=True)
        raise BadTask(f"{PICKS} random tasks in a row have a fault. Check the data folder with: fjallstation check --fardkost <folder>")

    def sample(self, task_id: str | None = None, address: str = "") -> dict:
        """A task file for one new task instance."""
        for again in (False, True):
            tasks, looks = self.tasks, self.looks
            try:
                task_id, task = self.pick(tasks, task_id)
                break
            except (KeyError, BadTask):
                raise
            except Exception:                                     # mostly: a file changed after the last look at the data folder
                if again or self.fardkost is None:
                    raise
                time.sleep(max(0.0, 1.0 - (time.monotonic() - self.looked)))      # a look was done a moment ago: wait for the time of the next one
                self.refresh(after=looks)
                if self.looks == looks:
                    raise
        with self.lock:
            while len(self.tickets) >= MAX_TICKETS:
                if not self.completed:
                    raise StationFull(f"The server is busy: all {MAX_TICKETS} ticket slots are active. Retry when an episode finishes.")
                del self.tickets[self.completed.popleft()]
            ticket = secrets.token_hex(12)
            self.tickets[ticket] = {"task": task_id, "row": task, "state": "open", "at": time.time()}     # the open episode holds its task
        answer = {"ticket": ticket, "address": address, "task": task_id, "prompt": task["prompt"],
                  "model_name": task["model_name"], "image": self.image, "hidden_files": task["spec"]["hidden_files"],
                  "run": score.run_part(task["spec"])}
        if task["spec"].get("files"):
            answer["files"] = task["spec"]["files"]
        return answer

    def result(self, result: dict) -> dict:
        """Score one result file. One result for each ticket; the same result again gets the same answer."""
        started = time.perf_counter()
        ticket = str(result.get("ticket"))
        mark = hashlib.sha256(json.dumps([result.get("status"), result.get("values")], sort_keys=True, default=str).encode()).hexdigest()
        with self.lock:
            entry = self.tickets.get(ticket)
            if entry is None:
                raise KeyError(ticket)
            if result.get("image") != self.image:                 # other versions can give other values
                raise PermissionError(f"The result comes from the image {result.get('image')}. This server needs {self.image}.")
            if entry["state"] == "done" and entry["mark"] == mark:
                return entry["answer"]                            # the answer got lost on its way; the client sent the result again
            if entry["state"] != "open":
                raise PermissionError("This ticket has its result already.")
            entry["state"] = "scoring"
        task = entry["row"]
        try:
            scored = score.score(result, task["spec"], task["reference_outputs"])
            record = {"at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "ticket": ticket, "task": entry["task"],
                      "source_id": task.get("source_id"), "reward": scored["reward"], "omc_reward": scored["omc_reward"],
                      "status": scored["status"], "outputs": scored["outputs"], "image": self.image,
                      "container_seconds": result.get("seconds"), "server_milliseconds": round(1000 * (time.perf_counter() - started), 2)}
            answer = {"reward": scored["reward"], "omc_reward": scored["omc_reward"], "status": scored["status"],
                      "task": entry["task"], "image": self.image}
            with self.lock:
                with (self.data / "rewards.jsonl").open("a", encoding="utf-8") as f:
                    f.write(json.dumps(record, ensure_ascii=False) + "\n")
                entry.update(state="done", mark=mark, answer=answer)
                entry.pop("row", None)                            # the task is needed no more
                self.completed.append(ticket)
        except Exception:
            with self.lock:
                entry["state"] = "open"                           # a fault of the server does not use up the ticket
            raise
        return answer


def handler(station: Station):
    class Handler(BaseHTTPRequestHandler):
        def answer(self, code: int, body: dict) -> None:
            data = json.dumps(body, ensure_ascii=False).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            path, _, query = self.path.partition("?")
            if path == "/v1/health":
                return self.answer(200, {"status": "ok", "tasks": len(station.tasks), "image": station.image,
                                         **{name: rows.total for name, rows in station.rows.items()},
                                         "data_version": station.versions(), **({"faults": dict(station.faults)} if station.faults else {}),
                                         **({"bad_tasks": len(station.tasks.bad)} if station.tasks.bad else {})})
            name = path.removeprefix("/v1/")
            if name not in station.rows:
                return self.answer(404, {"error": "not found"})
            try:
                wanted = parse_qs(query, strict_parsing=bool(query))
                start, count = int(wanted.get("start", ["0"])[0]), int(wanted.get("count", [str(MAX_ROWS)])[0])
            except ValueError:
                start = count = -1
            if start < 0 or count < 1:
                return self.answer(400, {"error": "start must be a row number from 0, and count a number of rows from 1."})
            for again in (False, True):
                rows, looks = station.rows[name], station.looks
                try:
                    data = rows.lines(start, min(count, MAX_ROWS), station.cache)     # an empty answer is the end
                    break
                except Exception as fault:                        # mostly: a file changed after the last look at the data folder
                    try:
                        if not again and station.fardkost is not None:
                            station.refresh(after=looks)
                        if again or station.looks == looks:       # no new look at the folder: the same read gives the same fault
                            raise fault
                    except Exception:
                        return self.answer(503, {"error": f"The server could not read these rows ({type(fault).__name__}: {fault}). "
                                                          "If the data changes at this moment, ask again."})
            self.send_response(200)
            self.send_header("Content-Type", "application/x-ndjson")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("X-Total-Rows", str(rows.total))
            self.send_header("X-Data-Version", rows.version)
            self.end_headers()
            self.wfile.write(data)

        def do_POST(self):
            try:
                length = int(self.headers.get("Content-Length") or 0)
            except ValueError:
                length = -1
            if length < 0:
                return self.answer(400, {"error": "The request has no valid length."})
            if length > MAX_BODY_BYTES:
                return self.answer(413, {"error": "The request is too large."})
            try:
                body = json.loads(self.rfile.read(length) or b"{}")
            except (ValueError, json.JSONDecodeError):
                return self.answer(400, {"error": "The request body is not JSON."})
            if not isinstance(body, dict):
                return self.answer(400, {"error": "The request body is not a JSON object."})
            try:
                if self.path == "/v1/tasks/sample":
                    address = f"http://{self.headers.get('Host') or '%s:%s' % self.server.server_address[:2]}/v1/results"
                    return self.answer(200, station.sample(body.get("task"), address))
                if self.path == "/v1/results":
                    return self.answer(200, station.result(body))
            except KeyError as e:
                return self.answer(404, {"error": f"Not known: {e.args[0]}"})
            except PermissionError as e:
                return self.answer(409, {"error": str(e)})
            except StationFull as e:
                return self.answer(503, {"error": str(e)})
            except BadTask as e:
                return self.answer(500, {"error": str(e)})
            except Exception as e:                                # no reward and no record for a fault of the server
                what = "give a task" if self.path == "/v1/tasks/sample" else "score the result"
                return self.answer(500, {"error": f"The server could not {what}: {e}"})
            self.answer(404, {"error": "not found"})

        def log_message(self, *args):                             # the reward record is the log
            pass

    return Handler


def serve(station: Station, host: str = "127.0.0.1", port: int = 8040) -> ThreadingHTTPServer:
    return ThreadingHTTPServer((host, port), handler(station))


def state(station: Station) -> str:
    return f"{station.rows['corpus'].total} texts, {station.rows['instruct'].total} chats, {len(station.tasks)} tasks"


def watch(station: Station, seconds: float, stop: threading.Event | None = None) -> None:
    """Look at the data folder again each `seconds`, until `stop` is set."""
    stop = stop or threading.Event()
    while not stop.wait(seconds):
        try:
            if station.refresh():
                print(f"fjallstation server: the data changed: {state(station)}", flush=True)
        except Exception as fault:                                # the server goes on with the data that it has
            print(f"fjallstation server: the look at the data folder failed: {type(fault).__name__}: {fault}", file=sys.stderr, flush=True)


def check(fardkost: Path) -> tuple:
    """Read and check every task of a data folder, as the server does when it gives a task.

    Returns one line with the numbers of the folder, and a list with the faults. The texts and chats are counted
    from the ends of their files; their rows are not read.
    """
    fardkost, faults, counts, sets, tasks, places = Path(fardkost), [], {}, 0, 0, {}
    for name in ROWS:
        try:
            counts[name] = Rows(fardkost / name, name, look(fardkost / name) or ()).total
        except Exception as fault:
            counts[name] = 0
            faults.append(f"{name}: {type(fault).__name__}: {fault}")
    for set_name, parts in task_look(fardkost) or ():
        sets += 1
        for part, _, _ in parts:
            path = str(fardkost / "env" / set_name / part)
            try:
                file = pq.ParquetFile(path)
                for group in range(file.num_row_groups):          # one row group at a time
                    for row in file.read_row_group(group).to_pylist():
                        tasks += 1
                        try:
                            task_id = prepare(row, path)["id"]
                            if task_id in places:
                                raise BadTask(f"Task {task_id!r} in {path}: the same id is in {places[task_id]}")
                            places[task_id] = path
                        except BadTask as fault:
                            faults.append(str(fault))
            except Exception as fault:
                faults.append(f"{path}: {type(fault).__name__}: {fault}")
    return f"{counts['corpus']:,} texts, {counts['instruct']:,} chats, {tasks:,} tasks in {sets} task sets", faults


def main(argv: list | None = None) -> None:
    parser = argparse.ArgumentParser(prog="fjallstation server", description=__doc__.split("\n")[0])
    parser.add_argument("--fardkost", type=Path, default=Path("fardkost"), help="the folder with the data: corpus/, instruct/ and env/ (default: ./fardkost)")
    parser.add_argument("--data", type=Path, default=Path("rewards"), help="folder for the reward record (default: ./rewards)")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8040)
    parser.add_argument("--image", default=IMAGE, help="the image version that the clients must use")
    parser.add_argument("--seed", type=int, help="fixes the order of the sampled tasks")
    parser.add_argument("--reload-seconds", type=float, default=RELOAD_SECONDS,
                        help=f"the time between two looks at the data folder for new data (default: {RELOAD_SECONDS}; 0: the server reads the folder at its start only)")
    parser.add_argument("--cache-mb", type=float, default=CACHE_MB,
                        help=f"memory for the texts and chats that were read last, in megabytes (default: {CACHE_MB})")
    args = parser.parse_args(argv)
    station = Station({}, args.data, args.image, args.seed, fardkost=args.fardkost, cache_mb=args.cache_mb)
    if not len(station.tasks) and not any(rows.total for rows in station.rows.values()):
        raise FileNotFoundError(f"No data in {args.fardkost}. The server needs corpus/, instruct/ or env/ sets (see docs/data.md).")
    server = serve(station, args.host, args.port)
    stop = threading.Event()
    if args.reload_seconds > 0:
        threading.Thread(target=watch, args=(station, args.reload_seconds, stop), daemon=True).start()
    print(f"fjallstation server: {state(station)}, image {station.image}, http://{args.host}:{args.port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        stop.set()


if __name__ == "__main__":
    main()
