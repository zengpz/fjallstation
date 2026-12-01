"""The server keeps an index of the tasks. It reads and checks a task when a client asks for it."""

import json
import threading
import urllib.error
import urllib.request

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from fjallstation import example
from fjallstation import server as app
from fjallstation.__main__ import main

SPEC = {"msl": "4.1.0", "libraries": [], "hidden_files": [],
        "eval": {"start_time": 0, "stop_time": 2, "interval": 1, "tolerance": 1e-6, "outputs": ["T"]}}


def row(task_id, reference=(20, 21, 22)):
    return {"id": task_id, "prompt": f"Build the room {task_id}.", "model_name": "Room", "spec": json.dumps(SPEC),
            "reference_outputs": json.dumps({"time": [0, 1, 2], "T": list(reference)})}


def write(folder, rows, part=0, groups=None):
    folder.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(rows), folder / f"part-{part:05d}.parquet", row_group_size=groups)


def result(task, values):
    return {"ticket": task["ticket"], "image": task["image"], "status": "simulated", "values": {"T": values}, "seconds": 1.0}


@pytest.fixture
def made(monkeypatch):
    """The ids of the tasks that the server makes ready, in the order of the work."""
    seen, prepare = [], app.prepare
    monkeypatch.setattr(app, "prepare", lambda one, where: seen.append(one["id"]) or prepare(one, where))
    return seen


def test_the_start_reads_the_ids_only_and_a_request_reads_its_row_group(tmp_path, made):
    write(tmp_path / "env/tasks-a", [row(f"a-{i}") for i in range(4)], groups=1)          # one task in each row group
    write(tmp_path / "env/tasks-b", [row(f"b-{i}") for i in range(3)])                    # three tasks in one row group
    station = app.Station({}, tmp_path / "rewards", fardkost=tmp_path, seed=0)
    assert made == [] and len(station.tasks) == 7 and sorted(station.tasks) == ["a-0", "a-1", "a-2", "a-3", "b-0", "b-1", "b-2"]
    assert "a-2" in station.tasks and "no-such" not in station.tasks and station.cache.used == 0
    assert station.sample("a-2")["prompt"] == "Build the room a-2." and made == ["a-2"]   # only this task is read
    assert station.sample("a-2")["task"] == "a-2" and made == ["a-2"]                      # again: from the cache
    assert station.sample("b-1")["task"] == "b-1" and made == ["a-2", "b-0", "b-1", "b-2"]         # a row group is read as a whole
    assert station.sample("b-2")["task"] == "b-2" and len(made) == 4 and len(station.cache.items) == 4
    with pytest.raises(KeyError):
        station.sample("no-such")
    given = [station.sample()["task"] for _ in range(40)]
    assert set(given) == set(station.tasks) and sorted(made) == sorted(station.tasks)      # each task was read one time


def test_an_open_episode_holds_its_task_and_a_done_episode_does_not(tmp_path, made):
    write(tmp_path / "env/tasks-a", [row(f"a-{i}") for i in range(3)], groups=1)
    station = app.Station({}, tmp_path / "rewards", fardkost=tmp_path, cache_mb=0)          # no cache: each request reads the file
    task = station.sample("a-1")
    assert station.sample("a-1")["task"] == "a-1" and made == ["a-1", "a-1"] and station.cache.used == 0
    assert "row" in station.tickets[task["ticket"]]
    answer = station.result(result(task, [20, 21, 22]))
    assert answer["reward"] == 1.0 and made == ["a-1", "a-1"]                              # the result needs no new read
    assert "row" not in station.tickets[task["ticket"]] and station.result(result(task, [20, 21, 22])) == answer


def test_a_task_with_a_fault_is_found_at_its_first_use_and_is_not_given(tmp_path, capsys):
    write(tmp_path / "env/tasks-a", [row("good-1"), row("bad", reference=(5, 5, 5)), row("good-2")], groups=1)
    station = app.Station({}, tmp_path / "rewards", fardkost=tmp_path, seed=1)              # the start does not read the tasks
    httpd = app.serve(station, port=0)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{httpd.server_address[1]}"

    def sample(body):
        request = urllib.request.Request(url + "/v1/tasks/sample", json.dumps(body).encode(), {"Content-Type": "application/json"})
        return json.load(urllib.request.urlopen(request))

    try:
        assert "bad_tasks" not in json.load(urllib.request.urlopen(url + "/v1/health"))
        assert {sample({})["task"] for _ in range(40)} == {"good-1", "good-2"}             # a random choice passes over the task
        assert capsys.readouterr().err.count("a task has a fault and is not given: Task 'bad'") == 1
        health = json.load(urllib.request.urlopen(url + "/v1/health"))
        assert health["tasks"] == 3 and health["bad_tasks"] == 1
        with pytest.raises(urllib.error.HTTPError) as fault:                                # by its id: a clear error
            sample({"task": "bad"})
        assert fault.value.code == 500 and "Task 'bad'" in fault.value.read().decode() and station.tickets and all(t["task"] != "bad" for t in station.tickets.values())
        with pytest.raises(urllib.error.HTTPError) as fault:
            sample({"task": "no-such"})
        assert fault.value.code == 404
    finally:
        httpd.shutdown()
    write(tmp_path / "all-bad/env/tasks-a", [row(f"bad-{i}", reference=(5, 5, 5)) for i in range(3)])
    with pytest.raises(app.BadTask, match="random tasks in a row have a fault"):
        app.Station({}, tmp_path / "rewards", fardkost=tmp_path / "all-bad").sample()


def test_the_ids_are_checked_at_the_start(tmp_path):
    write(tmp_path / "one/env/tasks-a", [row("same")])
    write(tmp_path / "one/env/tasks-b", [row("same")])
    with pytest.raises(ValueError, match="'same' is in the data two times"):
        app.Station({}, tmp_path / "rewards", fardkost=tmp_path / "one")
    write(tmp_path / "two/env/tasks-a", [{**row("x"), "id": None}])
    with pytest.raises(ValueError, match="has no id"):
        app.Station({}, tmp_path / "rewards", fardkost=tmp_path / "two")


def test_a_task_file_that_changed_after_the_last_look_is_found_by_the_request(tmp_path, monkeypatch):
    write(tmp_path / "env/tasks-a", [row("a-0"), row("a-1")])
    station, waits = app.Station({}, tmp_path / "rewards", fardkost=tmp_path), []
    monkeypatch.setattr(app.time, "sleep", lambda seconds: waits.append(seconds) or setattr(station, "looked", station.looked - seconds))
    write(tmp_path / "env/tasks-a", [row("new-0"), row("new-1"), row("new-2")])             # no look since this change
    assert station.sample()["task"].startswith("new-") and len(station.tasks) == 3          # the request made the server look again
    assert len(waits) == 1 and 0 < waits[0] <= 1.0                                          # after a wait: the last look was a moment ago
    with pytest.raises(KeyError):
        station.sample("a-0")


def test_the_check_command_reads_and_checks_every_task(tmp_path, capsys):
    folder = example.make(tmp_path / "fardkost")
    with pytest.raises(SystemExit) as end:
        main(["check", "--fardkost", str(folder)])
    assert end.value.code == 0 and capsys.readouterr().out == "fjallstation check: 5 texts, 5 chats, 5 tasks in 1 task sets\n  all tasks are in order\n"
    write(folder / "env/tasks-more", [row("fine"), row("constant", reference=(5, 5, 5)), {**row("no-settings"), "spec": None}, row("example-heated-room")])
    line, faults = app.check(folder)
    assert line == "5 texts, 5 chats, 9 tasks in 2 task sets" and len(faults) == 3
    assert "Task 'constant'" in faults[0] and "are constant" in faults[0] and "Task 'no-settings'" in faults[1]
    assert "Task 'example-heated-room'" in faults[2] and "the same id is in" in faults[2]
    with pytest.raises(SystemExit) as end:
        main(["check", "--fardkost", str(folder)])
    out = capsys.readouterr().out
    assert end.value.code == 1 and out.count("  fault: ") == 3 and out.endswith("  3 faults\n")
