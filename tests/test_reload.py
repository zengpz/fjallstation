"""The server reads from the files only what a request asks for, and it takes changed data into use while it runs."""

import json
import os
import shutil
import threading
import time
import urllib.error
import urllib.request

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import fjallstation
from fjallstation import data, example
from fjallstation import server as app


def write(folder, rows, part=0, groups=None):
    folder.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(rows), folder / f"part-{part:05d}.parquet", row_group_size=groups)


def texts(first, count):
    return [{"id": str(i), "text": f"text {i}", "source": "example"} for i in range(first, first + count)]


@pytest.fixture
def serve(tmp_path):
    """Start a server on a data folder. The fixture gives a function that returns the station and the address."""
    started = []

    def start(folder, **options):
        station = app.Station({}, tmp_path / "rewards", fardkost=folder, **options)
        httpd = app.serve(station, port=0)
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        started.append(httpd)
        return station, f"http://127.0.0.1:{httpd.server_address[1]}"

    yield start
    for httpd in started:
        httpd.shutdown()


def get(url, query=""):
    with urllib.request.urlopen(f"{url}/v1/corpus{query}") as response:
        return [json.loads(line)["id"] for line in response.read().splitlines()], response.headers


def health(url):
    return json.load(urllib.request.urlopen(url + "/v1/health"))


@pytest.fixture
def reads(monkeypatch):
    """The row groups that the server reads from the files, as (file name, row group)."""
    seen, group_lines = [], app.Rows.group_lines

    def counted(self, path, group, rows):
        seen.append((os.path.basename(os.path.dirname(path)) + "/" + os.path.basename(path), group))
        return group_lines(self, path, group, rows)

    monkeypatch.setattr(app.Rows, "group_lines", counted)
    return seen


def test_a_request_reads_only_its_row_groups_from_the_files(tmp_path, serve, reads):
    write(tmp_path / "corpus/a", texts(0, 250), part=0, groups=100)              # row groups of 100, 100 and 50 rows
    write(tmp_path / "corpus/a", [], part=1)                                     # a part file with no row
    write(tmp_path / "corpus/a", texts(250, 30), part=2)
    write(tmp_path / "corpus/b", texts(280, 20))
    station, url = serve(tmp_path)
    assert reads == [] and station.rows["corpus"].total == 300                   # the start reads the ends of the files only
    assert get(url, "?start=120&count=30")[0] == [str(i) for i in range(120, 150)] and reads == [("a/part-00000.parquet", 1)]
    assert get(url, "?start=150&count=10")[0] == [str(i) for i in range(150, 160)] and len(reads) == 1      # from the cache
    assert get(url, "?start=190&count=100")[0] == [str(i) for i in range(190, 290)]                         # over row groups, files and sets
    assert reads[1:] == [("a/part-00000.parquet", 2), ("a/part-00002.parquet", 0), ("b/part-00000.parquet", 0)]
    assert get(url, "?start=295")[0] == [str(i) for i in range(295, 300)] and get(url, "?start=300")[0] == [] and len(reads) == 4
    assert [int(doc["id"]) for doc in fjallstation.Corpus(url)] == list(range(300))


def test_the_cache_has_a_fixed_size(tmp_path, serve, reads):
    write(tmp_path / "corpus/a", [{"id": str(i), "text": "x" * 1000, "source": "example"} for i in range(300)], groups=100)
    station, url = serve(tmp_path, cache_mb=0.25)                                # room for two row groups of about 0.1 MB
    for start in (0, 100, 200, 0, 200):
        get(url, f"?start={start}&count=1")
    assert [group for _, group in reads] == [0, 1, 2, 0] and 0 < station.cache.used <= 250_000 and len(station.cache.items) == 2
    none, url = serve(tmp_path, cache_mb=0)                                      # no cache: each request reads the file
    assert get(url, "?start=5&count=2")[0] == ["5", "6"] and get(url, "?start=5&count=2")[0] == ["5", "6"]
    assert len(reads) == 6 and none.cache.used == 0


def test_new_changed_and_removed_sets_come_into_use_while_the_server_runs(tmp_path, serve, monkeypatch):
    write(tmp_path / "corpus/a", texts(0, 3))
    station, url = serve(tmp_path)
    first = health(url)
    assert first["corpus"] == 3 and get(url)[1]["X-Data-Version"] == first["data_version"]["corpus"]
    opened, read_metadata = [], pq.read_metadata
    monkeypatch.setattr(app.pq, "read_metadata", lambda path: opened.append(os.path.basename(os.path.dirname(path))) or read_metadata(path))
    assert station.refresh() is False and health(url) == first and opened == []          # nothing changed: no file is opened
    write(tmp_path / "corpus/b", texts(3, 2))
    write(tmp_path / "corpus/c.new", texts(90, 5))                                       # a set that is being written is not a set
    write(tmp_path / "instruct/chats", [{"id": "c1", "messages": [{"role": "user", "content": "Hi"}]}])
    assert station.refresh() is True and opened == ["b", "chats"]                        # only the new files are opened
    second = health(url)
    assert (second["corpus"], second["instruct"]) == (5, 1) and get(url)[0] == ["0", "1", "2", "3", "4"]
    assert second["data_version"]["corpus"] != first["data_version"]["corpus"] and second["data_version"]["tasks"] == first["data_version"]["tasks"]
    time.sleep(0.01)
    write(tmp_path / "corpus/a", texts(10, 4))                                           # a part file with other rows in the place of the old one
    assert station.refresh() is True and get(url)[0] == ["10", "11", "12", "13", "3", "4"]
    monkeypatch.setattr(app.time, "sleep", lambda seconds: None)                         # the wait before a set counts as removed
    shutil.rmtree(tmp_path / "corpus/a")
    assert station.refresh() is True and get(url)[0] == ["3", "4"] and health(url)["corpus"] == 2


def test_a_file_that_changed_after_the_last_look_is_found_by_the_request(tmp_path, serve):
    write(tmp_path / "corpus/a", texts(0, 3))
    station, url = serve(tmp_path)
    time.sleep(0.01)
    write(tmp_path / "corpus/a", texts(20, 5))                                           # no look since this change
    with pytest.raises(urllib.error.HTTPError) as fault:                                 # the last look was a moment ago: the client must ask again
        get(url)
    assert fault.value.code == 503 and "ask again" in fault.value.read().decode()
    station.looked -= 5
    assert get(url)[0] == ["20", "21", "22", "23", "24"] and station.rows["corpus"].total == 5      # the request made the server look again


def test_data_that_cannot_be_read_does_not_replace_the_data_in_use(tmp_path, serve, monkeypatch, capsys):
    monkeypatch.setattr(app.time, "sleep", lambda seconds: None)
    write(tmp_path / "corpus/a", texts(0, 3))
    station, url = serve(tmp_path)
    (tmp_path / "corpus/b").mkdir()
    (tmp_path / "corpus/b/part-00000.parquet").write_bytes(b"half of a file")            # for example a file that is being copied
    assert station.refresh() is False and get(url)[0] == ["0", "1", "2"]
    assert "corpus" in health(url)["faults"] and "stay as they were" in capsys.readouterr().err
    assert station.refresh() is False and capsys.readouterr().err == ""                  # the same look again: no new try and no new line
    write(tmp_path / "corpus/b", texts(3, 1))
    assert station.refresh() is True and get(url)[0] == ["0", "1", "2", "3"] and "faults" not in health(url)
    os.rename(tmp_path / "corpus", tmp_path / "away")                                    # for example a disk that is not there
    assert station.refresh() is False and health(url)["corpus"] == 4 and "is gone" in health(url)["faults"]["corpus"]
    os.rename(tmp_path / "away", tmp_path / "corpus")
    assert station.refresh() is True and get(url)[0] == ["0", "1", "2", "3"] and "faults" not in health(url)
    with pytest.raises(Exception):                                                       # at the start, such data stops the server
        (tmp_path / "bad/corpus/x").mkdir(parents=True)
        (tmp_path / "bad/corpus/x/part-00000.parquet").write_bytes(b"not a parquet file")
        app.Station({}, tmp_path / "rewards", fardkost=tmp_path / "bad")


def test_task_sets_change_while_the_server_runs_and_an_open_episode_keeps_its_task(tmp_path, monkeypatch):
    monkeypatch.setattr(app.time, "sleep", lambda seconds: None)
    folder = example.make(tmp_path / "fardkost")
    station = app.Station({}, tmp_path / "rewards", fardkost=folder, seed=0)
    assert len(station.tasks) == 5 and station.refresh() is False
    task = station.sample("example-heated-room")
    row = pq.read_table(folder / "env/tasks-example/part-00000.parquet").to_pylist()[0]
    more = folder / "env/tasks-more"
    more.mkdir()
    pq.write_table(pa.Table.from_pylist([{**row, "id": "one-more-room"}]), more / "part-00000.parquet")
    before, opened, ids_in = station.versions()["tasks"], [], app.Tasks.ids_in
    monkeypatch.setattr(app.Tasks, "ids_in", staticmethod(lambda path: opened.append(os.path.basename(os.path.dirname(path))) or ids_in(path)))
    assert station.refresh() is True and len(station.tasks) == 6 and station.versions()["tasks"] != before
    assert opened == ["tasks-more"] and station.sample("one-more-room")["task"] == "one-more-room"          # the set that did not change is not opened again
    pq.write_table(pa.Table.from_pylist([{**row, "id": "example-heated-room"}]), more / "part-00001.parquet")       # an id that another set has
    assert station.refresh() is False and len(station.tasks) == 6 and "is in the data two times" in station.faults["tasks"]
    os.remove(more / "part-00001.parquet")
    shutil.rmtree(folder / "env/tasks-example")
    assert station.refresh() is True and sorted(station.tasks) == ["one-more-room"] and station.faults == {}
    answer = station.result({"ticket": task["ticket"], "image": task["image"], "status": "check failed", "omc_reward": 0.1, "values": {}, "seconds": 1.0})
    assert answer["task"] == "example-heated-room" and answer["omc_reward"] == 0.1                           # the task of the episode is not in the data now


def test_the_server_looks_at_the_folder_at_a_fixed_interval(tmp_path, capsys):
    write(tmp_path / "corpus/a", texts(0, 3))
    station, stop = app.Station({}, tmp_path / "rewards", fardkost=tmp_path), threading.Event()
    watcher = threading.Thread(target=app.watch, args=(station, 0.02, stop), daemon=True)
    watcher.start()
    write(tmp_path / "corpus/b", texts(3, 2))
    limit = time.monotonic() + 10
    while station.rows["corpus"].total != 5 and time.monotonic() < limit:
        time.sleep(0.02)
    stop.set()
    watcher.join(5)
    assert station.rows["corpus"].total == 5 and not watcher.is_alive()
    assert "the data changed: 5 texts, 0 chats, 0 tasks" in capsys.readouterr().out


def test_a_read_goes_on_with_a_warning_when_the_data_changes(tmp_path, serve, monkeypatch):
    monkeypatch.setattr(data, "BATCH", 2)
    write(tmp_path / "corpus/a", texts(0, 5))
    station, url = serve(tmp_path)
    read = data.rows("corpus", url)
    assert [next(read)["id"] for _ in range(2)] == ["0", "1"]
    write(tmp_path / "corpus/b", texts(5, 2))
    station.refresh()
    with pytest.warns(UserWarning, match="changed during this read"):
        assert [row["id"] for row in read] == ["2", "3", "4", "5", "6"]


def test_the_client_asks_again_when_the_server_cannot_read_the_rows_at_that_moment(tmp_path, serve, monkeypatch):
    write(tmp_path / "corpus/a", texts(0, 3))
    station, url = serve(tmp_path)
    faults, lines, waits = [OSError("the file is away")] * 3, app.Rows.lines, []

    def at_times(self, start, count, cache):
        if faults:
            raise faults.pop()
        return lines(self, start, count, cache)

    monkeypatch.setattr(app.Rows, "lines", at_times)
    monkeypatch.setattr(data.time, "sleep", waits.append)
    assert [row["id"] for row in data.rows("corpus", url)] == ["0", "1", "2"] and waits == [1.0, 1.0, 1.0]
    faults.extend([OSError("the file is away")] * 10)
    with pytest.raises(RuntimeError, match="503.*could not read these rows.*the file is away"):
        list(data.rows("corpus", url))
