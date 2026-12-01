import json
import threading
import urllib.error
import urllib.request

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import fjallstation
from fjallstation import server as app


def write(folder, rows):
    folder.mkdir(parents=True)
    pq.write_table(pa.Table.from_pylist(rows), folder / "part-00000.parquet")


@pytest.fixture
def serve(tmp_path):
    """Start a server on a data folder with no tasks. The fixture gives a function that returns the address."""
    started = []

    def start(folder):
        httpd = app.serve(app.Station({}, tmp_path / "rewards", fardkost=folder), port=0)
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        started.append(httpd)
        return f"http://127.0.0.1:{httpd.server_address[1]}"

    yield start
    for httpd in started:
        httpd.shutdown()


def test_corpus_and_instruct_get_every_set_of_the_data_folder_from_the_server(tmp_path, serve, monkeypatch):
    write(tmp_path / "corpus/a", [{"id": "1", "text": "A heat pump moves heat.", "source": "example"}])
    write(tmp_path / "corpus/b", [{"id": "2", "text": "A room loses heat.", "source": "example"}])
    write(tmp_path / "instruct/chats", [{"id": "c1", "messages": [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello"}]}])
    url = serve(tmp_path)
    assert [doc["text"] for doc in fjallstation.Corpus(url)] == ["A heat pump moves heat.", "A room loses heat."]      # the sets in the order of their names
    monkeypatch.setenv("FJALLSTATION_SERVER", url)                                                                     # the same rule as for Env()
    chats = fjallstation.Instruct()
    assert len(chats) == 1 and chats[0]["messages"][1] == {"role": "assistant", "content": "Hello"}
    assert list(fjallstation.Corpus())[0] == {"id": "1", "text": "A heat pump moves heat.", "source": "example"}


def test_the_server_sends_the_rows_as_lines_of_json_in_batches(tmp_path, serve):
    write(tmp_path / "corpus/lessons", [{"id": str(i), "text": f"Värme {i}\nline two", "source": "example", "more": i} for i in range(2500)])
    url = serve(tmp_path)

    def get(query):
        with urllib.request.urlopen(f"{url}/v1/corpus{query}") as response:
            return response.read().splitlines(), response.headers

    lines, headers = get("")
    assert len(lines) == app.MAX_ROWS and headers["X-Total-Rows"] == "2500" and headers["Content-Type"] == "application/x-ndjson"
    assert json.loads(lines[1]) == {"id": "1", "text": "Värme 1\nline two", "source": "example"}        # one row on one line; only the columns of the format
    assert "Värme".encode() in lines[1]                                                                 # text as it is, not as escape codes
    assert [json.loads(line)["id"] for line in get("?start=2400&count=1000")[0]] == [str(i) for i in range(2400, 2500)]
    assert len(get("?start=10&count=3")[0]) == 3 and get("?start=2500")[0] == []                        # an empty answer is the end
    for query in ("?start=-1", "?count=0", "?start=x"):
        with pytest.raises(urllib.error.HTTPError) as fault:
            get(query)
        assert fault.value.code == 400
    health = json.load(urllib.request.urlopen(url + "/v1/health"))
    assert headers["X-Data-Version"] == health.pop("data_version")["corpus"]                            # the state of the data that the rows are from
    assert health == {"status": "ok", "tasks": 0, "image": app.IMAGE, "corpus": 2500, "instruct": 0}
    assert [int(doc["id"]) for doc in fjallstation.Corpus(url)] == list(range(2500))                    # all batches, in order


def test_no_data_no_task_and_no_server_give_clear_errors(tmp_path, serve):
    url = serve(tmp_path)                                                    # a server with an empty data folder
    with pytest.raises(LookupError, match="no corpus data"):
        fjallstation.Corpus(url)
    with pytest.raises(LookupError, match="no instruct data"):
        fjallstation.Instruct(url)
    with pytest.raises(RuntimeError, match="no task set"):
        fjallstation.Env(url).reset()
    with pytest.raises(ConnectionError, match="fjallstation server"):
        fjallstation.Instruct("http://127.0.0.1:9")
    with pytest.raises(FileNotFoundError, match="corpus/, instruct/ or env/"):
        app.main(["--fardkost", str(tmp_path)])
