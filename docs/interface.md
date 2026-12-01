# The interface of the server

This document states what a Fjällstation server does at its HTTP interface. A program in another language can use it in place of the Python client. A server in another language must follow it, so that every client works with every server.

The server reads one Färdkost folder ([the data folder](https://github.com/zengpz/fjallstation/blob/main/docs/data.md)). All bodies are UTF-8. The server has no accounts and no encryption.

| Request | Answer |
|---|---|
| `GET /v1/health` | the state of the server |
| `GET /v1/corpus?start=<row>&count=<rows>` | rows of text |
| `GET /v1/instruct?start=<row>&count=<rows>` | chats |
| `POST /v1/tasks/sample` | a task file for one new task instance |
| `POST /v1/results` | the reward for one result file |

An answer with an error has a JSON body `{"error": "<text>"}`. A path that the server does not know gets the code 404.

## Health

`GET /v1/health` answers `{"status": "ok", "tasks": <count>, "image": "<image tag>", "corpus": <rows>, "instruct": <rows>, "data_version": {"corpus": "<version>", "instruct": "<version>", "tasks": "<version>"}}`. The three numbers are the tasks, the rows of text and the chats that the server has.

- A version is a short text that names one state of the data. It changes when the server takes new, changed or removed files into use.
- `"faults": {"<part>": "<text>"}` is in the answer only when the server could not read a changed part of the data. The server then goes on with that part as it was.
- `"bad_tasks": <count>` is in the answer only when the server found tasks that are not right. It finds such a task when a client asks for it, and it does not give it.

## Text and chats

`GET /v1/corpus` and `GET /v1/instruct` send rows that are ready to train on.

- The body has one row on each line. A row is one JSON object, and a line ends with a line feed. The content type is `application/x-ndjson`.
- A row of text has `id`, `text` and `source`. A chat has `id` and `messages`, a list of `{"role", "content"}` items. Other columns of the data folder are not sent.
- Text is sent as it is, not as escape codes for letters that are not ASCII.
- The rows have a fixed order: the sets of the folder by name, the part files of a set by name, the rows as they are in a file. Row numbers start at 0.
- `start` is the first row of the answer (default 0). `count` is the number of rows (default 1000; a larger value counts as 1000). An answer has fewer rows only at the end of the data.
- An empty body means that no row is left. The header `X-Total-Rows` gives the number of rows of the server.
- The header `X-Data-Version` gives the version of the data that the rows are from. The row numbers are fixed for one version. When the version changes between two requests of one read, a row can come twice or be missed.
- Code 503: the server could not read the rows at this moment, mostly because a file changes. Ask again after a second.
- `start` below 0, `count` below 1, or a value that is not a whole number: code 400.

A client reads all rows with requests for `start = 0, 1000, 2000, ...` until an answer is empty. Several workers can read different ranges at the same time.

## A task

`POST /v1/tasks/sample` with the body `{}` gives a random task; with `{"task": "<task id>"}` it gives that task. The answer is the task file:

| Field | Content |
|---|---|
| `ticket` | the name of this task instance; the server makes a new one for each request |
| `address` | where the result goes: the address of `/v1/results` as the client reached the server |
| `task` | the task id |
| `prompt` | the task text for the agent |
| `model_name` | the name that the submitted Modelica model must have |
| `image` | the tag of the task image that must try the model |
| `hidden_files` | library files that the start command removes from the container |
| `run` | the settings that the submit command needs: `msl`, `libraries`, `eval`, `hidden_classes`, `forbidden` |
| `files` | for a task with data files: `{"<file name>": "<text>"}` |

- A task id that the server does not have, and a request for a random task when the folder has no task set: code 404.
- A request for the id of a task that is not right: code 500, with the reason. A request for a random task does not get such a task.
- The server holds at most 200,000 tickets, open and completed. When it needs space it removes the oldest completed ticket. When every ticket is open or in scoring, a request for a task gets the code 503.
- A request body that is not a JSON object: code 400. A body above 50 MB: code 413.

## A result and its reward

`POST /v1/results` takes the result file that the submit command of the task image prints: `ticket`, `image`, `status`, `omc_reward`, `values` and `seconds` (the client can leave `address` and `task` in it). The answer is `{"reward", "omc_reward", "status", "task", "image"}`.

- `omc_reward` of the answer comes from the `status` of the result alone: 0 for `no model`, `uses the source example` and `did not load`; 0.1 for `check failed`; 0.2 for `simulation failed`, `simulation stopped early` and `time limit`; 0.3 for `simulated`. The server does not trust the `omc_reward` of the result file.
- `reward` of the answer is the scorer part: 1.0 when the status is `simulated` and every required output is at or below its limit, else 0. [The verifiable reward](https://github.com/zengpz/fjallstation/blob/main/docs/scoring.md) states the rule: the error of an output is its NRMSE against the reference values at the fixed time steps, a time step with no reference value is not compared, and the limit is 0.01 or the value of the task.
- `status` of the answer is `correct`, `outputs differ`, `output missing` or `result not valid` for a simulated result, and the status of the result for the others. A status that is not in the list above gives `result not valid` with both rewards 0.
- One result for each ticket. The same result again (the same status and values) gets the same answer again. Another result for a ticket that has its answer: code 409.
- A ticket that the server does not know: code 404. A result with another `image` than the server names: code 409.
- When the scoring fails for a fault of the server: code 500, and the ticket stays open.

## The record of the rewards

The server writes one line for each reward to the file `rewards.jsonl` in its data folder: the time, the ticket, the task, the two rewards, the status, the error of each output, the image, the seconds of the container and the milliseconds of the scoring. The record is not a part of the answer. A server can write the lines in small batches; then a crash can lose the lines of the last moment, and a normal stop writes them all.
