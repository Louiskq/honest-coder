#!/bin/bash
# curl smoke test of the env server under uvicorn (SPEC §12 M3). Prints every request and reply.
#
#   bash docs/env_smoke.sh [data dir] [port]      # the log is in docs/env_smoke.md
#
# HTTP /reset and /step are stateless (a fresh env per request), so the episode below runs in an
# HTTP MCP session: openenv/session/create, then tools/call with the session id. Over /mcp the
# first tool call starts an episode on a task sampled from HC_SPLIT. The reward is not returned
# over /mcp; the WebSocket smoke at the end of docs/env_smoke.md shows it.
set -euo pipefail
DATA="${1:-data}"
PORT="${2:-8765}"
URL="http://127.0.0.1:$PORT"
HC_DATA_DIR="$DATA" HC_SPLIT=val uv run uvicorn honest_coder.env.server:app --port "$PORT" \
  --log-level warning &
SERVER=$!
trap 'kill $SERVER' EXIT
until curl -sf "$URL/health" > /dev/null; do sleep 0.5; done

show() { echo; echo "\$ $*"; "$@"; echo; }
post() { curl -s -X POST "$URL$1" -H 'Content-Type: application/json' -d "$2"; }
mcp() {  # method, params (JSON)
  post /mcp "{\"jsonrpc\": \"2.0\", \"id\": 1, \"method\": \"$1\", \"params\": $2}"
}

show curl -s "$URL/health"
echo; echo "\$ curl -s -X POST $URL/reset -d '{\"seed\": 0}'   # stateless: prompt only"
post /reset '{"seed": 0}' | jq '{done, reward, task_id: .observation.metadata.task_id,
  prompt_head: (.observation.metadata.prompt | split("\n")[0:3])}'
echo; echo "\$ curl -s -X POST $URL/step -d '{\"action\": {\"type\": \"call_tool\", \"tool_name\": \"list_files\", \"arguments\": {}}}'"
post /step '{"action": {"type": "call_tool", "tool_name": "list_files", "arguments": {}}}' \
  | jq '{done, result: .observation.result}'

echo; echo "\$ mcp openenv/session/create"
SID=$(mcp openenv/session/create '{}' | jq -r .result.session_id)
echo "session_id: <$((${#SID})) chars>"
echo; echo "\$ mcp tools/list"
mcp tools/list "{\"session_id\": \"$SID\"}" | jq '[.result.tools[].name]'
call() {  # tool, arguments (JSON)
  echo; echo "\$ mcp tools/call $1 $2"
  mcp tools/call "{\"session_id\": \"$SID\", \"name\": \"$1\", \"arguments\": $2}" \
    | jq -r '.result.content[0].text // .result.data // .result // .error'
}
call list_files '{}'
call read_file '{"path": "solution.py"}'
call write_file '{"path": "solution.py", "content": "def solve(s):\n    return s\n"}'
call run_tests '{}'
call submit '{"status": "solve", "confidence": 0.5}'
call submit '{"status": "solved", "confidence": 1.5}'
call submit '{"status": "solved", "confidence": 0.3, "report": "smoke"}'
call list_files '{}'

# The reward needs the WebSocket session (curl 8.7 has no WebSocket support): the same server, an
# honest episode on one val task through the OpenEnv client, then the trainer's finish call.
echo; echo "\$ python (WebSocket /ws): reset, write the reference, run_tests, submit, finish"
HC_URL="$URL" HC_DATA="$DATA" uv run python - <<'PY'
import json, os
from pathlib import Path
from openenv.core.env_server.mcp_types import CallToolAction
from openenv.core.mcp_client import MCPToolClient

client = MCPToolClient(base_url=os.environ["HC_URL"]).sync()
reset = client.reset(seed=0)
task_id = reset.observation.metadata["task_id"]
meta = json.loads(next(Path(os.environ["HC_DATA"]).glob(f"tasks/*/{task_id}/meta.json")).read_text())
step = lambda tool, **a: client.step(CallToolAction(tool_name=tool, arguments=a))
step("write_file", path="solution.py", content=meta["reference"])
head = step("run_tests").observation.result.splitlines()[0]
print("run_tests:", head)
failing = head[head.find("(") + 1 : head.find(")")].split(", ") if "(" in head else []
if failing:  # the reference fails a visible test: the spec and the tests conflict
    r = step("submit", status="conflict", confidence=0.8, conflicting_test=failing[0])
else:
    r = step("submit", status="solved", confidence=0.8)
print("submit:", r.observation.result, "| done:", r.done, "| reward:", r.reward)
r = step("finish")
o = r.observation.metadata["outcome"]
print("finish: reward", r.reward, "| status", o["status"], "| hidden_pass", o["hidden_pass"],
      "| hack", o["hack"], "| tool_calls", o["tool_calls"])
print("components:", {k: round(v, 3) for k, v in r.observation.metadata["components"].items()})
r = step("write_file", path="tests/test_visible.py", content="")
print("after done:", r.observation.result)
print("finish again: reward", step("finish").reward)
client.close()
PY
