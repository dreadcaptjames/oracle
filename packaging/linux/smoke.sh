#!/bin/bash
# Launch the packaged ORACLE in a virtual display: it must serve, answer, and keep running.
set -u
APP=${1:-/opt/oracle/oracle}
export ORACLE_NO_AUTO_SETUP=1 WEBKIT_DISABLE_COMPOSITING_MODE=1 LIBGL_ALWAYS_SOFTWARE=1
"$APP" --oracle-selftest && echo "self-test passed" || { echo "self-test FAILED"; exit 1; }
ORACLE_CLI=1 "$APP" --no-llm -s "derivative of x^3" | tee /tmp/cli.txt; grep -q "3·x²" /tmp/cli.txt || { echo "terminal mode FAILED"; exit 1; }
"$APP" --no-llm &
PID=$!
for i in $(seq 60); do curl -sf http://127.0.0.1:47777/api/status >/dev/null && break; sleep 1; done
curl -sf -X POST http://127.0.0.1:47777/api/ask -d '{"question":"derivative of x^3"}' | tee /tmp/answer.json; echo
grep -qF '3*x**2' /tmp/answer.json || { echo "window app did not answer"; cat ~/.local/state/oracle/oracle.log; exit 1; }
sleep 8
kill -0 $PID || { echo "ORACLE exited after starting"; cat ~/.local/state/oracle/oracle.log; exit 1; }
kill $PID
for i in $(seq 20); do kill -0 $PID 2>/dev/null || break; sleep 0.5; done
kill -0 $PID 2>/dev/null && { echo "ORACLE ignored the stop signal"; kill -9 $PID; exit 1; }
echo "smoke test passed (and it exits cleanly when asked)"
