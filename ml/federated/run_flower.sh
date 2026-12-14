#!/usr/bin/env bash
# Real multi-process federated run on one machine.   bash federated/run_flower.sh [clients=4] [rounds=10] [data=data/processed]
set -e
CLIENTS=${1:-4}; ROUNDS=${2:-10}; DATA=${3:-data/processed}
cd "$(dirname "$0")/.."
python -m federated.flower_server --data "$DATA" --rounds "$ROUNDS" --clients "$CLIENTS" &
SERVER=$!
sleep 5
for i in $(seq 0 $((CLIENTS - 1))); do
  python -m federated.flower_client --cid "$i" --clients "$CLIENTS" --data "$DATA" &
done
wait $SERVER
kill 0 2>/dev/null || true
