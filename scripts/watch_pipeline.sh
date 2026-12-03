#!/usr/bin/env bash
# Follow the pipeline Job to a terminal state and snapshot progress.
set -uo pipefail
KC="$1"; NS="${2:-tt}"; JOB="${3:-tt-pipeline-v1}"; MAX="${4:-10800}"
start=$(date +%s)
while true; do
  now=$(date +%s)
  phase=$(kubectl --kubeconfig "$KC" -n "$NS" get pod -l job-name="$JOB" \
            -o jsonpath='{.items[0].status.phase}' 2>/dev/null)
  echo "[$(date -u +%T)] $(( now - start ))s phase=${phase:-unknown}"
  case "$phase" in
    Succeeded|Failed) break ;;
  esac
  if (( now - start >= MAX )); then echo "WATCH TIMEOUT"; exit 2; fi
  sleep 60
done
kubectl --kubeconfig "$KC" -n "$NS" logs -l job-name="$JOB" --tail=400 2>&1 | tail -120
