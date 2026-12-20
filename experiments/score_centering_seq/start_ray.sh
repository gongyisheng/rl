#!/usr/bin/env bash
# Start the local training head before submitting a sequence score centering job.
set -eu

ray_jobs_ready() {
   curl --noproxy '*' -fs --max-time 2 http://127.0.0.1:8265/api/version | grep -q '"ray_version"'
}

ports=()
if [[ -n "${SKYPILOT_RAY_NODE_IP:-}" ]]; then
   if ray_jobs_ready; then
      exit 0
   fi
   # Keep the training head separate from SkyPilot's Ray cluster.
   ports=(--port 6379 --ray-client-server-port 10000 --dashboard-agent-listen-port 52367
          --min-worker-port 12000 --max-worker-port 19999)
fi

ray start --head --node-ip-address 127.0.0.1 --num-gpus "${GPUS_PER_NODE}" --disable-usage-stats \
   --include-dashboard=true --dashboard-port 8265 "${ports[@]}"

for ((attempt = 0; attempt < 30; attempt++)); do
   if ray_jobs_ready; then
      exit 0
   fi
   sleep 1
done
echo "Ray Jobs did not become ready at http://127.0.0.1:8265. Check /tmp/ray/session_latest/logs/dashboard.log." >&2
exit 1
