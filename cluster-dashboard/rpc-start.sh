#!/bin/sh
set -eu

rpc_binary="${RPC_BINARY:-}"
rpc_bind="${RPC_BIND:-0.0.0.0}"
rpc_port="${RPC_PORT:-50053}"
rpc_devices="${RPC_DEVICE_CSV:-CPU}"

if [ -z "$rpc_binary" ] || [ "$rpc_binary" = "/opt/compute-kombinat/bin/ggml-rpc-server" ]; then
    for candidate in \
        /opt/compute-kombinat/application/cluster-dashboard/runtime/ggml-rpc-server-b13501 \
        /opt/compute-kombinat/application/cluster-dashboard/runtime/ggml-rpc-server \
        /opt/compute-kombinat/bin/ggml-rpc-server; do
        if [ -x "$candidate" ]; then
            rpc_binary="$candidate"
            break
        fi
    done
fi

if [ ! -x "$rpc_binary" ]; then
    echo "RPC binary is missing or not executable: $rpc_binary" >&2
    exit 1
fi

rpc_dir=$(dirname "$rpc_binary")
export LD_LIBRARY_PATH="$rpc_dir:/opt/compute-kombinat/bin:${LD_LIBRARY_PATH:-}"
exec "$rpc_binary" -H "$rpc_bind" -p "$rpc_port" -t "${RPC_THREADS:-4}" -c -d "$rpc_devices" \
    >>/var/lib/compute-kombinat/rpc-start.log 2>&1
