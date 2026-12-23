#!/usr/bin/env bash
# Where NemoChonk's time goes on this machine, on one screen. Usage: tools/profile_nemochonk.sh MODEL [bench flags]
# Uses the built target/release/rustingstrata. Close other programs that use the GPU first.
set -u
[ -f "${1:-}" ] || { sed -n '2,3s/^# //p' "$0"; exit 1; }
model=$(realpath "$1"); shift
cd "$(dirname "$0")/.." || exit 1
tmp=$(mktemp -d); mon=
trap '[ -n "$mon" ] && kill $mon 2>/dev/null; rm -rf "$tmp"' EXIT
export XDG_STATE_HOME=$tmp  # keeps your own expert profile as it is

run() {
    local name=$1; shift
    nvidia-smi dmon -s ut -d 1 > "$tmp/gpu" 2>/dev/null & mon=$!
    target/release/rustingstrata bench --model "$model" --pp 6000 --tg 128 --profile "$@" > "$tmp/log" 2>&1 || { echo "$name: failed"; tail -n 8 "$tmp/log" | cut -c1-160; }
    kill $mon 2>/dev/null; wait $mon 2>/dev/null; mon=
    echo "== $name"
    grep '^pp' "$tmp/log" | sed 's/^pp *//'
    # Averages in ms: of whole chunks of a prompt, and of single tokens.
    awk '/\[nemo-prof n=/ && /total=/ {
        n = $2; sub(/n=/, "", n); n += 0; k = n == 1 ? 1 : n >= 1024 ? 2 : 0; if (!k) next; c[k]++
        gsub(/[()]/, ""); for (i = 3; i <= NF; i++) { split($i, a, "="); s[k, a[1]] += a[2] } }
      END { for (k = 2; k >= 1; k--) if (c[k]) { printf "%s ms:", k == 1 ? "token" : "chunk"
        m = split("total prep delta attn moe_wall cpu gpu finish non_moe gpu_hits cpu_miss", f, " ")
        for (i = 1; i <= m; i++) printf " %s=%.1f", f[i], s[k, f[i]] / c[k]; print "" } }' "$tmp/log"
    awk '$1 == "0" && $2 > 5 { n++; u += $2; if ($(NF-1) > r) r = $(NF-1) } END { if (n) printf "GPU 0 busy %.0f%% of the time, PCIe up to %d MB/s\n", u / n, r }' "$tmp/gpu"
}

nvidia-smi --query-gpu=name,driver_version,memory.total,pcie.link.gen.max,pcie.link.width.current --format=csv,noheader
echo "$(lscpu | sed -n 's/^Model name: *//p' | head -n 1), $(nproc) threads"
run "automatic" --reps 2 "$@"
run "every expert on the GPU" --reps 1 --cpu-frac 0 "$@"
