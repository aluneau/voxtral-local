#!/usr/bin/env bash
# ./voxtral.sh start | stop | restart | status | logs       Settings are in voxtral.env.
set -euo pipefail
cd "$(dirname "$0")"
set -a; [[ -f voxtral.env ]] && source voxtral.env; set +a
CONTAINERS="$(command -v podman || command -v docker || true)"

# Runs a program in the background, and starts it again if it crashes: run NAME COMMAND...
run() {
  setsid bash -c 'while true; do "$@"; echo "=== stopped, restarting"; sleep 1; done' _ "${@:2}" >"run/$1.log" 2>&1 &
  echo $! >"run/$1.pid"
}
wait_for() { # NAME URL
  echo -n "starting $1"
  for _ in {1..180}; do
    curl -sf -o /dev/null "$2" && { echo " ok"; return; }
    echo -n .; sleep 1
  done
  echo " failed:"; tail -15 "run/$1.log"; exit 1
}

start() {
  [[ ! -f run/server.pid ]] || { echo "already started"; return; }
  [[ -d .venv && -d models/voxtral-tts ]] || { echo "run ./setup.sh first"; exit 1; }

  # Browsers only give the microphone to https pages: make a certificate for this machine's addresses.
  local names; names="DNS:localhost,DNS:$(uname -n)$(ip -o -4 addr show scope global | awk '{sub("/.*","",$4); printf ",IP:%s", $4}')"
  if [[ ! -f run/cert.pem || $(cat run/cert.names 2>/dev/null) != "$names" ]]; then
    (umask 077; openssl req -x509 -newkey ec -pkeyopt ec_paramgen_curve:prime256v1 -nodes -days 365 \
      -subj /CN=Voxtral -addext "subjectAltName=$names" -keyout run/key.pem -out run/cert.pem 2>/dev/null)
    echo "$names" >run/cert.names
  fi

  # A private search engine, reachable from this machine only.
  if [[ -n $CONTAINERS ]]; then
    "$CONTAINERS" rm -f voxtral-searxng &>/dev/null || true
    "$CONTAINERS" run -d --name voxtral-searxng -p 127.0.0.1:8889:8080 -e SEARXNG_SECRET="$(openssl rand -hex 32)" \
      -v "$PWD/config/searxng/settings.yml:/etc/searxng/settings.yml:ro,Z" docker.io/searxng/searxng:latest >/dev/null
  else echo "no podman or docker: no web search, only weather and headlines"; fi

  run server .venv/bin/python -u server.py
  wait_for server http://127.0.0.1:8090/health

  # The two other programs use the CUDA libraries that came with PyTorch.
  local cuda; cuda="$(find .venv \( -name 'libcudart.so.13*' -o -name 'libcublas.so.13*' \) -printf "$PWD/%h:")"
  local crisp=$PWD/crispasr/crispasr-linux-x86_64-cuda13 llama=$PWD/llama.cpp/llama-b13494
  run voice env LD_LIBRARY_PATH="$crisp:$cuda" "$crisp/crispasr" --server --backend voxtral-tts \
    -m models/voxtral-tts/voxtral-4b-tts-q4_k.gguf --host 127.0.0.1 --port 8091
  wait_for voice http://127.0.0.1:8091/health
  if [[ ${VOXTRAL_SMART:-0} == 1 ]]; then
    # -ngl 0: the model stays in RAM. The GPU still helps to read long texts, in batches of -ub tokens.
    run gemma env LD_LIBRARY_PATH="$llama:$cuda" "$llama/llama-server" -m models/gemma/gemma-4-26B_q4_0-it.gguf \
      -ngl 0 -ub 1024 -c 16384 -np 1 -t 8 -tb 16 --jinja --host 127.0.0.1 --port 8093
    wait_for gemma http://127.0.0.1:8093/health
  fi
  echo "ready: http://127.0.0.1:8090"
  [[ ${VOXTRAL_HOST:-127.0.0.1} == 127.0.0.1 ]] || echo "from other devices: https://$(uname -n):8443 (accept the certificate warning)"
}

stop() {
  local f
  for f in run/*.pid; do
    [[ -f $f ]] || continue
    # The whole group: the program and the loop that restarts it. Checked, in case the number was reused.
    grep -qs restarting "/proc/$(<"$f")/cmdline" && kill -- "-$(<"$f")" || true
    rm "$f"
  done
  [[ -z $CONTAINERS ]] || "$CONTAINERS" rm -f -t 2 voxtral-searxng &>/dev/null || true
  while pgrep -f "$PWD/(crispasr|llama.cpp)/" >/dev/null || curl -s -o /dev/null http://127.0.0.1:8090/health; do sleep 0.3; done
  echo "stopped"
}

case "${1:-}" in
  start) start ;;
  stop) stop ;;
  restart) stop; start ;;
  status) curl -sf http://127.0.0.1:8090/health || echo "not running"; echo; nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader ;;
  logs) tail -n 20 -f run/*.log ;;
  *) sed -n 2p "$0" ;;
esac
