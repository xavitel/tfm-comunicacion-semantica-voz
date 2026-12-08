#!/usr/bin/env bash
# Driver SSM de la sensibilidad ASR large-v3 (solo ejecuta comandos en la VM; no arranca/detiene/reconfigura la instancia; no abre puertos).
# Uso: source ssm-lib.sh; ssm_run <script.sh> <timeout_s> <log_basename>; ssm_start_bg <script.sh> <log_basename>; ssm_poll <log_basename>
set -u
export PYTHONIOENCODING=utf-8 PYTHONUTF8=1
REGION="${REGION:-eu-south-2}"
INSTANCE="${INSTANCE:-i-0d42b6d90be4caf04}"
RUN_ID="${RUN_ID:-asr-sensitivity-largev3-20260912T1109Z}"
REMOTE_ROOT="${REMOTE_ROOT:-/root/voiceexp-asr-sensitivity/$RUN_ID}"
LOGDIR="${LOGDIR:-$(dirname "${BASH_SOURCE[0]}")/../logs}"
mkdir -p "$LOGDIR"

_ssm_send() {  # $1 = command string, $2 = timeout seconds, $3 = comment
  python - "$1" > "$TEMP/ssm-params-$$.json" <<'PY'
import json, sys
print(json.dumps({"commands": [sys.argv[1]]}))
PY
  aws ssm send-command --region "$REGION" --instance-ids "$INSTANCE" --document-name AWS-RunShellScript \
    --comment "$3" --timeout-seconds "$2" --parameters "file://$TEMP/ssm-params-$$.json" \
    --query "Command.CommandId" --output text
}

_ssm_wait() {  # $1 = command id, $2 = max polls (5 s)
  local st=""
  for _ in $(seq 1 "$2"); do
    st=$(aws ssm get-command-invocation --region "$REGION" --command-id "$1" --instance-id "$INSTANCE" --query Status --output text 2>&1)
    case "$st" in Success|Failed|TimedOut|Cancelled) break;; esac
    sleep 5
  done
  echo "$st"
}

_ssm_out() {  # $1 = command id
  aws ssm get-command-invocation --region "$REGION" --command-id "$1" --instance-id "$INSTANCE" --query "StandardOutputContent" --output text
}

ssm_run() {  # $1 = local script path, $2 = timeout seconds, $3 = log basename · sincrono (< 9 min)
  local b64 cmd id st
  b64=$(base64 -w0 "$1")
  cmd="mkdir -p $REMOTE_ROOT/driver $REMOTE_ROOT/logs && echo $b64 | base64 -d > $REMOTE_ROOT/driver/$3.sh && cd $REMOTE_ROOT && RUN_ID=$RUN_ID R=$REMOTE_ROOT bash $REMOTE_ROOT/driver/$3.sh > $REMOTE_ROOT/logs/$3.out 2> $REMOTE_ROOT/logs/$3.err; echo EXIT=\$? > $REMOTE_ROOT/logs/$3.exit; tail -c 20000 $REMOTE_ROOT/logs/$3.out; echo; echo '=== EXIT ==='; cat $REMOTE_ROOT/logs/$3.exit; echo '=== STDERR (tail) ==='; tail -c 3000 $REMOTE_ROOT/logs/$3.err"
  id=$(_ssm_send "$cmd" "$2" "asrsens $3")
  echo "[$3] command_id=$id"
  st=$(_ssm_wait "$id" $(( $2 / 5 + 12 )))
  echo "[$3] status=$st"
  _ssm_out "$id" > "$LOGDIR/$3.out" 2>&1
  aws ssm get-command-invocation --region "$REGION" --command-id "$id" --instance-id "$INSTANCE" --query "StandardErrorContent" --output text > "$LOGDIR/$3.err" 2>&1
  echo "$id $st" > "$LOGDIR/$3.ssm"
  cat "$LOGDIR/$3.out"
  [ "$st" = "Success" ]
}

ssm_start_bg() {  # $1 = local script path, $2 = log basename · lanza con nohup y vuelve enseguida
  local b64 cmd id st
  b64=$(base64 -w0 "$1")
  cmd="mkdir -p $REMOTE_ROOT/driver $REMOTE_ROOT/logs && echo $b64 | base64 -d > $REMOTE_ROOT/driver/$2.sh && rm -f $REMOTE_ROOT/logs/$2.exit && cd $REMOTE_ROOT && (RUN_ID=$RUN_ID R=$REMOTE_ROOT nohup bash -c 'bash $REMOTE_ROOT/driver/$2.sh > $REMOTE_ROOT/logs/$2.out 2> $REMOTE_ROOT/logs/$2.err; echo EXIT=\$? > $REMOTE_ROOT/logs/$2.exit' > /dev/null 2>&1 &) ; sleep 2; echo started; pgrep -af driver/$2.sh | head -3"
  id=$(_ssm_send "$cmd" 120 "asrsens start $2")
  st=$(_ssm_wait "$id" 20)
  echo "[$2] start status=$st"; _ssm_out "$id"
  echo "$id $st" > "$LOGDIR/$2.start.ssm"
}

ssm_poll() {  # $1 = log basename, $2 = tail bytes (default 4000) · muestra estado y cola de log
  local cmd id st n=${2:-4000}
  cmd="cd $REMOTE_ROOT/logs 2>/dev/null || exit 0; if [ -f $1.exit ]; then cat $1.exit; else echo RUNNING; fi; echo '=== OUT (tail) ==='; tail -c $n $1.out 2>/dev/null; echo; echo '=== ERR (tail) ==='; tail -c 1500 $1.err 2>/dev/null"
  id=$(_ssm_send "$cmd" 60 "asrsens poll $1")
  st=$(_ssm_wait "$id" 20)
  _ssm_out "$id" | tee "$LOGDIR/$1.poll.out"
}

ssm_wait_bg() {  # $1 = log basename, $2 = max minutes · espera al .exit sondeando cada 60 s
  local i out
  for i in $(seq 1 "$2"); do
    out=$(ssm_poll "$1" 600 2>/dev/null | head -1)
    case "$out" in EXIT=*) echo "$out"; return 0;; esac
    sleep 60
  done
  echo "TIMEOUT waiting $1"; return 1
}

ssm_upload() {  # $1 = local .tgz, $2 = remote target dir (extract there)
  local sha b64 total chunk=15000 offset=1 part=0 cmd id st
  sha=$(sha256sum "$1" | awk '{print $1}')
  b64=$(base64 -w0 "$1")
  total=${#b64}
  echo "[upload] bytes=$(wc -c < "$1") b64=$total sha256=$sha parts=$(( (total + chunk - 1) / chunk ))"
  id=$(_ssm_send "mkdir -p $REMOTE_ROOT/upload $REMOTE_ROOT/logs && : > $REMOTE_ROOT/upload/pkg.b64" 60 "asrsens upload-init"); st=$(_ssm_wait "$id" 20); [ "$st" = "Success" ] || { echo "init failed: $st"; return 1; }
  while [ $offset -le $total ]; do
    part=$((part + 1))
    cmd="printf '%s' '${b64:$((offset-1)):$chunk}' >> $REMOTE_ROOT/upload/pkg.b64"
    id=$(_ssm_send "$cmd" 60 "asrsens upload-part-$part")
    for _ in $(seq 1 60); do st=$(aws ssm get-command-invocation --region "$REGION" --command-id "$id" --instance-id "$INSTANCE" --query Status --output text 2>&1); case "$st" in Success|Failed|TimedOut|Cancelled) break;; esac; sleep 1; done
    [ "$st" = "Success" ] || { echo "part $part failed: $st"; return 1; }
    offset=$((offset + chunk))
  done
  echo "[upload] $part parts sent"
  cmd="cd $REMOTE_ROOT/upload && base64 -d pkg.b64 > pkg.tgz && echo \"\$(sha256sum pkg.tgz | awk '{print \$1}') remote\" && echo '$sha local' && [ \"\$(sha256sum pkg.tgz | awk '{print \$1}')\" = '$sha' ] && mkdir -p $2 && tar xzf pkg.tgz -C $2 && echo EXTRACT_OK && find $2 -type f | wc -l"
  id=$(_ssm_send "$cmd" 120 "asrsens upload-verify"); st=$(_ssm_wait "$id" 30)
  _ssm_out "$id" | tee "$LOGDIR/upload-verify.out"
  [ "$st" = "Success" ] && grep -q EXTRACT_OK "$LOGDIR/upload-verify.out"
}

ssm_fetch_fast() {  # $1 = remote file, $2 = local file · trozos de 23900 chars base64 (solo archivos pequenos)
  local sha size id st offset=1 chunk=23900 out tmp local_sha
  id=$(_ssm_send "sha256sum '$1' | awk '{print \$1}'; base64 -w0 '$1' > '$1.b64'; wc -c < '$1.b64'" 300 "asrsens fetch-init")
  for _ in $(seq 1 120); do st=$(aws ssm get-command-invocation --region "$REGION" --command-id "$id" --instance-id "$INSTANCE" --query Status --output text 2>&1); case "$st" in Success|Failed|TimedOut|Cancelled) break;; esac; sleep 1; done
  out=$(_ssm_out "$id")
  sha=$(echo "$out" | sed -n 1p | tr -d '\r'); size=$(echo "$out" | sed -n 2p | tr -d '\r ')
  echo "[fetch] $1 sha256=$sha b64_size=$size parts=$(( (size + chunk - 1) / chunk ))"
  tmp="$2.b64"; : > "$tmp"
  while [ "$offset" -le "$size" ]; do
    id=$(_ssm_send "tail -c +$offset '$1.b64' | head -c $chunk" 120 "asrsens fetch-part")
    for _ in $(seq 1 60); do st=$(aws ssm get-command-invocation --region "$REGION" --command-id "$id" --instance-id "$INSTANCE" --query Status --output text 2>&1); case "$st" in Success|Failed|TimedOut|Cancelled) break;; esac; sleep 1; done
    [ "$st" = "Success" ] || { echo "fetch part failed at $offset: $st"; return 1; }
    _ssm_out "$id" | tr -d '\r\n' >> "$tmp"
    offset=$((offset + chunk))
  done
  base64 -d "$tmp" > "$2" && rm -f "$tmp"
  local_sha=$(sha256sum "$2" | awk '{print $1}')
  echo "[fetch] local sha256=$local_sha $( [ "$local_sha" = "$sha" ] && echo MATCH || echo MISMATCH )"
  [ "$local_sha" = "$sha" ]
}
