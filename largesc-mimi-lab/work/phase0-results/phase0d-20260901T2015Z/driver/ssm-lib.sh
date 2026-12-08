#!/usr/bin/env bash
# Driver SSM de la Fase 0-D (solo lectura sobre AWS salvo la ejecución de comandos en la VM).
# No arranca, detiene ni reconfigura la instancia. No abre puertos. No usa S3.
# Uso: source ssm-lib.sh; ssm_run <script.sh> <timeout_s> <log_basename>; ssm_fetch <remote_file> <local_file>
set -u
REGION="${REGION:-eu-south-2}"
INSTANCE="${INSTANCE:-i-0d42b6d90be4caf04}"
RUN_ID="${RUN_ID:-phase0d-20260901T2015Z}"
REMOTE_ROOT="${REMOTE_ROOT:-/root/voiceexp-phase0/$RUN_ID}"
LOGDIR="${LOGDIR:-$(dirname "${BASH_SOURCE[0]}")/../logs}"
mkdir -p "$LOGDIR"

_ssm_send() {  # $1 = command string, $2 = timeout seconds, $3 = comment
  python - "$1" > "$TEMP/ssm-params.json" <<'PY'
import json, sys
print(json.dumps({"commands": [sys.argv[1]]}))
PY
  aws ssm send-command --region "$REGION" --instance-ids "$INSTANCE" --document-name AWS-RunShellScript \
    --comment "$3" --timeout-seconds "$2" --parameters "file://$TEMP/ssm-params.json" \
    --query "Command.CommandId" --output text
}

_ssm_wait() {  # $1 = command id, $2 = max polls
  local st=""
  for _ in $(seq 1 "$2"); do
    st=$(aws ssm get-command-invocation --region "$REGION" --command-id "$1" --instance-id "$INSTANCE" --query Status --output text 2>&1)
    case "$st" in Success|Failed|TimedOut|Cancelled) break;; esac
    sleep 5
  done
  echo "$st"
}

ssm_run() {  # $1 = local script path, $2 = timeout seconds, $3 = log basename
  local b64 cmd id st
  b64=$(base64 -w0 "$1")
  cmd="mkdir -p $REMOTE_ROOT/driver && echo $b64 | base64 -d > $REMOTE_ROOT/driver/$3.sh && cd $REMOTE_ROOT && RUN_ID=$RUN_ID R=$REMOTE_ROOT bash $REMOTE_ROOT/driver/$3.sh > $REMOTE_ROOT/logs/$3.out 2> $REMOTE_ROOT/logs/$3.err; echo EXIT=\$? > $REMOTE_ROOT/logs/$3.exit; tail -c 20000 $REMOTE_ROOT/logs/$3.out; echo; echo '=== EXIT ==='; cat $REMOTE_ROOT/logs/$3.exit; echo '=== STDERR (tail) ==='; tail -c 3000 $REMOTE_ROOT/logs/$3.err"
  id=$(_ssm_send "$cmd" "$2" "phase0-d $3")
  echo "[$3] command_id=$id"
  st=$(_ssm_wait "$id" $(( $2 / 5 + 12 )))
  echo "[$3] status=$st"
  aws ssm get-command-invocation --region "$REGION" --command-id "$id" --instance-id "$INSTANCE" --query "StandardOutputContent" --output text > "$LOGDIR/$3.out" 2>&1
  aws ssm get-command-invocation --region "$REGION" --command-id "$id" --instance-id "$INSTANCE" --query "StandardErrorContent" --output text > "$LOGDIR/$3.err" 2>&1
  echo "$id $st" > "$LOGDIR/$3.ssm"
  cat "$LOGDIR/$3.out"
  [ "$st" = "Success" ]
}

ssm_upload() {  # $1 = local .tgz, $2 = remote target dir (extract there)
  local sha b64 total chunk=15000 offset=1 part=0 cmd id st
  sha=$(sha256sum "$1" | awk '{print $1}')
  b64=$(base64 -w0 "$1")
  total=${#b64}
  echo "[upload] bytes=$(wc -c < "$1") b64=$total sha256=$sha"
  id=$(_ssm_send "mkdir -p $REMOTE_ROOT/upload $REMOTE_ROOT/logs && : > $REMOTE_ROOT/upload/pkg.b64" 60 "phase0-d upload-init"); st=$(_ssm_wait "$id" 20); [ "$st" = "Success" ] || { echo "init failed: $st"; return 1; }
  while [ $offset -le $total ]; do
    part=$((part + 1))
    cmd="printf '%s' '${b64:$((offset-1)):$chunk}' >> $REMOTE_ROOT/upload/pkg.b64"
    id=$(_ssm_send "$cmd" 60 "phase0-d upload-part-$part"); st=$(_ssm_wait "$id" 20)
    [ "$st" = "Success" ] || { echo "part $part failed: $st"; return 1; }
    echo "[upload] part $part ok"
    offset=$((offset + chunk))
  done
  cmd="cd $REMOTE_ROOT/upload && base64 -d pkg.b64 > pkg.tgz && echo \"\$(sha256sum pkg.tgz | awk '{print \$1}') remote\" && echo '$sha local' && [ \"\$(sha256sum pkg.tgz | awk '{print \$1}')\" = '$sha' ] && mkdir -p $2 && tar xzf pkg.tgz -C $2 && echo EXTRACT_OK && find $2 -type f | sort"
  id=$(_ssm_send "$cmd" 120 "phase0-d upload-verify"); st=$(_ssm_wait "$id" 30)
  aws ssm get-command-invocation --region "$REGION" --command-id "$id" --instance-id "$INSTANCE" --query "StandardOutputContent" --output text | tee "$LOGDIR/upload-verify.out"
  [ "$st" = "Success" ] && grep -q EXTRACT_OK "$LOGDIR/upload-verify.out"
}

ssm_fetch() {  # $1 = remote file, $2 = local file  (base64 por trozos de 20000 chars)
  local sha size id st offset=1 chunk=20000 out tmp
  id=$(_ssm_send "sha256sum '$1' | awk '{print \$1}'; base64 -w0 '$1' > '$1.b64'; wc -c < '$1.b64'" 300 "phase0-d fetch-init"); st=$(_ssm_wait "$id" 60)
  out=$(aws ssm get-command-invocation --region "$REGION" --command-id "$id" --instance-id "$INSTANCE" --query "StandardOutputContent" --output text)
  sha=$(echo "$out" | sed -n 1p | tr -d '\r'); size=$(echo "$out" | sed -n 2p | tr -d '\r ')
  echo "[fetch] $1 sha256=$sha b64_size=$size"
  tmp="$2.b64"; : > "$tmp"
  while [ "$offset" -le "$size" ]; do
    id=$(_ssm_send "tail -c +$offset '$1.b64' | head -c $chunk" 120 "phase0-d fetch-part"); st=$(_ssm_wait "$id" 30)
    [ "$st" = "Success" ] || { echo "fetch part failed at $offset: $st"; return 1; }
    aws ssm get-command-invocation --region "$REGION" --command-id "$id" --instance-id "$INSTANCE" --query "StandardOutputContent" --output text | tr -d '\r\n' >> "$tmp"
    offset=$((offset + chunk))
  done
  base64 -d "$tmp" > "$2" && rm -f "$tmp"
  local local_sha; local_sha=$(sha256sum "$2" | awk '{print $1}')
  echo "[fetch] local sha256=$local_sha $( [ "$local_sha" = "$sha" ] && echo MATCH || echo MISMATCH )"
  [ "$local_sha" = "$sha" ]
}

ssm_fetch_fast() {  # $1 = remote file, $2 = local file · trozos de 23900 chars base64 (~17,9 KB), polling 1 s
  local sha size id st offset=1 chunk=23900 out tmp local_sha
  id=$(_ssm_send "sha256sum '$1' | awk '{print \$1}'; base64 -w0 '$1' > '$1.b64'; wc -c < '$1.b64'" 300 "phase0-d fetch-init")
  for _ in $(seq 1 120); do st=$(aws ssm get-command-invocation --region "$REGION" --command-id "$id" --instance-id "$INSTANCE" --query Status --output text 2>&1); case "$st" in Success|Failed|TimedOut|Cancelled) break;; esac; sleep 1; done
  out=$(aws ssm get-command-invocation --region "$REGION" --command-id "$id" --instance-id "$INSTANCE" --query "StandardOutputContent" --output text)
  sha=$(echo "$out" | sed -n 1p | tr -d '\r'); size=$(echo "$out" | sed -n 2p | tr -d '\r ')
  echo "[fetch] $1 sha256=$sha b64_size=$size parts=$(( (size + chunk - 1) / chunk ))"
  tmp="$2.b64"; : > "$tmp"
  while [ "$offset" -le "$size" ]; do
    id=$(_ssm_send "tail -c +$offset '$1.b64' | head -c $chunk" 120 "phase0-d fetch-part")
    for _ in $(seq 1 60); do st=$(aws ssm get-command-invocation --region "$REGION" --command-id "$id" --instance-id "$INSTANCE" --query Status --output text 2>&1); case "$st" in Success|Failed|TimedOut|Cancelled) break;; esac; sleep 1; done
    [ "$st" = "Success" ] || { echo "fetch part failed at $offset: $st"; return 1; }
    aws ssm get-command-invocation --region "$REGION" --command-id "$id" --instance-id "$INSTANCE" --query "StandardOutputContent" --output text | tr -d '\r\n' >> "$tmp"
    offset=$((offset + chunk))
  done
  base64 -d "$tmp" > "$2" && rm -f "$tmp"
  local_sha=$(sha256sum "$2" | awk '{print $1}')
  echo "[fetch] local sha256=$local_sha $( [ "$local_sha" = "$sha" ] && echo MATCH || echo MISMATCH )"
  [ "$local_sha" = "$sha" ]
}
