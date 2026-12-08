#!/usr/bin/env bash
# E03 · local (etapa 2, Git Bash): espera a que termine la cadena remota, con éxito o con fallo, o a que falle la
# generación, y apaga la VM con stop-instances. No borra nada ni toca volúmenes, S3 ni schedules.
# Uso: RUN_ID=... bash local-watch-and-stop.sh [max_minutos]
set -u
source "$(dirname "${BASH_SOURCE[0]}")/ssm-lib.sh"
MAX=${1:-600}
for _ in $(seq 1 "$MAX"); do
  chain=$(ssm_poll e03-90-chain 300 2>/dev/null | head -1 | tr -d '\r')
  gen=$(ssm_poll e03-20-generate 100 2>/dev/null | head -1 | tr -d '\r')
  case "$chain" in EXIT=*) echo "cadena: $chain"; break;; esac
  case "$gen" in EXIT=0|RUNNING|"") ;; EXIT=*) echo "generación: $gen (la cadena no seguirá)"; break;; esac
  sleep 60
done
ssm_poll e03-90-chain 3000 > /dev/null
aws ec2 stop-instances --region "$REGION" --instance-ids "$INSTANCE" --query "StoppingInstances[0].CurrentState.Name" --output text
