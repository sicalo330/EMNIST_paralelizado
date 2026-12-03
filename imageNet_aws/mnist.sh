#!/usr/bin/env bash
# Automates the distributed ImageNet workflow on AWS (CPU master + GPU workers).
#
#   ./mnist.sh up <N>      Start everything with N workers: instances, Terraform,
#                          code sync, dependencies, GPU/NVMe/MLflow checks and workers.
#   ./mnist.sh prepare     Build the chunked dataset in S3, once (DATASET_SOURCE=url|s3://|path;
#                          default: Tiny ImageNet). Runs on the master, never on the laptop.
#   ./mnist.sh tunnel      Open the MLflow UI tunnel (http://localhost:5000).
#   ./mnist.sh train [R]   Run the master for R rounds (default 10).
#   ./mnist.sh logs [I]    Follow the log of worker I (default 1).
#   ./mnist.sh status      Show instance states and IPs.
#   ./mnist.sh down        Stop workers, close the tunnel and stop all instances.
#
# Optional hyperparameters for train: LEARNING_RATE, BATCH_SIZE, LOCAL_EPOCHS, LR_SCHEDULE,
# HIDDEN_UNITS, IMAGE_SIZE, WEIGHT_DECAY, AUGMENT. DATASET_PREFIX selects a dataset inside the bucket
# (default "dataset"); PREPARE_ARGS adds options to prepare (e.g. "--resize 144").
set -euo pipefail

REGION="us-east-2"
KEY="${KEY:-$HOME/.ssh/mnist_aws}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TF_DIR="$SCRIPT_DIR/terraform"
APP_DIR="$SCRIPT_DIR/app"
SSH_OPTS=(-i "$KEY" -o StrictHostKeyChecking=accept-new -o ConnectTimeout=10
          -o BatchMode=yes -o LogLevel=ERROR -o ServerAliveInterval=30)
DEFAULT_DATASET_SOURCE="http://cs231n.stanford.edu/tiny-imagenet-200.zip"
export AWS_PAGER=""

log()  { printf '\n\033[1;34m==> %s\033[0m\n' "$*"; }
ok()   { printf '    \033[32m✔ %s\033[0m\n' "$*"; }
warn() { printf '    \033[33m! %s\033[0m\n' "$*"; }
die()  { printf '\n\033[1;31m✘ %s\033[0m\n' "$*" >&2; exit 1; }

rssh() { local ip=$1; shift; ssh "${SSH_OPTS[@]}" "ubuntu@$ip" "$@"; }

# Run "$fn <ip>" for every ip in parallel; report and fail if any of them fails.
parallel() {
  local fn=$1; shift
  local pids=() ips=() failed=0 i
  for ip in "$@"; do "$fn" "$ip" & pids+=($!); ips+=("$ip"); done
  for i in "${!pids[@]}"; do
    if ! wait "${pids[$i]}"; then printf '    \033[31m✘ %s\033[0m\n' "${ips[$i]}"; failed=1; fi
  done
  return "$failed"
}

instance_ids() {
  aws ec2 describe-instances --region "$REGION" \
    --filters "Name=tag:Name,Values=mnist-*" "Name=instance-state-name,Values=$1" \
    --query "Reservations[].Instances[].InstanceId" --output text
}

# Read every IP from Terraform and check that no node is missing.
load_outputs() {
  pushd "$TF_DIR" >/dev/null
  MASTER=$(terraform output -json public_ips | jq -r '."mnist-master" // empty')
  WORKERS_PUB=$(terraform output -json worker_public_ips | jq -r 'join(" ")')
  WORKER_HOSTS=$(terraform output -raw worker_hosts)
  MLFLOW_PUB=$(terraform output -raw mlflow_public_ip)
  MLFLOW_URI=$(terraform output -raw mlflow_tracking_uri)
  DATASET_URI=$(terraform output -raw dataset_uri)
  # Several datasets can live in the same bucket under different prefixes.
  [[ -n "${DATASET_PREFIX:-}" ]] && DATASET_URI="${DATASET_URI%/*}/$DATASET_PREFIX"
  WORKER_TYPE=$(terraform output -raw worker_instance_type)
  popd >/dev/null
  read -ra WORKERS <<<"$WORKERS_PUB"
  local expected
  expected=$(tr ',' '\n' <<<"$WORKER_HOSTS" | grep -c .)
  [[ -n "$MASTER" && -n "$MLFLOW_PUB" && "${#WORKERS[@]}" -eq "$expected" ]] ||
    die "Faltan IP públicas (¿hay instancias apagadas?). Corre: $0 up <N>"
}

wait_ssh() {
  local ip=$1 i
  for i in $(seq 30); do rssh "$ip" true 2>/dev/null && return 0; sleep 5; done
  echo "    sin SSH: $ip"; return 1
}

# Retries because a worker may reboot once while installing a missing NVIDIA driver.
wait_boot() {
  local ip=$1 i
  for i in $(seq 60); do
    rssh "$ip" "cloud-init status --wait >/dev/null 2>&1; command -v pip3 >/dev/null" 2>/dev/null && return 0
    sleep 10
  done
  echo "    sin arranque completo: $ip"; return 1
}

sync_node() {
  local ip=$1
  scp "${SSH_OPTS[@]}" -q -r "$APP_DIR" "ubuntu@$ip:~/" &&
    # python3 -m pip: on the DLAMI, pip3 belongs to Python 3.11 while python3 is 3.10.
    rssh "$ip" "python3 -m pip install -q -r app/requirements.txt >/tmp/pip.log 2>&1 || { tail -n 20 /tmp/pip.log; exit 1; }"
}

# Workers on a GPU type must see CUDA from torch and have the local NVMe mounted.
# The DLAMI puts its own CUDA (/usr/local/cuda-*) in LD_LIBRARY_PATH. PyTorch
# ships its own cuDNN, and mixing both fails on the first convolution with
# CUDNN_STATUS_SUBLIBRARY_VERSION_MISMATCH, so Python always runs without it.
PY="env -u LD_LIBRARY_PATH python3"

# A real convolution on the GPU: torch.cuda.is_available() alone does not catch
# library mismatches.
check_gpu_worker() {
  rssh "$1" "$PY -c 'import torch; c = torch.nn.Conv2d(3, 8, 3).cuda(); c(torch.randn(2, 3, 64, 64, device=\"cuda\"))' 2>/tmp/gpucheck.log &&
    mountpoint -q /mnt/nvme" ||
    { echo "    $1: falla la convolución en GPU o falta /mnt/nvme (ver /tmp/gpucheck.log, nvidia-smi, systemctl status mount-nvme)"; return 1; }
}

is_gpu_type() { [[ "$WORKER_TYPE" =~ ^(g|p)[0-9] ]]; }

LOCAL_HASH=""
check_code() {
  [[ "$(rssh "$1" 'cd app && sha256sum *.py requirements.txt')" == "$LOCAL_HASH" ]]
}

# Restart a worker in the background (so a fresh copy of the code is loaded)
# and wait until it listens. Its shard is downloaded from S3 in the first round.
start_worker() {
  local ip=$1
  # Two separate calls: if the start command were in the same remote shell,
  # pkill would match that shell's own command line and kill it.
  stop_worker "$ip"
  sleep 1
  # Only the last simple command may go to the background: with "a && b &" the
  # whole list runs in a subshell that keeps the SSH channel open and hangs.
  rssh "$ip" "cd app; export DATASET_URI=$DATASET_URI; nohup $PY worker.py > worker.log 2>&1 < /dev/null &"
  rssh "$ip" 'for i in $(seq 300); do
      grep -q Escuchando app/worker.log 2>/dev/null && exit 0
      pgrep -f "[w]orker.py" >/dev/null || { tail -n 20 app/worker.log; exit 1; }
      sleep 2
    done; exit 1'
}

stop_worker() { rssh "$1" "pkill -f '[w]orker.py' || true" 2>/dev/null || true; }

cmd_up() {
  local n=${1:-}
  [[ "$n" =~ ^[1-9][0-9]*$ ]] || die "Uso: $0 up <número de workers>   (ej: $0 up 4)"

  log "1/8 Encendiendo instancias apagadas"
  local ids
  ids=$(instance_ids stopped)
  if [[ -n "$ids" ]]; then
    # shellcheck disable=SC2086
    aws ec2 start-instances --region "$REGION" --instance-ids $ids >/dev/null
    # shellcheck disable=SC2086
    aws ec2 wait instance-running --region "$REGION" --instance-ids $ids
    ok "Encendidas: $ids"
  else
    ok "No había instancias apagadas"
  fi

  log "2/8 Terraform con $n workers"
  pushd "$TF_DIR" >/dev/null
  terraform plan -input=false -var "worker_count=$n" -out=tfplan.out >/dev/null
  local destroy
  destroy=$(terraform show -json tfplan.out |
    jq '[.resource_changes[]? | select(.change.actions | index("delete"))] | length')
  if (( destroy > 0 )) && [[ "${ALLOW_DESTROY:-}" != "1" ]]; then
    terraform show -no-color tfplan.out | grep -E "will be destroyed|must be replaced" || true
    rm -f tfplan.out
    die "El plan destruiría $destroy recurso(s). Si es intencional (bajar workers): ALLOW_DESTROY=1 $0 up $n"
  fi
  terraform apply -input=false tfplan.out >/dev/null
  rm -f tfplan.out
  terraform apply -refresh-only -auto-approve -input=false -var "worker_count=$n" >/dev/null
  popd >/dev/null
  load_outputs
  ok "master=$MASTER  mlflow=$MLFLOW_PUB"
  ok "workers (${#WORKERS[@]}): $WORKERS_PUB"

  log "3/8 Esperando SSH y el arranque de las máquinas"
  parallel wait_ssh "$MASTER" "$MLFLOW_PUB" "${WORKERS[@]}" || die "Alguna máquina no responde por SSH"
  parallel wait_boot "$MASTER" "${WORKERS[@]}" || die "Alguna máquina no terminó su arranque (pip3 no disponible)"
  ok "Todas responden"

  log "4/8 Copiando código e instalando dependencias (master + workers)"
  parallel sync_node "$MASTER" "${WORKERS[@]}" || die "Falló la copia o la instalación en alguna máquina"
  ok "Código y dependencias al día"

  log "5/8 Verificando que todas tengan el mismo código que tu PC"
  LOCAL_HASH=$(cd "$APP_DIR" && sha256sum *.py requirements.txt)
  parallel check_code "$MASTER" "${WORKERS[@]}" || die "Código distinto en alguna máquina"
  ok "Código idéntico en las $(( ${#WORKERS[@]} + 1 )) máquinas"

  log "6/8 Verificando GPU y disco NVMe local de los workers ($WORKER_TYPE)"
  if is_gpu_type; then
    parallel check_gpu_worker "${WORKERS[@]}" || die "Algún worker no tiene CUDA o /mnt/nvme"
    ok "Convolución en GPU OK y /mnt/nvme montado en los ${#WORKERS[@]} workers"
  else
    warn "$WORKER_TYPE no es un tipo GPU: los workers entrenarán en CPU"
  fi

  log "7/8 Verificando MLflow"
  rssh "$MLFLOW_PUB" 'for i in $(seq 36); do curl -sf localhost:5000/health >/dev/null && exit 0; sleep 5; done; exit 1' ||
    die "MLflow no responde. Revisa: ssh -i $KEY ubuntu@$MLFLOW_PUB 'sudo journalctl -u mlflow -n 30'"
  ok "MLflow responde"

  log "8/8 Arrancando ${#WORKERS[@]} workers"
  parallel start_worker "${WORKERS[@]}" || die "Algún worker no arrancó (ver el log arriba)"
  ok "Todos los workers escuchan en el puerto 5001"

  log "Listo. Siguientes pasos:"
  echo "    Solo la primera vez: $0 prepare   (sube el dataset a $DATASET_URI)"
  echo "    Terminal A:  $0 tunnel      (y abre http://localhost:5000)"
  echo "    Terminal B:  $0 train 10"
}

cmd_train() {
  local rounds=${1:-${ROUNDS:-10}}
  load_outputs
  local ip missing=0
  for ip in "${WORKERS[@]}"; do
    rssh "$ip" "ss -ltn | grep -q ':5001\b'" || { warn "worker $ip no está escuchando"; missing=1; }
  done
  (( missing == 0 )) || die "Hay workers caídos. Corre: $0 up ${#WORKERS[@]}"

  local env="MLFLOW_TRACKING_URI=$MLFLOW_URI ROUNDS=$rounds WORKER_HOSTS=$WORKER_HOSTS DATASET_URI=$DATASET_URI"
  local var
  for var in LEARNING_RATE BATCH_SIZE LOCAL_EPOCHS LR_SCHEDULE HIDDEN_UNITS IMAGE_SIZE WEIGHT_DECAY AUGMENT; do
    [[ -n "${!var:-}" ]] && env+=" $var=${!var}"
  done
  log "Entrenando con ${#WORKERS[@]} workers, $rounds rondas"
  ssh -t "${SSH_OPTS[@]}" "ubuntu@$MASTER" "cd app && $env $PY master.py"
}

cmd_prepare() {
  load_outputs
  local source=${DATASET_SOURCE:-$DEFAULT_DATASET_SOURCE}
  log "Preparando el dataset en $DATASET_URI desde $source (en el master)"
  # Kaggle answers 404 to anonymous downloads from cloud IPs, but not from the
  # laptop. Resolve only the redirect here (nothing is downloaded locally) and
  # give the master the temporary signed storage URL instead.
  if [[ "$source" == https://www.kaggle.com/api/* ]]; then
    local signed
    signed=$(curl -s -o /dev/null --max-time 30 -w '%{redirect_url}' "$source")
    [[ "$signed" == https://* ]] ||
      die "Kaggle no devolvió el enlace de descarga para $source (¿el dataset existe y es público?)"
    source=$signed
    ok "Enlace firmado temporal de Kaggle obtenido (el master descarga directo desde ahí)"
  fi
  ssh -t "${SSH_OPTS[@]}" "ubuntu@$MASTER" \
    "cd app && $PY prepare_dataset.py --source '$source' --dest '$DATASET_URI' ${PREPARE_ARGS:-}"
}

cmd_tunnel() {
  load_outputs
  pkill -f '[5]000:localhost:5000' || true
  log "Túnel abierto -> http://localhost:5000 (vista Model training). Ctrl+C para cerrarlo."
  ssh "${SSH_OPTS[@]}" -N -L 5000:localhost:5000 "ubuntu@$MLFLOW_PUB"
}

cmd_logs() {
  local idx=${1:-1}
  load_outputs
  local ip=${WORKERS[$((idx - 1))]:-}
  [[ -n "$ip" ]] || die "No existe el worker $idx (hay ${#WORKERS[@]})"
  log "Log del worker $idx ($ip). Ctrl+C para salir."
  ssh -t "${SSH_OPTS[@]}" "ubuntu@$ip" "tail -n 20 -f app/worker.log"
}

cmd_status() {
  aws ec2 describe-instances --region "$REGION" --filters "Name=tag:Name,Values=mnist-*" \
    --query "sort_by(Reservations[].Instances[], &Tags[?Key=='Name']|[0].Value)[].[Tags[?Key=='Name']|[0].Value,State.Name,PublicIpAddress,PrivateIpAddress]" \
    --output table
}

cmd_down() {
  log "Deteniendo workers y túnel"
  local ips
  ips=$(cd "$TF_DIR" && terraform output -json worker_public_ips 2>/dev/null | jq -r 'join(" ")' || true)
  if [[ -n "${ips// /}" ]]; then
    # shellcheck disable=SC2086
    parallel stop_worker $ips || true
  fi
  pkill -f '[5]000:localhost:5000' || true
  ok "Hecho"

  log "Apagando instancias"
  local ids
  ids=$(instance_ids running)
  if [[ -n "$ids" ]]; then
    # shellcheck disable=SC2086
    aws ec2 stop-instances --region "$REGION" --instance-ids $ids >/dev/null
    # shellcheck disable=SC2086
    aws ec2 wait instance-stopped --region "$REGION" --instance-ids $ids
    ok "Todo apagado"
  else
    ok "No había instancias encendidas"
  fi
}

case "${1:-}" in
  up)     shift; cmd_up "$@" ;;
  train)  shift; cmd_train "$@" ;;
  prepare) cmd_prepare ;;
  tunnel) cmd_tunnel ;;
  logs)   shift; cmd_logs "$@" ;;
  status) cmd_status ;;
  down)   cmd_down ;;
  *)      sed -n '2,16p' "$0" | sed 's/^# \{0,1\}//'; exit 1 ;;
esac
