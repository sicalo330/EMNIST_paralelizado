# Entrenamiento distribuido de EMNIST en AWS (maestro-trabajador + MLflow)

Esta guía explica cómo operar el entrenamiento distribuido en AWS EC2: un **master** coordina y promedia los pesos, **N workers** (2 por defecto) entrenan en paralelo con partes distintas del dataset y un servidor **MLflow** registra parámetros, métricas, imágenes y la matriz de confusión de cada ejecución.

## Arquitectura

| Nodo | Rol | Puerto | Se ejecuta con |
|------|-----|--------|----------------|
| `mnist-master` | Envía pesos e hiperparámetros, promedia resultados, valida y evalúa | — (cliente) | `python3 master.py` |
| `mnist-worker-1` … `mnist-worker-N` | Entrena con la parte del dataset que le asigna el master en cada ronda | 5001 | `python3 worker.py` |
| `mnist-mlflow` | Servidor de tracking (servicio `systemd`, arranca solo) | 5000 | automático |

El código está en `mnist_aws/`: `mnist_aws/app/` (Python) y `mnist_aws/terraform/` (infraestructura). Todos los comandos locales de esta guía entran a esa carpeta con `cd`.

Los puertos 5000–5002 solo aceptan tráfico **entre las instancias** (security group con `self = true`). Por eso la interfaz de MLflow se abre desde tu PC con un túnel SSH (sección 5).

## Ruta automática (`mnist_aws/mnist.sh`)

Un solo script hace todo el procedimiento de esta guía, con verificaciones en cada paso:

```bash
cd mnist_aws
./mnist.sh up 4        # enciende, crea/actualiza 4 workers, copia código, instala, verifica y arranca workers
./mnist.sh tunnel      # (otra terminal) túnel a MLflow -> http://localhost:5000
./mnist.sh train 10    # corre el master 10 rondas
./mnist.sh logs 2      # ver en vivo el log del worker 2
./mnist.sh status      # estado e IP de las instancias
./mnist.sh down        # detiene workers, cierra el túnel y apaga todo
```

`up` se niega a destruir instancias: si el número pedido es menor que el actual, avisa y se detiene. Para bajar workers a propósito: `ALLOW_DESTROY=1 ./mnist.sh up 2`. Hiperparámetros opcionales: `LEARNING_RATE=0.002 BATCH_SIZE=128 ./mnist.sh train 5`.

## Ruta rápida (manual)

Si la infraestructura ya existe y solo quieres lanzar un entrenamiento:

1. [Carga las variables de sesión](#0-variables-de-sesión) en cada terminal.
2. [Libera los puertos](#3-liberar-los-puertos-usados-previamente) de ejecuciones anteriores.
3. Si cambiaste código, [actualiza los archivos](#2-actualizar-los-archivos-en-las-instancias).
4. [Levanta los workers](#4-correr-los-workers) y espera `Escuchando en el puerto ...`.
5. [Abre el túnel de MLflow](#5-puente-túnel-ssh-hacia-mlflow).
6. [Corre el master](#6-correr-el-master).
7. Revisa los resultados en http://localhost:5000 (vista **Model training**).

---

## 0. Variables de sesión

Las IP públicas **cambian** cada vez que una instancia se apaga y se vuelve a encender, así que no las copies a mano: léelas de Terraform. Ejecuta este bloque en **cada terminal nueva**, desde la raíz del repositorio (la carpeta que contiene este README):

```bash
export REPO=$(pwd)            # raíz del repositorio
cd "$REPO/mnist_aws/terraform"

export KEY=~/.ssh/mnist_aws
export MASTER=$(terraform output -json public_ips | jq -r '."mnist-master"')
export WORKERS_PUB=$(terraform output -json worker_public_ips | jq -r 'join(" ")')  # IP públicas de todos los workers
export W1=$(terraform output -json worker_public_ips | jq -r '.[0]')
export W2=$(terraform output -json worker_public_ips | jq -r '.[1] // empty')
export WORKER_HOSTS=$(terraform output -raw worker_hosts)   # IP privadas, para el master
export MLFLOW_PUB=$(terraform output -raw mlflow_public_ip)
export MLFLOW_URI=$(terraform output -raw mlflow_tracking_uri)

cd "$REPO/mnist_aws"   # los comandos locales se ejecutan desde mnist_aws/
echo "master=$MASTER workers=[$WORKERS_PUB] mlflow=$MLFLOW_PUB"
echo "WORKER_HOSTS=$WORKER_HOSTS MLFLOW_URI=$MLFLOW_URI"
```

> Si apagaste y encendiste alguna instancia, refresca primero las IP con `terraform apply -refresh-only` dentro de `mnist_aws/terraform/`. Ese mismo comando registra los outputs nuevos (`worker_hosts`, `worker_public_ips`) la primera vez que actualizas la configuración de Terraform.

## 1. Desplegar la infraestructura (solo la primera vez)

```bash
cd "$REPO/mnist_aws/terraform"
terraform init
terraform apply
```

El servidor de MLflow se instala solo al crear la instancia y tarda unos **3–5 minutos**. Comprueba que esté listo (debe responder `OK`):

```bash
ssh -i $KEY ubuntu@$MLFLOW_PUB 'curl -s localhost:5000/health; echo'
```

## 2. Actualizar los archivos en las instancias

Hazlo cada vez que cambies algo en `mnist_aws/app/`. **Actualiza siempre todas las máquinas a la vez**: master y workers comparten el protocolo de mensajes y la división del dataset definidos en `common.py`.

```bash
cd "$REPO/mnist_aws"   # scp copia la carpeta app/ relativa a esta ruta

# 1. Copiar el código a master y workers
for ip in $MASTER $WORKERS_PUB; do
  scp -i $KEY -r app ubuntu@$ip:~/
done

# 2. Instalar o actualizar dependencias (solo si cambió requirements.txt)
for ip in $MASTER $WORKERS_PUB; do
  ssh -i $KEY ubuntu@$ip "pip3 install -q \
    --index-url https://download.pytorch.org/whl/cpu \
    --extra-index-url https://pypi.org/simple \
    -r app/requirements.txt" &
done; wait
```

- El índice `whl/cpu` evita descargar PyTorch con CUDA (varios GB); las instancias no tienen GPU.
- El `--extra-index-url` es necesario porque `mlflow-skinny` y `matplotlib` no están en el índice de PyTorch.
- Si cambias la versión de `mlflow-skinny`, mantenla igual a `mlflow_version` en `mnist_aws/terraform/variables.tf`.

Para confirmar que una máquina tiene el código nuevo:

```bash
ssh -i $KEY ubuntu@$W1 "grep -c shard_range app/common.py"   # debe ser mayor que 0
```

## 3. Liberar los puertos usados previamente

Si un worker queda vivo de una ejecución anterior, el nuevo falla con `OSError: [Errno 98] Address already in use`. Esto ocurre porque, sin `-t`, `Ctrl+C` corta tu conexión SSH pero **no** el proceso de Python remoto.

**En los workers (puerto 5001):**

```bash
for ip in $WORKERS_PUB; do
  ssh -i $KEY ubuntu@$ip "pkill -f '[w]orker.py'; sleep 1; ss -ltn | grep -E ':5001\b' || echo 'puerto libre'"
done
```

**En el master (por si quedó un entrenamiento colgado):**

```bash
ssh -i $KEY ubuntu@$MASTER "pkill -f '[m]aster.py' || echo 'nada que detener'"
```

**En tu PC (puerto 5000 del túnel de MLflow):**

```bash
ss -ltnp | grep ':5000\b'               # muestra el proceso que ocupa el puerto
pkill -f '[5]000:localhost:5000'        # cierra túneles SSH anteriores
```

> Los corchetes en `'[w]orker.py'` evitan que `pkill` se mate a sí mismo: el patrón coincide con `worker.py`, pero no con el texto literal del propio comando.

## 4. Correr los workers

Abre **una terminal para cada worker**, carga las variables de la sección 0 y ejecuta **el mismo comando** en cada máquina; solo cambia la IP:

**Terminal worker 1:**

```bash
ssh -t -i $KEY ubuntu@$W1 "cd app && python3 worker.py"
```

**Terminal worker 2:**

```bash
ssh -t -i $KEY ubuntu@$W2 "cd app && python3 worker.py"
```

Con más workers, repite el comando con cada IP de `echo $WORKERS_PUB`. Espera en todos la línea:

```text
[Worker :5001] Escuchando en el puerto 5001. El master le asignará su parte del dataset en cada ronda.
```

- `-t` asigna una terminal: así `Ctrl+C` detiene también el proceso remoto y libera el puerto.
- Los workers no tienen identificador propio: **el master le asigna a cada uno su parte del dataset** según su posición en `WORKER_HOSTS`. Así no es posible que dos workers entrenen la misma parte.
- La primera ejecución descarga EMNIST (~560 MB, ~2.5 GB descomprimido) y tarda más.
- Los workers no necesitan configurar hiperparámetros: los reciben del master en cada ronda.

## 5. Puente (túnel SSH) hacia MLflow

MLflow no tiene autenticación, por eso su puerto no está expuesto a internet. El túnel reenvía el puerto 5000 de tu PC al servidor de MLflow a través de SSH.

**Abrir el túnel** (en una terminal aparte, déjala abierta):

```bash
ssh -i $KEY -N -L 5000:localhost:5000 ubuntu@$MLFLOW_PUB
```

O usa el comando ya armado por Terraform:

```bash
$(cd "$REPO/mnist_aws/terraform" && terraform output -raw mlflow_ui_tunnel)
```

- La terminal queda "colgada" sin mostrar nada: eso significa que el túnel está activo.
- Abre **http://localhost:5000** en el navegador.
- Si aparece `bind [127.0.0.1]:5000: Address already in use`, ya tienes un túnel abierto: úsalo o ciérralo (sección 3).
- Si el puerto 5000 de tu PC está ocupado por otra aplicación, usa otro puerto local: `-L 8080:localhost:5000` y abre http://localhost:8080.
- Para cerrarlo: `Ctrl+C`.

## 6. Correr el master

Con todos los workers escuchando:

```bash
ssh -t -i $KEY ubuntu@$MASTER "cd app && \
  MLFLOW_TRACKING_URI=$MLFLOW_URI \
  WORKER_HOSTS=$WORKER_HOSTS \
  python3 master.py"
```

El master usa las **IP privadas** de los workers y de MLflow: el tráfico de entrenamiento no sale de la red de AWS.

### Variables de entorno del master

| Variable | Por defecto | Qué controla |
|----------|-------------|--------------|
| `WORKER_HOSTS` | — | Workers separados por comas: `ip1,ip2,ip3` (usan `WORKER_PORT`) o `ip:puerto,...`. La posición de cada uno define su parte del dataset |
| `WORKER_PORT` | `5001` | Puerto de los workers listados sin puerto |
| `WORKER_1_HOST` / `WORKER_2_HOST` | — | Forma anterior, solo para 2 workers (puertos 5001 y 5002); se usa si `WORKER_HOSTS` no está definida |
| `MLFLOW_TRACKING_URI` | sin definir | URL de MLflow; si falta, entrena sin registrar |
| `MLFLOW_EXPERIMENT_NAME` | `emnist-distribuido` | Experimento donde se guarda el run |
| `ROUNDS` | `10` | Rondas de sincronización (enviar pesos → entrenar → promediar) |
| `LOCAL_EPOCHS` | `1` | Épocas que entrena cada worker por ronda |
| `LEARNING_RATE` | `0.001` | Tasa de aprendizaje de Adam |
| `BATCH_SIZE` | `64` | Tamaño de lote en los workers |

Ejemplo con otros hiperparámetros:

```bash
ssh -t -i $KEY ubuntu@$MASTER "cd app && MLFLOW_TRACKING_URI=$MLFLOW_URI \
  ROUNDS=5 LOCAL_EPOCHS=2 LEARNING_RATE=0.002 BATCH_SIZE=128 \
  WORKER_HOSTS=$WORKER_HOSTS python3 master.py"
```

### Salida esperada

```text
MLflow: registrando en http://172.31.x.x:5000 (experimento 'emnist-distribuido')
=== Ronda de entrenamiento paralelo 1/10 ===
  Worker 1/2 (172.31.x.x:5001) -> Loss: ... | Acc: ...
  Worker 2/2 (172.31.y.y:5001) -> Loss: ... | Acc: ...
  Train loss: ... | Train acc: ... | Val loss: ... | Val acc: ... | Ronda: ...s
...
=== Resultado final ===
  Train loss / Val loss / Test loss y sus accuracy
Run registrado en MLflow (parámetros, métricas, matriz de confusión, imágenes y modelo).
```

Con 2 workers en AWS cada ronda tarda unos 5 s; 10 rondas, alrededor de 1 minuto.

## 7. Ver los resultados en MLflow

En http://localhost:5000, cambia arriba a la izquierda de **GenAI** a **Model training** y abre el experimento `emnist-distribuido`.

| Pestaña | Contenido |
|---------|-----------|
| Overview → Parameters | Arquitectura (`num_workers`, `workers`, `rounds`), hiperparámetros y datos (`dataset`, `train_samples`, `val_samples`) |
| Model metrics | `train_loss`, `train_accuracy`, `val_loss`, `val_accuracy` por ronda; `test_loss`, `test_accuracy`; métricas y tiempos por worker |
| Artifacts → `evaluation/` | Matriz de confusión (PNG y JSON) |
| Artifacts → `images/` | Un ejemplo por clase, grilla con las 47 clases y las imágenes de las predicciones |
| Artifacts → `model/` | Pesos del modelo global (`.pt`) y su arquitectura |

Para comparar ejecuciones, selecciona varios runs y pulsa **Compare**.

## 8. Escalar: agregar más workers

El código ya funciona con cualquier cantidad de workers. Para pasar de 2 a 3:

```bash
# 1. Crear la instancia nueva (solo crea mnist-worker-3; no toca las existentes)
cd "$REPO/mnist_aws/terraform"
terraform plan  -var worker_count=3     # debe decir "1 to add" y "0 to destroy"
terraform apply -var worker_count=3

# 2. Recargar las variables: WORKERS_PUB y WORKER_HOSTS ahora incluyen al worker 3
cd "$REPO" && source <(sed -n '/^export REPO/,/^echo "WORKER_HOSTS/p' README.md)

# 3. Copiar el código e instalar dependencias en la instancia nueva (sección 2)
# 4. Levantar los 3 workers (sección 4) y correr el master (sección 6) sin cambios
```

- Usa siempre el mismo `-var worker_count=N` en cada `terraform apply`; si lo omites, Terraform vuelve al valor por defecto (2) e intenta **borrar** los workers sobrantes. Para fijarlo, cambia el `default` de `worker_count` en `mnist_aws/terraform/variables.tf`.
- Con N workers, cada uno entrena unas 100.000 / N imágenes por ronda. Si la división no es exacta, el último recibe el resto, y el master pondera el promedio por la cantidad de imágenes de cada worker (FedAvg).
- Cada worker suma una instancia `m7i-flex.large` al costo, y tu cuenta puede tener un límite de instancias por tipo.
- Para probar varios workers en una sola máquina, dales puertos distintos (`PORT=5011 python3 worker.py`, ...) y lístalos con puerto: `WORKER_HOSTS=127.0.0.1:5011,127.0.0.1:5012,127.0.0.1:5013`.

## Solución de problemas

| Síntoma | Causa | Solución |
|---------|-------|----------|
| `OSError: [Errno 98] Address already in use` en un worker | Quedó un worker anterior vivo | Sección 3 |
| `ConnectionRefusedError` en el master | Un worker no está corriendo | Levántalo (sección 4) |
| El master se queda colgado ~2 min y falla con `TimeoutError` | La instancia del worker está apagada | Enciéndela y refresca las IP (sección 0) |
| `ModuleNotFoundError: No module named 'mlflow'` o `'matplotlib'` | Faltan dependencias en el master | Sección 2, paso 2 |
| `KeyError: 'weights'`, `KeyError: 'shard_index'` o `RuntimeError` en `load_state_dict` (`size mismatch`, `Unexpected key(s)`) | Master y workers con versiones distintas del código | Actualiza todas las máquinas (sección 2) |
| `ValueError: WORKER_HOSTS tiene workers repetidos` | La misma IP y puerto aparece dos veces | Revisa `echo $WORKER_HOSTS` |
| `ssh` se queda colgado sin conectar | Instancia apagada o IP pública cambiada | Comprueba su estado y refresca las IP (sección 0) |
| `curl .../health` no responde `OK` | MLflow todavía se instala o el servicio falló | `ssh -i $KEY ubuntu@$MLFLOW_PUB "systemctl status mlflow; sudo journalctl -u mlflow -n 30 --no-pager"` |
| La interfaz de MLflow dice "No traces" | Estás en la vista GenAI | Cambia a **Model training** |

## Apagar todo

Cuando termines, elimina la infraestructura para no consumir créditos (master, workers y MLflow):

```bash
cd "$REPO/mnist_aws/terraform"
terraform destroy
```

Esto borra también los runs guardados en MLflow. Si quieres conservarlos, descárgalos antes desde la interfaz o copia `~/mlflow` de la instancia `mnist-mlflow` con `scp -r`.
