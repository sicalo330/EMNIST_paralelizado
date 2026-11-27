# Entrenamiento distribuido de EMNIST en AWS (maestro-trabajador + MLflow)

Esta guía explica cómo operar el entrenamiento distribuido en AWS EC2: un **master** coordina y promedia los pesos, dos **workers** entrenan en paralelo con mitades distintas del dataset y un servidor **MLflow** registra parámetros, métricas, imágenes y la matriz de confusión de cada ejecución.

## Arquitectura

| Nodo | Rol | Puerto | Se ejecuta con |
|------|-----|--------|----------------|
| `mnist-master` | Envía pesos e hiperparámetros, promedia resultados, valida y evalúa | — (cliente) | `python3 master.py` |
| `mnist-worker-1` | Entrena con la mitad 0 del dataset (`WORKER_ID=0`) | 5001 | `python3 worker.py` |
| `mnist-worker-2` | Entrena con la mitad 1 del dataset (`WORKER_ID=1`) | 5002 | `python3 worker.py` |
| `mnist-mlflow` | Servidor de tracking (servicio `systemd`, arranca solo) | 5000 | automático |

El código está en `mnist_aws/`: `mnist_aws/app/` (Python) y `mnist_aws/terraform/` (infraestructura). Todos los comandos locales de esta guía entran a esa carpeta con `cd`.

Los puertos 5000–5002 solo aceptan tráfico **entre las instancias** (security group con `self = true`). Por eso la interfaz de MLflow se abre desde tu PC con un túnel SSH (sección 5).

## Ruta rápida

Si la infraestructura ya existe y solo quieres lanzar un entrenamiento:

1. [Carga las variables de sesión](#0-variables-de-sesión) en cada terminal.
2. [Libera los puertos](#3-liberar-los-puertos-usados-previamente) de ejecuciones anteriores.
3. Si cambiaste código, [actualiza los archivos](#2-actualizar-los-archivos-en-las-instancias).
4. [Levanta los dos workers](#4-correr-los-workers) y espera `Escuchando en el puerto ...`.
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
export W1=$(terraform output -json public_ips | jq -r '."mnist-worker-1"')
export W2=$(terraform output -json public_ips | jq -r '."mnist-worker-2"')
export MLFLOW_PUB=$(terraform output -raw mlflow_public_ip)
export W1_PRIV=$(terraform output -json private_ips | jq -r '."mnist-worker-1"')
export W2_PRIV=$(terraform output -json private_ips | jq -r '."mnist-worker-2"')
export MLFLOW_URI=$(terraform output -raw mlflow_tracking_uri)

cd "$REPO/mnist_aws"   # los comandos locales se ejecutan desde mnist_aws/
echo "master=$MASTER w1=$W1 w2=$W2 mlflow=$MLFLOW_PUB uri=$MLFLOW_URI"
```

> Si apagaste y encendiste alguna instancia, refresca primero las IP con `terraform apply -refresh-only` dentro de `mnist_aws/terraform/`.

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

Hazlo cada vez que cambies algo en `mnist_aws/app/`. **Actualiza siempre las tres máquinas a la vez**: master y workers comparten el protocolo de mensajes y la división del dataset definidos en `common.py`.

```bash
cd "$REPO/mnist_aws"   # scp copia la carpeta app/ relativa a esta ruta

# 1. Copiar el código a master y workers
for ip in $MASTER $W1 $W2; do
  scp -i $KEY -r app ubuntu@$ip:~/
done

# 2. Instalar o actualizar dependencias (solo si cambió requirements.txt)
for ip in $MASTER $W1 $W2; do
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
ssh -i $KEY ubuntu@$W1 "grep -c EMNIST app/common.py"   # debe ser mayor que 0
```

## 3. Liberar los puertos usados previamente

Si un worker queda vivo de una ejecución anterior, el nuevo falla con `OSError: [Errno 98] Address already in use`. Esto ocurre porque, sin `-t`, `Ctrl+C` corta tu conexión SSH pero **no** el proceso de Python remoto.

**En los workers (puertos 5001 y 5002):**

```bash
for ip in $W1 $W2; do
  ssh -i $KEY ubuntu@$ip "pkill -f '[w]orker.py'; sleep 1; ss -ltn | grep -E ':500[12]\b' || echo 'puertos libres'"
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

Abre **una terminal para cada worker**, carga las variables de la sección 0 y ejecuta:

**Terminal worker 0:**

```bash
ssh -t -i $KEY ubuntu@$W1 "cd app && WORKER_ID=0 PORT=5001 python3 worker.py"
```

**Terminal worker 1:**

```bash
ssh -t -i $KEY ubuntu@$W2 "cd app && WORKER_ID=1 PORT=5002 python3 worker.py"
```

Espera en ambos la línea:

```text
[Worker N] 50000 imágenes de entrenamiento. Escuchando en el puerto 500X...
```

- `-t` asigna una terminal: así `Ctrl+C` detiene también el proceso remoto y libera el puerto.
- `WORKER_ID` debe ser `0` y `1`: define qué mitad del dataset usa cada worker.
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

Con los dos workers escuchando:

```bash
ssh -t -i $KEY ubuntu@$MASTER "cd app && \
  MLFLOW_TRACKING_URI=$MLFLOW_URI \
  WORKER_1_HOST=$W1_PRIV WORKER_2_HOST=$W2_PRIV \
  python3 master.py"
```

El master usa las **IP privadas** de los workers y de MLflow: el tráfico de entrenamiento no sale de la red de AWS.

### Variables de entorno del master

| Variable | Por defecto | Qué controla |
|----------|-------------|--------------|
| `WORKER_1_HOST` / `WORKER_2_HOST` | — (obligatorias) | IP privadas de los workers |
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
  WORKER_1_HOST=$W1_PRIV WORKER_2_HOST=$W2_PRIV python3 master.py"
```

### Salida esperada

```text
MLflow: registrando en http://172.31.x.x:5000 (experimento 'emnist-distribuido')
=== Ronda de entrenamiento paralelo 1/10 ===
  Worker 0 (puerto 5001) -> Loss: ... | Acc: ...
  Worker 1 (puerto 5002) -> Loss: ... | Acc: ...
  Train loss: ... | Train acc: ... | Val loss: ... | Val acc: ... | Ronda: ...s
...
=== Resultado final ===
  Train loss / Val loss / Test loss y sus accuracy
Run registrado en MLflow (parámetros, métricas, matriz de confusión, imágenes y modelo).
```

Cada ronda tarda unos 30 s; 10 rondas, unos 5–6 minutos.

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

## Solución de problemas

| Síntoma | Causa | Solución |
|---------|-------|----------|
| `OSError: [Errno 98] Address already in use` en un worker | Quedó un worker anterior vivo | Sección 3 |
| `ConnectionRefusedError` en el master | Un worker no está corriendo | Levántalo (sección 4) |
| El master se queda colgado ~2 min y falla con `TimeoutError` | La instancia del worker está apagada | Enciéndela y refresca las IP (sección 0) |
| `ModuleNotFoundError: No module named 'mlflow'` o `'matplotlib'` | Faltan dependencias en el master | Sección 2, paso 2 |
| `KeyError: 'weights'` o `RuntimeError` en `load_state_dict` (`size mismatch`, `Unexpected key(s)`) | Master y workers con versiones distintas del código | Actualiza las tres máquinas (sección 2) |
| `ssh` se queda colgado sin conectar | Instancia apagada o IP pública cambiada | Comprueba su estado y refresca las IP (sección 0) |
| `curl .../health` no responde `OK` | MLflow todavía se instala o el servicio falló | `ssh -i $KEY ubuntu@$MLFLOW_PUB "systemctl status mlflow; sudo journalctl -u mlflow -n 30 --no-pager"` |
| La interfaz de MLflow dice "No traces" | Estás en la vista GenAI | Cambia a **Model training** |

## Apagar todo

Cuando termines, elimina la infraestructura para no consumir créditos (4 instancias):

```bash
cd "$REPO/mnist_aws/terraform"
terraform destroy
```

Esto borra también los runs guardados en MLflow. Si quieres conservarlos, descárgalos antes desde la interfaz o copia `~/mlflow` de la instancia `mnist-mlflow` con `scp -r`.
