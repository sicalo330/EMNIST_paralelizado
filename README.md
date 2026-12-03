# Entrenamiento distribuido de ImageNet en AWS (maestro-trabajador con GPU + MLflow)

Esta guía explica cómo operar el entrenamiento distribuido en AWS EC2. Un **master** (CPU) coordina y promedia los pesos. **N workers** con GPU NVIDIA T4 (2 por defecto) entrenan en paralelo una **red convolucional (CNN)**, cada uno con una parte distinta de un subconjunto de ImageNet. Un servidor **MLflow** registra parámetros, métricas, imágenes, la matriz de confusión y los mapas de activación de cada ejecución.

## Dataset: S3 + shards locales

Los datos nunca pasan por tu PC:

1. `./mnist.sh prepare` (una sola vez) hace que el **master** descargue el dataset desde su fuente (`DATASET_SOURCE`; por defecto, Tiny ImageNet: 200 clases, 100.000 imágenes de 64x64). El master lo baraja con una semilla fija, lo empaqueta en *chunks* `.tar` de 1000 imágenes y lo sube al bucket S3 que crea Terraform (`terraform output dataset_uri`), junto con un `manifest.json`.
2. En la primera ronda, cada **worker** descarga de S3 **solo los chunks de su shard** (asignado por el master) a su disco NVMe local (`/mnt/nvme`, el *instance store* del g4dn, incluido en el precio). En las rondas siguientes lee desde ese disco.
3. El master descarga únicamente los chunks de validación y de test.

| Fuente (`DATASET_SOURCE`) | Formato |
|---------------------------|---------|
| URL `http(s)://...`, `s3://bucket/archivo` o ruta en el master | `.zip`, `.tar`, `.tar.gz` o directorio |
| Estructura | `train/<clase>/**/*.JPEG` y `val/<clase>/...`, o los formatos de Tiny ImageNet (`val_annotations.txt`) y de ILSVRC/Kaggle (`LOC_val_solution.csv`) |

- El barajado es imprescindible: ImageFolder ordena las imágenes por clase, y sin él cada worker recibiría solo unas pocas clases (datos no IID), lo que arruina el promedio FedAvg.
- El NVMe local se borra al apagar la instancia, así que después de cada `down` + `up` los workers vuelven a descargar su shard (1–2 min dentro de AWS). El bucket S3 se conserva.
- Para probar sin AWS, `DATASET_URI` también acepta un directorio local (ver la sección 8).

### ImageNet-100 (100 clases, imágenes en resolución original)

El bucket puede guardar varios datasets bajo prefijos distintos (`DATASET_PREFIX`). ImageNet-100 se descarga desde Kaggle **sin cuenta** (17.3 GB). Se prepara una sola vez, reduciendo cada imagen a 144 px de lado corto: el dataset baja a unos 2–3 GB y los workers ya no decodifican fotos grandes.

```bash
DATASET_PREFIX=imagenet100 \
DATASET_SOURCE=https://www.kaggle.com/api/v1/datasets/download/ambityga/imagenet100 \
PREPARE_ARGS="--resize 144 --name imagenet100" \
./mnist.sh prepare            # en el master: descarga, reduce, empaqueta y sube (~30–60 min, una sola vez)

DATASET_PREFIX=imagenet100 IMAGE_SIZE=64 ./mnist.sh train 5
```

- El master envía a los workers el dataset, la resolución (`IMAGE_SIZE`) y la arquitectura en cada ronda. No hace falta reiniciarlos para cambiar de dataset: cada worker descarga su shard nuevo y guarda la caché de cada dataset por separado.
- El manifest recomienda entrenar a 128 px (8/9 de 144). `IMAGE_SIZE` la reemplaza: a 64 px, cada ronda es unas 4 veces más rápida.

## Arquitectura

| Nodo | Rol | Puerto | Se ejecuta con |
|------|-----|--------|----------------|
| `mnist-master` (`m7i-flex.large`, CPU) | Envía pesos e hiperparámetros, promedia resultados, valida y evalúa; prepara el dataset en S3 | — (cliente) | `python3 master.py` |
| `mnist-worker-1` … `mnist-worker-N` (`g4dn.xlarge`, GPU T4) | Entrena con la parte del dataset que le asigna el master en cada ronda | 5001 | `python3 worker.py` |
| `mnist-mlflow` | Servidor de tracking (servicio `systemd`, arranca solo) | 5000 | automático |

El código está en `imageNet_aws/`: `imageNet_aws/app/` (Python) y `imageNet_aws/terraform/` (infraestructura). Todos los comandos locales de esta guía entran a esa carpeta con `cd`.

Los puertos 5000–5002 solo aceptan tráfico **entre las instancias** (security group con `self = true`). Por eso la interfaz de MLflow se abre desde tu PC con un túnel SSH (sección 5).

## Ruta automática (`imageNet_aws/mnist.sh`)

Un solo script hace todo el procedimiento de esta guía, con verificaciones en cada paso:

```bash
cd imageNet_aws
./mnist.sh up 4        # enciende, crea/actualiza 4 workers, copia código, instala, verifica GPU/NVMe y arranca workers
./mnist.sh prepare     # SOLO la primera vez: el master sube el dataset a S3 (DATASET_SOURCE=... para otra fuente)
./mnist.sh tunnel      # (otra terminal) túnel a MLflow -> http://localhost:5000
./mnist.sh train 10    # corre el master 10 rondas
./mnist.sh logs 2      # ver en vivo el log del worker 2
./mnist.sh status      # estado e IP de las instancias
./mnist.sh down        # detiene workers, cierra el túnel y apaga todo
```

`up` se niega a destruir instancias: si el número pedido es menor que el actual, avisa y se detiene. Para bajar workers a propósito: `ALLOW_DESTROY=1 ./mnist.sh up 2`. Hiperparámetros opcionales: `LEARNING_RATE=0.002 BATCH_SIZE=128 ./mnist.sh train 5`.

**Antes del primer `up` con GPU:**

- La cuota **"Running On-Demand G and VT instances"** (`L-DB2E81BA`) de `us-east-2` debe ser al menos `4 × N` vCPU (cada g4dn.xlarge usa 4). En cuentas nuevas suele estar en 0. Consúltala con `aws service-quotas get-service-quota --service-code ec2 --quota-code L-DB2E81BA --region us-east-2` y pide el aumento en la consola de *Service Quotas*.
- Migrar desde la versión EMNIST reemplaza el master y los workers (nueva AMI con drivers NVIDIA): `ALLOW_DESTROY=1 ./mnist.sh up 2`. La instancia de MLflow y sus runs no se tocan.
- Costo aproximado: US$0.53/h por worker g4dn.xlarge. Apaga siempre con `./mnist.sh down`.
- Para volver a workers sin GPU: `terraform apply -var worker_count=N -var worker_instance_type=m7i-flex.large` (entrenan en CPU y usan el disco raíz).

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
cd "$REPO/imageNet_aws/terraform"

export KEY=~/.ssh/mnist_aws
export MASTER=$(terraform output -json public_ips | jq -r '."mnist-master"')
export WORKERS_PUB=$(terraform output -json worker_public_ips | jq -r 'join(" ")')  # IP públicas de todos los workers
export W1=$(terraform output -json worker_public_ips | jq -r '.[0]')
export W2=$(terraform output -json worker_public_ips | jq -r '.[1] // empty')
export WORKER_HOSTS=$(terraform output -raw worker_hosts)   # IP privadas, para el master
export MLFLOW_PUB=$(terraform output -raw mlflow_public_ip)
export MLFLOW_URI=$(terraform output -raw mlflow_tracking_uri)
export DATASET_URI=$(terraform output -raw dataset_uri)       # s3://<bucket>/dataset

cd "$REPO/imageNet_aws"   # los comandos locales se ejecutan desde imageNet_aws/
echo "master=$MASTER workers=[$WORKERS_PUB] mlflow=$MLFLOW_PUB"
echo "WORKER_HOSTS=$WORKER_HOSTS MLFLOW_URI=$MLFLOW_URI"
```

> Si apagaste y encendiste alguna instancia, refresca primero las IP con `terraform apply -refresh-only` dentro de `imageNet_aws/terraform/`. Ese mismo comando registra los outputs nuevos (`worker_hosts`, `worker_public_ips`) la primera vez que actualizas la configuración de Terraform.

## 1. Desplegar la infraestructura (solo la primera vez)

```bash
cd "$REPO/imageNet_aws/terraform"
terraform init
terraform apply
```

El servidor de MLflow se instala solo al crear la instancia y tarda unos **3–5 minutos**. Comprueba que esté listo (debe responder `OK`):

```bash
ssh -i $KEY ubuntu@$MLFLOW_PUB 'curl -s localhost:5000/health; echo'
```

## 2. Actualizar los archivos en las instancias

Hazlo cada vez que cambies algo en `imageNet_aws/app/`. **Actualiza siempre todas las máquinas a la vez**: master y workers comparten el protocolo de mensajes y la división del dataset definidos en `common.py`.

```bash
cd "$REPO/imageNet_aws"   # scp copia la carpeta app/ relativa a esta ruta

# 1. Copiar el código a master y workers
for ip in $MASTER $WORKERS_PUB; do
  scp -i $KEY -r app ubuntu@$ip:~/
done

# 2. Instalar o actualizar dependencias (solo si cambió requirements.txt)
for ip in $MASTER $WORKERS_PUB; do
  ssh -i $KEY ubuntu@$ip "python3 -m pip install -q -r app/requirements.txt" &
done; wait
```

- Se instala el PyTorch normal de PyPI, que trae CUDA: los workers lo usan con la GPU, y en el master funciona igual sobre CPU.
- Si cambias la versión de `mlflow-skinny`, mantenla igual a `mlflow_version` en `imageNet_aws/terraform/variables.tf`.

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
ssh -t -i $KEY ubuntu@$W1 "cd app && DATASET_URI=$DATASET_URI python3 worker.py"
```

**Terminal worker 2:**

```bash
ssh -t -i $KEY ubuntu@$W2 "cd app && DATASET_URI=$DATASET_URI python3 worker.py"
```

Con más workers, repite el comando con cada IP de `echo $WORKERS_PUB`. Espera en todos la línea:

```text
[Worker :5001] Dispositivo de entrenamiento: GPU: Tesla T4
[Worker :5001] Escuchando en el puerto 5001. El master le asignará su parte del dataset en cada ronda.
```

- `-t` asigna una terminal: así `Ctrl+C` detiene también el proceso remoto y libera el puerto.
- Los workers no tienen identificador propio: **el master le asigna a cada uno su parte del dataset** según su posición en `WORKER_HOSTS`. Así no es posible que dos workers entrenen la misma parte.
- En la primera ronda cada worker descarga su shard desde S3 a `/mnt/nvme` y lo informa (`Shard: chunks a-b ... listos en disco local`).
- Comprueba la GPU con `ssh -i $KEY ubuntu@$W1 nvidia-smi` y el disco local con `ssh -i $KEY ubuntu@$W1 df -h /mnt/nvme`.
- Los workers no necesitan configurar hiperparámetros: los reciben del master en cada ronda.

## 5. Puente (túnel SSH) hacia MLflow

MLflow no tiene autenticación, por eso su puerto no está expuesto a internet. El túnel reenvía el puerto 5000 de tu PC al servidor de MLflow a través de SSH.

**Abrir el túnel** (en una terminal aparte, déjala abierta):

```bash
ssh -i $KEY -N -L 5000:localhost:5000 ubuntu@$MLFLOW_PUB
```

O usa el comando ya armado por Terraform:

```bash
$(cd "$REPO/imageNet_aws/terraform" && terraform output -raw mlflow_ui_tunnel)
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
  DATASET_URI=$DATASET_URI \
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
| `DATASET_URI` | — | Dónde está el dataset preparado: `s3://<bucket>/dataset` o un directorio local. También lo necesitan los workers |
| `DATA_DIR` | `/mnt/nvme/data` si existe, si no `app/data` | Caché local de los chunks descargados |
| `MLFLOW_EXPERIMENT_NAME` | `imagenet-distribuido` | Experimento donde se guarda el run |
| `ROUNDS` | `10` | Rondas de sincronización (enviar pesos → entrenar → promediar) |
| `LOCAL_EPOCHS` | `1` | Épocas que entrena cada worker por ronda |
| `LEARNING_RATE` | `0.001` | Tasa de aprendizaje inicial de Adam |
| `WEIGHT_DECAY` | `0.05` | *Weight decay* de AdamW: empuja los pesos hacia 0 para que el modelo no memorice con unos pocos pesos enormes (no se aplica a biases ni a BatchNorm) |
| `AUGMENT` | `strong` | `strong`: recortes de tamaño y posición aleatorios, giro y cambios de brillo, contraste y color. `light`: recorte y giro. Más fuerte = más difícil memorizar, pero necesita más rondas |
| `HIDDEN_UNITS` | `512` | Neuronas de la capa oculta (`Linear → ReLU`) entre las convoluciones y el clasificador; `0` la quita. El master se lo envía a los workers, así todos construyen el mismo modelo |
| `LR_SCHEDULE` | `cosine` | `cosine`: el learning rate baja de `LEARNING_RATE` a casi 0 en la última ronda (pasos grandes al inicio, ajuste fino al final; se ve como métrica `learning_rate`). `constant`: no baja |
| `BATCH_SIZE` | `64` | Tamaño de lote en los workers |

Ejemplo con otros hiperparámetros:

```bash
ssh -t -i $KEY ubuntu@$MASTER "cd app && MLFLOW_TRACKING_URI=$MLFLOW_URI \
  ROUNDS=5 LOCAL_EPOCHS=2 LEARNING_RATE=0.002 BATCH_SIZE=128 \
  WORKER_HOSTS=$WORKER_HOSTS DATASET_URI=$DATASET_URI python3 master.py"
```

### Salida esperada

```text
MLflow: registrando en http://172.31.x.x:5000 (experimento 'imagenet-distribuido')
Dataset 'tiny-imagenet-200.zip': 200 clases, 98000 imágenes de entrenamiento repartidas en 98 chunks entre 2 workers. Master en CPU.
=== Ronda de entrenamiento paralelo 1/10 ===
  Worker 1/2 (172.31.x.x:5001, GPU: Tesla T4) -> Loss: ... | Acc: ... | ...s
  Worker 2/2 (172.31.y.y:5001, GPU: Tesla T4) -> Loss: ... | Acc: ... | ...s
  Train loss: ... | Train acc: ... | Val loss: ... | Val acc: ... | Ronda: ...s
...
=== Resultado final ===
  Train loss / Val loss / Test loss y sus accuracy
Run registrado en MLflow (parámetros, métricas, matriz de confusión, imágenes, mapas de activación y modelo).
```

Con 200 clases el azar es 0.5 %: una CNN pequeña sobre imágenes de 64x64 logra una precisión modesta, muy por encima del azar pero lejos del ~83 % de EMNIST. La primera ronda tarda más porque los workers descargan su shard.

## 7. Ver los resultados en MLflow

En http://localhost:5000, cambia arriba a la izquierda de **GenAI** a **Model training** y abre el experimento `imagenet-distribuido`.

| Pestaña | Contenido |
|---------|-----------|
| Overview → Parameters | Arquitectura (`num_workers`, `workers`, `rounds`, `worker_i_device`), hiperparámetros, datos (`dataset`, `train_samples`, `train_chunks`, `val_samples`) y modelo |
| Model metrics | `train_loss`, `train_accuracy`, `val_loss`, `val_accuracy` por ronda; `test_loss`, `test_accuracy`; métricas y tiempos por worker |
| Artifacts → `evaluation/` | Matriz de confusión (PNG y JSON) |
| Artifacts → `images/` | Un ejemplo de 20 clases, su grilla y las imágenes de las predicciones |
| Artifacts → `images/feature_maps/` | **Mapas de activación**: para 3 imágenes de test, la imagen original y los 8 canales más activos de cada uno de los 4 bloques convolucionales (32x32 → 16x16 → 8x8 → 4x4) |
| Artifacts → `model/` | Pesos del modelo global (`.pt`) y su arquitectura capa por capa |

**El modelo:** 4 bloques `Conv 3x3 → BatchNorm → ReLU → MaxPool` con 64, 128, 256 y 256 canales, después *global average pooling*, una capa oculta `Linear(256→512) → ReLU` (configurable con `HIDDEN_UNITS`), *dropout* (0.3) y una capa lineal de 200 clases (~1.2 M de parámetros). La capa oculta le permite al clasificador aprender **combinaciones no lineales** de las características convolucionales, no solo una suma ponderada. Cada worker **conserva el estado de su optimizador Adam entre rondas** (se reinicia solo en la ronda 1 de cada entrenamiento), y el master baja el learning rate ronda a ronda (`LR_SCHEDULE`).

**Cómo leer los mapas de activación:** cada bloque aplica filtros de 3x3 que recorren toda la imagen con los mismos pesos. El `block1` responde a bordes y colores, conserva bastante detalle y produce mapas de 32x32. Cada `MaxPool` reduce la resolución a la mitad, así que los bloques siguientes ven regiones más grandes y responden a texturas y partes de objetos, con mapas de 16x16, 8x8 y 4x4. A diferencia del MLP de EMNIST, que aplanaba la imagen en un vector, la CNN conserva la estructura espacial.

Para comparar ejecuciones, selecciona varios runs y pulsa **Compare**.

## 8. Escalar: agregar más workers

El código ya funciona con cualquier cantidad de workers. Para pasar de 2 a 3:

```bash
# 1. Crear la instancia nueva (solo crea mnist-worker-3; no toca las existentes)
cd "$REPO/imageNet_aws/terraform"
terraform plan  -var worker_count=3     # debe decir "1 to add" y "0 to destroy"
terraform apply -var worker_count=3

# 2. Recargar las variables: WORKERS_PUB y WORKER_HOSTS ahora incluyen al worker 3
cd "$REPO" && source <(sed -n '/^export REPO/,/^echo "WORKER_HOSTS/p' README.md)

# 3. Copiar el código e instalar dependencias en la instancia nueva (sección 2)
# 4. Levantar los 3 workers (sección 4) y correr el master (sección 6) sin cambios
```

- Usa siempre el mismo `-var worker_count=N` en cada `terraform apply`; si lo omites, Terraform vuelve al valor por defecto (2) e intenta **borrar** los workers sobrantes. Para fijarlo, cambia el `default` de `worker_count` en `imageNet_aws/terraform/variables.tf`.
- Con N workers, cada uno entrena 1/N de los chunks de entrenamiento. Si la división no es exacta, el último recibe el resto, y el master pondera el promedio por la cantidad de imágenes de cada worker (FedAvg).
- Si cambias N, cada worker descarga su nuevo shard en la primera ronda.
- Cada worker suma una instancia `g4dn.xlarge` al costo y 4 vCPU a la cuota de GPU.
- Para probar varios workers en una sola máquina, dales puertos y cachés distintos (`PORT=5011 DATA_DIR=/tmp/w1 python3 worker.py`, ...) y lístalos con puerto: `WORKER_HOSTS=127.0.0.1:5011,127.0.0.1:5012`. Con `DATASET_URI` apuntando a un directorio local preparado con `python3 prepare_dataset.py --source <archivo> --dest <directorio>`, todo funciona sin AWS.

## Solución de problemas

| Síntoma | Causa | Solución |
|---------|-------|----------|
| `OSError: [Errno 98] Address already in use` en un worker | Quedó un worker anterior vivo | Sección 3 |
| `ConnectionRefusedError` en el master | Un worker no está corriendo | Levántalo (sección 4) |
| El master se queda colgado ~2 min y falla con `TimeoutError` | La instancia del worker está apagada | Enciéndela y refresca las IP (sección 0) |
| `ModuleNotFoundError: No module named 'mlflow'` o `'matplotlib'` | Faltan dependencias en el master | Sección 2, paso 2 |
| `FileNotFoundError: No existe .../manifest.json` | El dataset no está preparado | `./mnist.sh prepare` |
| `up` falla en "Verificando GPU" | La AMI no cargó el driver, o `/mnt/nvme` no se montó | `ssh ... nvidia-smi` y `ssh ... "systemctl status mount-nvme; journalctl -u mount-nvme"` |
| `terraform apply` falla con `VcpuLimitExceeded` | Cuota de GPU insuficiente | Pide el aumento de `L-DB2E81BA` (ruta automática) |
| `KeyError: 'weights'`, `KeyError: 'shard_index'` o `RuntimeError` en `load_state_dict` (`size mismatch`, `Unexpected key(s)`) | Master y workers con versiones distintas del código | Actualiza todas las máquinas (sección 2) |
| `ValueError: WORKER_HOSTS tiene workers repetidos` | La misma IP y puerto aparece dos veces | Revisa `echo $WORKER_HOSTS` |
| `ssh` se queda colgado sin conectar | Instancia apagada o IP pública cambiada | Comprueba su estado y refresca las IP (sección 0) |
| `curl .../health` no responde `OK` | MLflow todavía se instala o el servicio falló | `ssh -i $KEY ubuntu@$MLFLOW_PUB "systemctl status mlflow; sudo journalctl -u mlflow -n 30 --no-pager"` |
| La interfaz de MLflow dice "No traces" | Estás en la vista GenAI | Cambia a **Model training** |

## Apagar todo

Al final de cada sesión, `./mnist.sh down` detiene las instancias (el bucket S3 y los runs de MLflow se conservan). Al final del curso, elimina la infraestructura para no consumir créditos (master, workers y MLflow):

```bash
cd "$REPO/imageNet_aws/terraform"
terraform destroy
```

El bucket del dataset tiene `force_destroy = false`: vacíalo primero (`aws s3 rm --recursive $DATASET_URI`) o `destroy` fallará al borrarlo. Esto borra también los runs guardados en MLflow. Si quieres conservarlos, descárgalos antes desde la interfaz o copia `~/mlflow` de la instancia `mnist-mlflow` con `scp -r`.
