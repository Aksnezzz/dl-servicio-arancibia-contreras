#!/bin/bash
# Script "user data" de EC2 (Amazon Linux 2023): se ejecuta solo al crear la instancia.
# Instala Docker, clona el repositorio, construye la imagen y levanta el servicio en el puerto 8000.
# Tiempo medido: ver README (meta CA6: < 10 min desde cero).
# Log de este script en la instancia: /var/log/user-data.log
set -euxo pipefail
exec > >(tee /var/log/user-data.log) 2>&1

REPO="https://github.com/Aksnezzz/dl-servicio-arancibia-contreras.git"
RAMA="${RAMA:-main}"

dnf install -y docker git
systemctl enable --now docker

git clone --depth 1 --branch "$RAMA" "$REPO" /opt/servicio
cd /opt/servicio
docker build -t clasificador-prendas .
mkdir -p /var/log/servicio && chown 1000:1000 /var/log/servicio
docker run -d --name servicio --restart unless-stopped -p 8000:8000 \
  --memory=4g --cpus=2 -e LOG_FILE=/logs/peticiones.log -v /var/log/servicio:/logs \
  clasificador-prendas

until curl -sf localhost:8000/health; do sleep 1; done
echo "SERVICIO_LISTO $(date -Is)"
