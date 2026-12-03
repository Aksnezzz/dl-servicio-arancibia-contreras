#!/bin/bash
# Autoriza la IP pública actual (por HTTPS y por HTTP, cada una /32) en el puerto 8000 del Security Group,
# sin recrear la instancia. Útil al cambiar de red (por ejemplo, el día de la defensa).
# Uso: bash deploy/autorizar_ip.sh           (agrega las IPs actuales a las ya autorizadas)
#      bash deploy/autorizar_ip.sh --solo    (deja SOLO las IPs actuales)
set -euo pipefail
export AWS_DEFAULT_REGION="${AWS_DEFAULT_REGION:-us-east-1}"
SG=$(aws ec2 describe-security-groups --filters Name=group-name,Values=clasificador-prendas-sg \
     --query 'SecurityGroups[0].GroupId' --output text)
if [ "${1:-}" = "--solo" ]; then
  VIEJAS=$(aws ec2 describe-security-groups --group-ids "$SG" --query 'SecurityGroups[0].IpPermissions' --output json)
  [ "$(echo "$VIEJAS" | tr -d '[:space:]')" != "[]" ] && \
    aws ec2 revoke-security-group-ingress --group-id "$SG" --ip-permissions "$VIEJAS" >/dev/null
fi
for ip in $( (curl -s https://checkip.amazonaws.com; curl -s http://checkip.amazonaws.com; \
              curl -s http://checkip.amazonaws.com) | tr -d '\r' | grep -E '^[0-9.]+$' | sort -u); do
  aws ec2 authorize-security-group-ingress --group-id "$SG" --protocol tcp --port 8000 \
      --cidr "$ip/32" >/dev/null 2>&1 && echo "autorizada $ip/32" || echo "$ip/32 ya estaba autorizada"
done
aws ec2 describe-security-groups --group-ids "$SG" \
    --query 'SecurityGroups[0].IpPermissions[].IpRanges[].CidrIp' --output text
