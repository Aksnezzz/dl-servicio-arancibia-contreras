#!/bin/bash
# Despliega el servicio en EC2 (AWS Academy Learner Lab) con el AWS CLI.
#
# Requisitos: Learner Lab iniciado y credenciales del CLI copiadas desde "AWS Details" a ~/.aws/credentials
# (nunca al repositorio). Uso:  bash deploy/desplegar_ec2.sh            (rama main)
#                               RAMA=otra-rama bash deploy/desplegar_ec2.sh
#
# Crea: un Security Group que abre SOLO el puerto 8000 y SOLO para la IP pública de quien ejecuta el script
# (sin SSH), y una instancia t3.medium (2 vCPU, 4 GB: el hardware del cliente) con deploy/user-data.sh.
set -euo pipefail
export AWS_DEFAULT_REGION="${AWS_DEFAULT_REGION:-us-east-1}"
cd "$(dirname "$0")/.."

TIPO="${TIPO:-t3.medium}"
SG_NOMBRE="clasificador-prendas-sg"
INICIO=$(date +%s)

MI_IP=$(curl -s https://checkip.amazonaws.com | tr -d '[:space:]')
echo "IP autorizada: $MI_IP/32"

VPC=$(aws ec2 describe-vpcs --filters Name=is-default,Values=true --query 'Vpcs[0].VpcId' --output text)
SG=$(aws ec2 describe-security-groups --filters Name=group-name,Values=$SG_NOMBRE Name=vpc-id,Values="$VPC" \
     --query 'SecurityGroups[0].GroupId' --output text)
if [ "$SG" = "None" ]; then
  SG=$(aws ec2 create-security-group --group-name $SG_NOMBRE --vpc-id "$VPC" \
       --description "Clasificador de prendas: puerto 8000 solo desde la IP del equipo" --query GroupId --output text)
fi
# Deja como única regla de entrada el puerto 8000 desde la IP actual.
VIEJAS=$(aws ec2 describe-security-groups --group-ids "$SG" --query 'SecurityGroups[0].IpPermissions' --output json)
[ "$VIEJAS" != "[]" ] && aws ec2 revoke-security-group-ingress --group-id "$SG" --ip-permissions "$VIEJAS" >/dev/null
aws ec2 authorize-security-group-ingress --group-id "$SG" --protocol tcp --port 8000 --cidr "$MI_IP/32" >/dev/null

AMI=$(aws ssm get-parameter --name /aws/service/ami-amazon-linux-latest/al2023-ami-kernel-default-x86_64 \
      --query Parameter.Value --output text 2>/dev/null || \
      aws ec2 describe-images --owners amazon --filters "Name=name,Values=al2023-ami-2023*-x86_64" \
      --query 'sort_by(Images,&CreationDate)[-1].ImageId' --output text)

USERDATA=$(mktemp)
sed "s/^RAMA=.*/RAMA=\"${RAMA:-main}\"/" deploy/user-data.sh > "$USERDATA"

ID=$(aws ec2 run-instances --image-id "$AMI" --instance-type "$TIPO" --security-group-ids "$SG" \
     --user-data "file://$USERDATA" \
     --tag-specifications 'ResourceType=instance,Tags=[{Key=Name,Value=clasificador-prendas}]' \
     --query 'Instances[0].InstanceId' --output text)
echo "Instancia $ID ($TIPO, $AMI) creada; esperando IP..."
aws ec2 wait instance-running --instance-ids "$ID"
IP=$(aws ec2 describe-instances --instance-ids "$ID" --query 'Reservations[0].Instances[0].PublicIpAddress' --output text)
echo "IP pública: $IP. Esperando a que el servicio responda (instala Docker y construye la imagen)..."
until curl -sf --max-time 3 "http://$IP:8000/health" >/dev/null; do sleep 5; printf "."; done
echo
curl -s "http://$IP:8000/health"; echo
echo "Servicio listo en http://$IP:8000 en $(( $(date +%s) - INICIO )) s desde cero."
echo "$ID" > deploy/.instancia
echo "Para detenerla al terminar: bash deploy/terminar_ec2.sh"
