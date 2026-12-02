#!/bin/bash
# Termina la instancia creada por desplegar_ec2.sh (para no gastar créditos del Learner Lab).
set -euo pipefail
export AWS_DEFAULT_REGION="${AWS_DEFAULT_REGION:-us-east-1}"
cd "$(dirname "$0")/.."
ID=${1:-$(cat deploy/.instancia)}
aws ec2 terminate-instances --instance-ids "$ID" --query 'TerminatingInstances[0].CurrentState.Name' --output text
rm -f deploy/.instancia
