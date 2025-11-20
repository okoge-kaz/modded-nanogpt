#!/bin/sh
#PBS -q rt_HF
#PBS -N nano-gpt
#PBS -l select=1:ncpus=192:ngpus=8
#PBS -l walltime=1:00:00
#PBS -j oe
#PBS -m n
#PBS -v USE_SSH=1
#PBS -koed
#PBS -V
#PBS -o outputs/nano-gpt/

cd $PBS_O_WORKDIR
mkdir -p outputs/nano-gpt/

echo "Nodes allocated to this job:"
cat $PBS_NODEFILE

source /etc/profile.d/modules.sh
module use /home/acf15649kv/modules/modulefiles

module load cuda/12.9.1
module load cudnn/9.10.2
module load nccl/2.27.5-cuda12.9
module load hpcx/2.23.0

source .venv/bin/activate

torchrun \
  --standalone \
  --nproc_per_node=8 \
  train_gpt.py
