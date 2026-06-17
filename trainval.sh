#!/bin/bash

PHASE=$1  # train, eval

CFG_FILE="config_files/jhmdb/bdcp_e2e.yaml"

TEST_WEIGHT=${2:-'checkpoints/model_final.pth'}

eval "$(conda shell.bash hook)"

if [ $PHASE == 'train' ]
then
    python -m torch.distributed.launch --nproc_per_node=4 --master_port=2024 train_net.py \
        --config-file ${CFG_FILE} \
        --transfer \
        --no-head \
        --use-tfboard
elif [ $PHASE == 'eval' ]
then
    python -m torch.distributed.launch --nproc_per_node=4 --master_port=2405 test_net.py \
        --config-file ${CFG_FILE} \
        MODEL.WEIGHT ${TEST_WEIGHT}
fi

echo "${PHASE} finished!"
