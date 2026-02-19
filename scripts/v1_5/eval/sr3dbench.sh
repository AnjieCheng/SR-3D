#!/bin/bash
# Requires SR3D_VIDEO_ROOT environment variable to be set
# export SR3D_VIDEO_ROOT="/path/to/SR-3D-Data"

CKPT=$1

MODEL_PATH=${CKPT}
MODEL_NAME=$(basename $MODEL_PATH)
echo $MODEL_PATH
CONV_MODE=auto
if [ "$#" -ge 2 ]; then
    CONV_MODE="$2"
fi

NPROC_PER_NODE=${NPROC_PER_NODE:-$(nvidia-smi -L | wc -l)}
OUTPUT_DIR=${OUTPUT_DIR:-"runs/eval/$MODEL_NAME/sr3dbench"}
GENERATION_CONFIG='{"max_new_tokens": 32, "do_sample": false}'

torchrun --nproc-per-node=$NPROC_PER_NODE \
    llava/eval/spatial/model_sr3dbench.py \
    --model-path $MODEL_PATH \
    --question-file ${SR3D_VIDEO_ROOT}/svila_processed/sr3d_bench_final_3d.json \
    --video-folder ${SR3D_VIDEO_ROOT}/ \
    --conv-mode $CONV_MODE \
    --generation-config "$GENERATION_CONFIG" \
    --output-dir $OUTPUT_DIR
