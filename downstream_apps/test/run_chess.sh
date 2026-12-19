#!/bin/sh
# Fine-tune Surya on one kind of target of the CHeSS project, evaluate it on the test set
# and score it on the grid and with the code of the U-Net of CHeSS (UNet.score).
# Every step that is done is skipped, and an interrupted training resumes: run it again.
#
# Usage, from the repository root:
#   sh downstream_apps/test/run_chess.sh <gpu> <targets dir> <target> [seed] [options of train_ch]
#   sh downstream_apps/test/run_chess.sh 0 ~/data/CHESS/Surya_targets/stride_c0.8 union
set -e
gpu=$1 targets=$2 target=$3 seed=${4:-42}
[ $# -ge 4 ] && shift 4 || shift 3
PYTHON=${PYTHON:-.venv/bin/python}
CHESS=${CHESS:-$HOME/dev/CHeSS}
PRECISION=${PRECISION:-16-mixed}   # bf16-mixed, as in the notebook, is emulated and slower on GPUs older than Ampere
EPOCHS=${EPOCHS:-20}
BATCH=${BATCH:-2}
LORA_OPTIONS=${LORA_OPTIONS:-}     # such as "--lora-rank 16 --lora-alpha 16": given to the training and to the prediction
TAG=${TAG:-}                       # added to the name of the run directory, to tell tunings apart
SCORE_OPTIONS=${SCORE_OPTIONS:-}   # options of UNet.score, such as --samples 60 for a reduced test set
set_name=$(basename $targets)
run=runs_chess/${set_name}_${target}${TAG}_s$seed
case $set_name in
    stride_c*) chess_target="--target $target --confidence ${set_name#stride_c}" ;;
    *) chess_target="--target acwe" ;;
esac
mkdir -p $run
export CUDA_VISIBLE_DEVICES=$gpu

if [ ! -f $run/time.json ]; then
    $PYTHON -m downstream_apps.test.train_ch --targets-dir $targets --target $target --seed $seed \
        --max-epochs $EPOCHS --batch-size $BATCH --precision $PRECISION --run-dir $run $LORA_OPTIONS "$@" >> $run/train.log 2>&1
fi
for criterion in val_iou val_loss; do
    out=$run/test_best-$criterion
    if [ ! -f $out/predictions.npz ]; then
        $PYTHON -m downstream_apps.test.predict_ch $run/best-$criterion.ckpt --targets-dir $targets --target $target \
            --split test --precision $PRECISION $LORA_OPTIONS --output-dir $out > $out.log 2>&1
    fi
    if [ ! -f $out/scored/scores.json ]; then
        (cd $CHESS && CUDA_VISIBLE_DEVICES= .venv/bin/python -m UNet.score $OLDPWD/$out/predictions.npz $chess_target \
            --split test --cache-dir runs/cache $SCORE_OPTIONS --output-dir $OLDPWD/$out/scored) >> $out.log 2>&1
    fi
    tail -n 3 $out.log
done
