#!/bin/bash
# Train and score one experiment exactly as in the revision (stride 32, patience 10, safety cap 200).
# usage (from the repo root): bash revision_2026_12/reproduce/run.sh DATASET MODEL SEED [OUT]
#   DATASET  trafficd | windd | airqd | londond | elecde | elecno2 | pedmel
#   MODEL    see experiments.tsv (e.g. LT_structured_films, VRNN, GRU, LT_structured_abl_z4)
#   OUT      results root, default revision_2026_12/results/reproduce
# Needs: LT_ORIG (Haq's original LatentTrack code: trainer, configs), LT_FILTER_DATA and, for elecde/elecno2, LT_ELEC_DATA.
set -euo pipefail
DS=$1; M=$2; S=$3; OUT=${4:-revision_2026_12/results/reproduce}
: "${LT_ORIG:?set LT_ORIG to the original LatentTrack code folder, see README}"
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1} MKL_NUM_THREADS=${MKL_NUM_THREADS:-1}
D=$OUT/$DS/$M/seed_$S
if [ ! -f $D/final_test.json ]; then
  # --resume continues from model_latest.pt / history.json if a run was interrupted
  python3 revision_2026_12/scripts/filter_train.py --ds $DS --model $M --seed $S \
    --stride_state 32 --cap 200 --patience 10 --out $OUT --resume
fi
# Test scoring on measured hours only (missing target hours are left out); writes calib_test_scored.json
[ -f $D/calib_test_scored.json ] || python3 revision_2026_12/scripts/rescore_filter.py --ds $DS --model $M --seed $S --K_eval 100 --out $OUT
python3 -c "import json;C=json.load(open('$D/calib_test_scored.json'));print('$DS $M seed $S: test NLL %.3f CRPS %.4f MSE %.4f calib err %.3f'%(C['nll_mean'],C['crps_mean'],C['mse_mean'],C['calib_err']))"
