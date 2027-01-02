#!/bin/bash
# Run every experiment of one paper table (or all), N at a time, skipping runs that already finished.
# usage (from the repo root): bash revision_2026_12/reproduce/run_all.sh [TABLE|all] [N_PARALLEL] [OUT]
#   TABLE is the first column of experiments.tsv: main_road, main_wind, main_london, main_beijing, main_germany, ablation_road, ablation_wind, appendix_melbourne
set -uo pipefail
T=${1:-all}; N=${2:-4}; OUT=${3:-revision_2026_12/results/reproduce}
H=$(dirname "$0"); mkdir -p $OUT/logs
grep -v '^#' $H/experiments.tsv | awk -v t="$T" '$1==t || t=="all" {print $2, $3, $4}' | sort -u |
  xargs -P "$N" -L 1 bash -c 'bash '"$H"'/run.sh "$0" "$1" "$2" '"$OUT"' > '"$OUT"'/logs/$0_$1_$2.txt 2>&1 || echo "FAILED $0 $1 $2"'
python3 $H/make_tables.py --root $OUT --out $OUT/rev_tables_adapter.tex; python3 $H/make_ablation_table.py $OUT $OUT/rev_tables_ablation.tex; python3 $H/make_main_table.py --root $OUT --out $OUT/rev_table_main.tex; python3 $H/make_full_table.py --root $OUT --out $OUT/rev_tables_full.tex; python3 $H/make_ablation_table.py $OUT $OUT/rev_tables_ablation_wind.tex windd
