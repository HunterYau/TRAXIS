#!/usr/bin/env bash
# Version 2 experiments, one command at a time. Finished steps are skipped, so run it again after any stop.
#   bash adaptive_ai/followup.sh train | compare
# Exit code 75 = the guard stopped (another GPU job, or too little RAM). Nothing else is ever stopped by this script.
cd "$(dirname "$0")/.." || exit 1
PY=${PY:-../ai-reconstruction-v2/reconstruction_ai/.env-gpu/Scripts/python.exe}
mkdir -p adaptive_ai/runs/v2
step() { echo "$(date +%H:%M:%S) $*"; "$PY" -B -W ignore -m "$@" >> adaptive_ai/runs/v2/log.txt 2>&1; c=$?; [ $c = 0 ] || { echo "stopped with code $c at: $*"; tail -3 adaptive_ai/runs/v2/log.txt; exit $c; }; }
collect() { step adaptive_ai.train collect --round "$@"; }
fit() { local n=$1; shift; [ -f "adaptive_ai/results/fit_$n.json" ] || step adaptive_ai.train fit --name "$n" --no-final "$@"; }
seeds() { local n=$1; shift; for s in 0 1 2; do fit "${n}_s$s" --seed $s "$@"; done; [ -f "adaptive_ai/results/fit_${n}_avg.json" ] || step adaptive_ai.train average --of "${n}_s0" "${n}_s1" "${n}_s2" --name "${n}_avg"; }
A="train"; AB="train train_b"; ABC="train train_b train_c"

train() {
  # one clean recipe, 160 plates: no DAgger, one round, two rounds
  collect a0 --splits $A;                       seeds nodagger --rounds a0
  collect a1 --splits $A --model nodagger_s0;   seeds dagger1 --rounds a0 a1
  collect a2 --splits $A --model dagger1_s0;    seeds base --rounds a0 a1 a2
  # retrained without reverses
  fit nr0_s0 --rounds a0 --seed 0 --no-reverses;     collect n1 --splits $A --model nr0_s0
  fit nr1_s0 --rounds a0 n1 --seed 0 --no-reverses;  collect n2 --splits $A --model nr1_s0
  seeds norev --rounds a0 n1 n2 --no-reverses
  # parts removed: symmetry; DAgger but with as many sample points
  seeds nosym --rounds a0 a1 a2 --no-symmetry
  collect a0x --splits $A;                      seeds nodagger_big --rounds a0 a0x
  # 2 and 4 times as many plates, each with its own two DAgger rounds
  collect b0 --splits train_b
  fit x2r0_s0 --rounds a0 b0 --seed 0;          collect x2r1 --splits $AB --model x2r0_s0
  fit x2r1_s0 --rounds a0 b0 x2r1 --seed 0;     collect x2r2 --splits $AB --model x2r1_s0
  seeds plates2x --rounds a0 b0 x2r1 x2r2
  collect c0 --splits train_c
  fit x4r0_s0 --rounds a0 b0 c0 --seed 0;       collect x4r1 --splits $ABC --model x4r0_s0
  fit x4r1_s0 --rounds a0 b0 c0 x4r1 --seed 0;  collect x4r2 --splits $ABC --model x4r1_s0
  seeds plates4x --rounds a0 b0 c0 x4r1 x4r2
  # no fixed start: the selector also chooses the first two measurements
  collect s0 --splits $A --start 0
  fit s0_s0 --rounds s0 --seed 0 --start 0;     collect s1 --splits $A --start 0 --model s0_s0
  fit s1_s0 --rounds s0 s1 --seed 0 --start 0;  collect s2 --splits $A --start 0 --model s1_s0
  seeds nostart --rounds s0 s1 s2 --start 0
}

compare() {
  step adaptive_ai.compare validation2 --methods "random" "random without reverses" "same start, then random" "fixed list" "uncertainty rule"
  step adaptive_ai.compare validation2 --models d2_s0 d2_s1 d2_s2 d2_avg d2_s0+blocked d2_s1+blocked d2_s2+blocked d2_avg+blocked
  for n in base norev; do step adaptive_ai.compare validation2 --models ${n}_s0 ${n}_s1 ${n}_s2 ${n}_avg; done
  step adaptive_ai.compare validation2 --models base_s0+blocked base_s1+blocked base_s2+blocked base_avg+blocked
  for n in nodagger nodagger_big dagger1 nosym nostart plates2x plates4x; do step adaptive_ai.compare validation2 --models ${n}_s0 ${n}_s1 ${n}_s2 ${n}_avg; done
  step adaptive_ai.compare validation2 --methods oracle
}
"$@"
echo "$(date +%H:%M:%S) finished: $*"
