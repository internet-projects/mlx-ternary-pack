#!/bin/bash
# The commands behind the tables. One model and one process at a time, on an idle machine.
#   KIT     source folder of mlx-ternary-pack 0.2.0 (tag v0.2.0), used for the paper's tables
#   MODELS  folder with the models of models.tsv
#   TEXT    folder with wiki.txt and code.txt (see make_text.py)
#   LLAMA   llama-bench of PrismML's llama.cpp fork, commit 30256a29
# usage: run_all.sh PART...   parts: kernels moe speed scales turn types formats formats-moe agree maple ternel llama mem
set -e; : "${KIT:?}" "${MODELS:?}"; H=$(cd "$(dirname "$0")" && pwd); cd "$H"; O=${OUT:-$H/../out}; B=$O/bench F=$O/formats M=$O/mem; mkdir -p "$B" "$F/rest-maple" "$M"; PY=${PY:-python}; export TEXT
export PYTHONPATH=$H:$H/../kernels:$KIT:$KIT/bench LOAD='{"trust_remote_code": true}'; K=$H/../kernels
dir() { echo "$MODELS/$(awk -F'\t' -v n="$1" '$1==n{print $2}' models.tsv)"; }
DENSE="bonsai-1.7b bonsai-4b bonsai-8b bonsai-27b bonsai2-2b bonsai2-4b bonsai2-9b bonsai2-27b bonsai2.5-27b bitnet-2b4t loyal swift"
reps() { case $1 in *27b|loyal|swift) echo 5 ;; *) echo 3 ;; esac; }
for part; do case $part in
 kernels) $PY kernels.py $B/kernels.json 7 ;;
 moe) $PY moe_block.py $B/moe-block.json ;;
 speed) for n in $DENSE maple nemotron; do for m in stock small fast; do $PY speed.py $n "$(dir $n)" $m $B/speed-$n-$m.json; done; done ;;
 scales) for m in stock-fp32 stock-bf16; do $PY speed.py nemotron "$(dir nemotron)" $m $B/speed-nemotron-$m.json; done ;;
 turn) # rested.py = 15 s pause before every generation (files rest-*); limits.py = the same without a pause
   for n in $DENSE maple nemotron; do [ $n = bitnet-2b4t ] || $PY limits.py e_turn.py $n "$(dir $n)" $F/turn-$n.json $(reps $n); done
   for n in swift bonsai2-27b bonsai2.5-27b bonsai-27b loyal; do $PY rested.py e_turn.py $n "$(dir $n)" $F/rest-turn-$n.json 5; done ;;
 types) for n in $DENSE; do $PY limits.py d_types.py $n "$(dir $n)" $F/types-$n.json $(reps $n); done ;;
 formats) $PY limits.py $K/bench_formats.py $F/formats.json; $PY limits.py a2_types.py $F/a2-types.json $F/formats.json
   for n in bonsai-8b loyal bonsai-27b; do $PY limits.py $K/bench_model_formats.py "$(dir $n)" $F/$n.json $F/formats.json
     $PY rested.py $K/bench_model_formats.py "$(dir $n)" $F/rest-formats-$n.json $F/formats.json; done
   $PY limits.py $K/bench_model_formats.py "$(dir bitnet-2b4t)" $F/bitnet.json $F/formats.json
   $PY rested.py f_fair.py "$(dir bonsai2-9b)" $F/rest-formats-bonsai2-9b.json $F/formats.json ;;
 formats-moe) $PY limits.py $K/bench_moe_formats.py $F; for n in maple nemotron; do $PY limits.py $K/bench_moe_formats.py $F "$(dir $n)"; done
   $PY rested.py maple_split.py $F/rest-maple "$(dir maple)" ;;
 agree) for n in $DENSE maple nemotron; do $PY agree.py $n "$(dir $n)" $B/agree-$n.json 4096; done ;;
 maple) # files *-tf32off: the same with MLX_ENABLE_TF32=0
   $PY limits.py maple_check.py "$(dir maple)" $F/maple-check.json; $PY limits.py maple_layers.py "$(dir maple)" $F/maple-layers.json ;;
 ternel) # Ternel's own model file, unchanged, without network
   sandbox-exec -p '(version 1)(allow default)(deny network*)' $PY speed.py bonsai-27b "$(dir ternel)" ternel $B/speed-bonsai-27b-ternel.json ;;
 llama) for q in PTQ1_0 PQ2_0; do g="$(dir gguf)/Ternary-Bonsai-2.5-27B-$q.gguf"
   "$LLAMA" -m "$g" -ngl 99 -fa on -p 2048 -n 0 -r 3 -o json > $B/llama-$q-prompt.json
   "$LLAMA" -m "$g" -ngl 99 -fa on -p 0 -n 200 -d 2048 -r 3 -o json > $B/llama-$q-decode.json; done ;;
 mem) # peak footprint = "peak memory footprint" of /usr/bin/time -l; every run twice
   for x in 27B 2.5-27B; do $PY -m mlx_ternary_pack.cli repack "$MODELS/Ternary-Bonsai-$x-mlx-2bit" $M/packed-$x; done
   t() { local o=$1; shift; /usr/bin/time -l "$@" > $M/$o.$REP.txt 2>&1; }
   m() { t $1 env MLX_TERNARY_MODE=$2 $PY mem.py "$3" $4 $5 $M/$1.$REP.json; }
   for REP in 1 2; do for b in "b27 27B" "b25 2.5-27B"; do set -- $b; two="$MODELS/Ternary-Bonsai-$2-mlx-2bit"
       m $1-2bit "" "$two" 2048 2048; m $1-small small $M/packed-$2 2048 2048; m $1-fast fast $M/packed-$2 2048 2048; m $1-small-step512 small $M/packed-$2 2048 512; done
     m b27-ternel "" "$(dir ternel)" 2048 2048; m b27-2bit-step512 "" "$MODELS/Ternary-Bonsai-27B-mlx-2bit" 2048 512
     for c in 512 8192; do m b27-2bit-c$c "" "$MODELS/Ternary-Bonsai-27B-mlx-2bit" $c 2048; m b27-small-c$c small $M/packed-27B $c 2048; done
     for q in PTQ1_0 PQ2_0; do for l in "nommap none" "default auto"; do set -- $l
       t b25-llama-$q-$1 "$LLAMA" -m "$(dir gguf)/Ternary-Bonsai-2.5-27B-$q.gguf" -ngl 99 -fa on -p 0 -n 0 -pg 2048,200 -r 1 -lm $2 -v -o json; done; done; done ;;
 *) echo "unknown part: $part"; exit 2 ;; esac; done
