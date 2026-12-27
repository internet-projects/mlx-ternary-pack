# Comparison kernels, scripts and results

Material for the report [*When Does Packing Ternary Weights Pay Off? Dense and Mixture-of-Experts Models on Apple Silicon*](https://doi.org/10.5281/zenodo.25680871) (Paris Michalas, December 2026). It is not part of the installed package.

All measurements are from one machine: a MacBook Pro with an M5 Max (40 GPU cores, 128 GB), macOS 26.7.3, MLX 0.33.0 and mlx-lm 0.32.2.

| Folder | Content |
|---|---|
| `kernels/` | The formats that the report compares: digits in floating point, two bit planes, BITCOS (dense and expert layers) and the read-only kernel, with their tests and benchmarks |
| `scripts/` | The scripts behind the other tables. `run_all.sh` lists every command, `models.tsv` every model with its revision |
| `raw/` | The output of the runs, as JSON and logs |
| `results/tables.json` | All values of the tables, with minimum and maximum where they were kept |

## Which script made which table

| Report | Script |
|---|---|
| Table 2, dense kernels | `scripts/kernels.py` |
| Table 3 and Figure 2, formats | `kernels/bench_formats.py`, then `scripts/a2_types.py` for the matched 2-bit baseline |
| Table 4, formats in whole models | `kernels/bench_model_formats.py`, `scripts/f_fair.py` |
| Table 5 and Section 7, expert layers | `scripts/moe_block.py`, `kernels/bench_moe_formats.py`, `scripts/maple_split.py` |
| Table 6, speed | `scripts/speed.py` (as published), `scripts/e_turn.py` (matched), `scripts/d_types.py` (cast scales) |
| Table 7, version 0.3.0 | `bench/bench_v3.py` in this repository |
| Table 8, memory | `scripts/mem.py` |
| Table 9 and Section 10, agreement and zeros | `scripts/agree.py`, `scripts/maple_check.py`, `scripts/maple_layers.py` |

`python scripts/report.py` prints most tables again from `raw/`. It needs neither a GPU nor a model.

## Run it

Apart from Table 7, everything was measured with version 0.2.0 of the package and must run against it. Later versions choose other kernels.

```bash
git clone https://github.com/internet-projects/mlx-ternary-pack && cd mlx-ternary-pack
git worktree add ../pack-0.2.0 v0.2.0
KIT=$PWD/../pack-0.2.0 MODELS=/path/to/models paper/scripts/run_all.sh kernels formats
```

The formats alone need no model:

```bash
cd paper/kernels
PYTHONPATH=../../../pack-0.2.0:../../../pack-0.2.0/bench python bench_formats.py out.json
```

`agree.py` and the two Maple scripts read two public texts, which `make_text.py` builds from WikiText-2 (test split) and HumanEval. The texts used here have these SHA-256 values: wiki `ac920fb62f040e73d75b89e7a3d99cb26891ad3fd7a36e9acd1791d03ff3befe`, code `1a7431d3e64d605f68fdda30e14dacbd89cde1bd2ab5738220a3625cd2073e59`.

## Good to know

- `run_all.sh` was written for this folder from the original run scripts and has not been run from start to end in this form.
- The BITCOS kernel is our own Metal version, not that of the format's authors.
- `raw/formats/formats.json` also holds steps of four tokens. Our kernels for bit planes and BITCOS are 10 to 16 times slower there than at two tokens. That is a defect of these kernels, not a property of the formats, so the report leaves these rows out.
- Swift Bonsai 2 is published as GGUF. We converted it to an MLX 2-bit folder first, from the revision in `models.tsv`. That converter is not included here.
- Ternel ran from its own model file, unchanged (SHA-256 `0123aab234bfc62cb71bb621c0e8e64a6a6550fcb6e2dfd2a3654fadd56c0745`), and PrismML's llama.cpp fork at commit `30256a29`. Their code is not included.
- The files ending in `-tf32off` were run with `MLX_ENABLE_TF32=0`.
- In `raw/v0.3.0`, `.v3` and `.v4` are two sessions of the same night. The logs named `judge-b` hold the runs of Bonsai 8B and 27B with the other setting for one token. Rows starting with `old` in `dense3.json` belong to a kernel version that was never released.
- Times from different sessions differ by more than the spread within one session. Compare ratios within a session.

The code is under the licence of this repository (Apache-2.0).
