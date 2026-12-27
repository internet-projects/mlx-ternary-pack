"""report.py [DIR] > TABLES.txt   Builds the result tables from the raw files in DIR (default ../raw; ../out holds the files of run_all.sh). Needs no GPU and no model."""
import json, os, statistics as S, sys
R = os.path.join(sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "raw"), "")
B, F = R + "bench/", R + "formats/"; J = lambda p: json.load(open(p)); o = []; P = o.append
f = lambda v: f"{S.median(v):.1f} [{min(v):.1f}, {max(v):.1f}] n{len(v)}"
P("T1 SINGLE DENSE PRODUCTS, repeated chain, us per product, median [min, max], n7. Scales BF16 for stock2.")
k = J(B + "kernels.json")["us_per_product"]; names = list(k["1"]); P("tokens | " + " | ".join(names))
for m in k: P(m + " | " + " | ".join(f"{k[m][n]['median']} [{k[m][n]['min']}, {k[m][n]['max']}]" if n in k[m] else "not run" for n in names))
P("\nT2 SINGLE PRODUCTS, FORMATS (A2), us, n11 rounds of 25"); t = J(F + "a2-types.json")["timing"]; byn = {}
for r in t: byn.setdefault(r["name"], {})[r["m"]] = r["us"]
P("set | 1 token | 2 tokens")
for n, d in byn.items(): P(f"{n} | {f(d[1])} | {f(d[2]) if 2 in d else '-'}")
P("\nT3 EXPERT BLOCKS, ms per block, median, n5, shipped setting [2,4,1,tg]"); d = J(B + "moe-block.json")["ms_per_block"]
for n, rows in d.items():
    P(n + ": tokens / pairs | 2-bit | packed kernel | expanded")
    for r in rows: P(f"{r['tokens']} / {r['pairs']} | {r['stock']:.3f} | {r['kernel']:.3f} | {r['expand']:.3f}")
P("\nT4 EXPERT BLOCKS WITH REAL SHARES OF ZEROS, ms, median [min, max], n7"); d = J(F + "moe_blocks.json")
for n, v in d.items():
    P(f"{n}, zeros {v['zeros']}, BITCOS setting {v['knobs']}: tokens | 2-bit | packed | BITCOS")
    for r in v["rows"]: P(f"{r['tokens']} | " + " | ".join(f"{S.median(r['ms'][x]):.3f} [{min(r['ms'][x]):.3f}, {max(r['ms'][x]):.3f}]" for x in ("mlx2", "p5", "bitcos")))
order = "bonsai-1.7b bonsai-4b bonsai-8b bonsai-27b bonsai2-2b bonsai2-4b bonsai2-9b bonsai2-27b bonsai2.5-27b swift loyal bitnet-2b4t maple nemotron".split()
P("\nT5 WHOLE MODELS, separate processes, n3, no pauses: decode median [min, max] | prompt | peak GB | weights GB")
for n in order:
    for m in ("stock", "small", "fast", "stock-fp32", "stock-bf16", "ternel"):
        p = f"{B}speed-{n}-{m}.json"
        if os.path.exists(p): r = J(p); P(f"{n} {m} | {r['decode']} [{r['decode_min']}, {r['decode_max']}] | {r['prefill']} | {r['peak_gb']} | {r['weights_gb']}")
P("\nT6 FAIR 2-BIT AGAINST PACKED, IN TURN, decode; prompt; * = 15 s pause before every run")
for n in order:
    p, s = f"{F}rest-turn-{n}.json", "*"
    if not os.path.exists(p): p, s = f"{F}turn-{n}.json", ""
    if not os.path.exists(p): continue
    r = J(p); a, b = ([y for _, y in r["runs"][x]] for x in ("fair2", "small")); q = [S.median([y for y, _ in r["runs"][x]]) for x in ("fair2", "small")]
    P(f"{n}{s} | {f(a)} | {f(b)} | {100 * (S.median(b) / S.median(a) - 1):+.1f}% | prompt {q[0]:.0f} / {q[1]:.0f} | cast: {', '.join(r['casts']) or 'none'} | same tokens {r['first_same']}/{len(r['tokens']['small'])}")
P("\nT7 2-BIT AS PUBLISHED AGAINST SCALES CAST TO FP32 (D), in turn, no pauses")
for n in order:
    p = f"{F}types-{n}.json"
    if os.path.exists(p) and "runs" in (r := J(p)):
        a, b = ([y for _, y in r["runs"][x]] for x in ("published", "cast")); P(f"{n} | {f(a)} | {f(b)} | {100 * (S.median(b) / S.median(a) - 1):+.1f}% | {r['extra_gb']} GB more | exact {r['exact']} | same tokens {r['first_same']}/{r['generated']}")
P("\nT8 FORMATS IN WHOLE DENSE MODELS, decode, in turn; * = 15 s pause")
for n, p in (("bitnet-2b4t", "bitnet"), ("bonsai-8b*", "rest-formats-bonsai-8b"), ("bonsai-27b*", "rest-formats-bonsai-27b"), ("loyal*", "rest-formats-loyal"), ("bonsai2-9b* (2-bit with FP32 scales)", "rest-formats-bonsai2-9b")):
    r = J(F + p + ".json"); ref = S.median(r["runs"]["mlx2"]); P(f"{n}, zeros {100 * r['zeros']:.1f}%, bits " + ", ".join(f"{a} {b:.3f}" for a, b in r["bits"].items()))
    for x, v in r["runs"].items():
        same = next((i for i, (a, b) in enumerate(zip(r["tokens"]["mlx2"], r["tokens"][x])) if a != b), len(r["tokens"][x])); P(f"  {x} | {f(v)} | {S.median(v) / ref:.3f} | same tokens {same}/{len(r['tokens'][x])}")
P("\nT9 FORMATS IN WHOLE MOE MODELS, decode, in turn; * = 15 s pause")
for n, p in (("maple*", "rest-maple/moe_model_maple"), ("nemotron", "moe_model_nemotron")):
    r = J(F + p + ".json"); P(f"{n}, layers {r['layers']}, BITCOS setting {r['knobs']}")
    for x, v in r["runs"].items(): P(f"  {x} | {f(v)}")
P("\nT10 LLAMA.CPP 30256a29, Ternary Bonsai 2.5 27B, mean, sd, n3")
for q in ("PTQ1_0", "PQ2_0"):
    a, b = (J(f"{B}llama-{q}-{x}.json")[0] for x in ("decode", "prompt")); P(f"{q} | decode {a['avg_ts']:.1f} sd {a['stddev_ts']:.2f} | prompt {b['avg_ts']:.1f} sd {b['stddev_ts']:.2f}")
P("\nT11 AGREEMENT AND ZEROS: same top token as 2-bit, one token per step | control = 2-bit in steps of 512 | small | fast (1,024 tokens) | largest logit difference control / small | zeros | BITCOS code bits")
for n in order:
    r = J(f"{B}agree-{n}.json"); P(f"{n} | {r['control_stock_512']['top1_pct']} | {r['small']['top1_pct']} | {r['fast']['top1_pct']} | {r['control_stock_512']['max_logit_diff']} / {r['small']['max_logit_diff']} | {100 * r['zeros']['fraction']:.2f}% of {r['zeros']['weights'] / 1e9:.2f}e9 | {r['zeros']['bitcos_code_bits']}")
P("\nT12 MAPLE, 2,048 tokens, steps of 1 against 512, MLX_ENABLE_TF32=0"); r = J(F + "maple-check-tf32off.json")
for x in ("bf16 1 against 512", "bf16 2 against 512", "bf16 1 against 2", "fp32 1 against 512", "bf16 experts 1/512", "fp32 experts 1/512"): P(f"{x} | {({a: b for a, b in r[x].items() if a != 'by_position_128'})}")
c = J(F + "formats.json")["check"]; P(f"\nCHECKS: formats {sum(x['ok'] for x in c)}/{len(c)}")
print("\n".join(o))
