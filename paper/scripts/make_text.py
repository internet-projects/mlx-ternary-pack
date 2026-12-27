"""make_text.py SRC_DIR OUT_DIR   wiki.txt and code.txt for agree.py, maple_check.py and maple_layers.py, from two public files in SRC_DIR:
wiki.test.raw (WikiText-2 raw, test split) and HumanEval.jsonl.gz (OpenAI HumanEval). Prints length and SHA-256 of each text."""
import gzip, hashlib, json, pathlib, sys
S, O = map(pathlib.Path, sys.argv[1:3]); O.mkdir(parents=True, exist_ok=True)
wiki = (S / "wiki.test.raw").read_text("utf-8")[:130_000]
rows = [json.loads(l) for l in gzip.open(S / "HumanEval.jsonl.gz", "rt", encoding="utf-8")]; code, k = [], 0
for r in rows:
    if "is_happy" in r["prompt"]: continue
    t = r["prompt"] + r["canonical_solution"] + r["test"].rstrip(); code.append(t); k += len(t) + 2
    if k >= 120_000: break
for name, t in (("wiki", wiki), ("code", "\n\n".join(code) + "\n")):
    (O / f"{name}.txt").write_text(t, "utf-8"); print(name, len(t), hashlib.sha256(t.encode()).hexdigest())
