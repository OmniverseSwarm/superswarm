"""Summarize a bench/results/*.jsonl file: accuracy by condition, process quality, and cost.

    python3 bench/analyze.py [results.jsonl]   (defaults to the newest file)
"""

import glob
import json
import os
import statistics as st
import sys
from collections import defaultdict

path = sys.argv[1] if len(sys.argv) > 1 else max(glob.glob("bench/results/*.jsonl"), key=os.path.getmtime)
rows = [json.loads(line) for line in open(path)]
events = sorted({r["event"] for r in rows})
conds = ["memory", "direct", "reasoned", "swarm"]


def mean(xs):
    xs = list(xs)
    return st.mean(xs) if xs else float("nan")


print(f"{path}: {len(events)} events\n")
print("Accuracy (share correct; 4 options, chance = 0.25)")
print(f"{'event':<16}{'cutoff':<8}" + "".join(f"{c:>10}" for c in conds) + "   swarm picks")
by = defaultdict(list)
for r in rows:
    by[(r["event"], r["condition"])].append(r)
for e in events:
    cutoff = next(r["cutoff"] for r in rows if r["event"] == e)
    cells = [mean(r["correct"] for r in by[(e, c)]) for c in conds]
    picks = "".join(r["pick"] for r in by[(e, "swarm")])
    ans = by[(e, "memory")][0]["answer"]
    print(f"{e:<16}{cutoff:<8}" + "".join(f"{x:>10.2f}" for x in cells) + f"   {picks} (answer {ans})")
overall = [mean(r["correct"] for r in rows if r["condition"] == c) for c in conds]
print(f"{'ALL':<24}" + "".join(f"{x:>10.2f}" for x in overall))
for cut in ("before", "after"):
    sub = [mean(r["correct"] for r in rows if r["condition"] == c and r["cutoff"] == cut) for c in conds]
    print(f"{'  cutoff ' + cut:<24}" + "".join(f"{x:>10.2f}" for x in sub))

swarm = [r for r in rows if r["condition"] == "swarm"]
reasoned = [r for r in rows if r["condition"] == "reasoned"]

# consistency: do repeated runs agree with each other?
def agreement(cond):
    vals = []
    for e in events:
        picks = [r["pick"] for r in by[(e, cond)]]
        if len(picks) > 1:
            vals.append(max(picks.count(p) for p in set(picks)) / len(picks))
    return mean(vals)

print(f"\nRun-to-run agreement (share of runs on the modal pick): reasoned {agreement('reasoned'):.2f}, swarm {agreement('swarm'):.2f}")
print(f"Swarm runs finished: {sum(r['status'] == 'Finished' for r in swarm)}/{len(swarm)}"
      f"  ({', '.join(sorted({str(r['error']) for r in swarm if r['status'] != 'Finished'}))})")

print("\nConversation quality (mean over swarm runs)")
for k in ("agents", "ticks", "sends", "waits", "errors", "echo_rate", "ack_rate", "evidence_rate", "figures", "ungrounded_figures"):
    print(f"  {k:<20}{mean(r['process'][k] for r in swarm):8.2f}")
figs = sum(r["process"]["figures"] for r in swarm)
ung = sum(r["process"]["ungrounded_figures"] for r in swarm)
print(f"  figures not found in the briefing: {ung}/{figs} = {ung / max(figs, 1):.2f}")

print("\nCost per run (mean)")
for name, rs in (("reasoned", reasoned), ("swarm", swarm)):
    c = [r["cost"] for r in rs]
    secs = mean(r["secs"] for r in rs)
    pt, gt = mean(x["prompt_tokens"] for x in c), mean(x["generated_tokens"] for x in c)
    pre, dec = mean(x["prefill_secs"] for x in c), mean(x["decode_secs"] for x in c)
    print(f"  {name:<9} {secs:7.1f}s wall  {mean(x['calls'] for x in c):6.1f} calls  {pt:9.0f} prompt tok  {gt:7.0f} generated tok"
          f"  prefill {pre:6.1f}s ({pt / max(pre, 1e-9):5.0f} tok/s)  decode {dec:6.1f}s ({gt / max(dec, 1e-9):5.1f} tok/s)")
c = [r["cost"] for r in swarm]
print(f"  swarm prompt:generated token ratio {sum(x['prompt_tokens'] for x in c) / max(sum(x['generated_tokens'] for x in c), 1):.1f} : 1")
