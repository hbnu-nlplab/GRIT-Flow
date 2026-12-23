"""Run a tool-based baseline on the canonical test split and score it with the
InstructOSM evaluator.

usage:
  BASELINE_API_KEY=... python baselines/run.py --method gti|codegraph --out DIR [--per-cell K] [--offline]

--per-cell K   take the first K test samples of each (graph_id, type) cell (pilot)
--offline      do not call the LLM; use a stub that exercises the tool paths
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path[:0] = [str(HERE), str(REPO)]

from benchmarks.metrics import aggregate_metrics, score_prediction  # noqa: E402
from scripts.runtime import ResourceManager  # noqa: E402
from scripts.operators import InstructOSMTools  # noqa: E402

from codegraph import run_codegraph  # noqa: E402
from common import Executor, Usage  # noqa: E402
from gti import run_gti  # noqa: E402


class StubLLM:
    """Offline stand-in: GTI picks RoutePlan with names parsed from the exemplar
    sentence pattern, CodeGraph returns the exemplar program."""

    def __init__(self):
        self.usage = Usage()

    async def complete(self, prompt: str, system: str | None = None) -> str:
        self.usage.requests += 1
        if "Answer with the tool name only" in prompt:
            return "RoutePlan"
        if "Extract the parameters of RoutePlan" in prompt:
            return json.dumps({"start_name": "", "end_name": "", "optimize_by": "length"})
        from codegraph import EXEMPLAR_CODE
        return EXEMPLAR_CODE


def select(samples, per_cell):
    if not per_cell:
        return samples
    seen = defaultdict(int)
    out = []
    for s in samples:
        key = (s["graph_id"], s["type"])
        if seen[key] < per_cell:
            seen[key] += 1
            out.append(s)
    return out


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", choices=["gti", "codegraph"], required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--per-cell", type=int, default=0)
    ap.add_argument("--concurrency", type=int, default=16)
    ap.add_argument("--offline", action="store_true")
    ap.add_argument("--timeout", type=float, default=40.0)
    ap.add_argument("--ids", help="file with instruction_ids to run (rerun of failed requests)")
    a = ap.parse_args()

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=False)  # never overwrite an earlier run
    samples = [json.loads(l) for l in open(REPO / "data" / "test.jsonl")]
    samples = select(samples, a.per_cell)
    if a.ids:
        keep = {l.strip() for l in open(a.ids) if l.strip()}
        samples = [s for s in samples if s["instruction_id"] in keep]
    resources = ResourceManager(REPO / "data" / "InstructOSM" / "maps")
    tools = InstructOSMTools(resources)
    llm = StubLLM() if a.offline else Executor()
    run = run_gti if a.method == "gti" else run_codegraph
    sem = asyncio.Semaphore(a.concurrency)
    rows = []
    t0 = time.time()

    async def one(s):
        async with sem:
            try:
                # 40 s per query, as in the original baseline experiments
                pred = await asyncio.wait_for(run(s, llm, tools), a.timeout)
            except asyncio.TimeoutError:
                pred = {"error": "timeout"}
            except Exception as exc:
                pred = {"error": f"{type(exc).__name__}"}
            result = score_prediction(resources.get_graph(s["graph_id"]), s, pred)
            rows.append({"instruction_id": s["instruction_id"], "graph_id": s["graph_id"],
                         "type": s["type"], "prediction": pred, "result": result.to_dict()})
            if len(rows) % 100 == 0:
                print(f"{len(rows)}/{len(samples)} {time.time()-t0:.0f}s cost=${llm.usage.cost():.3f}", flush=True)

    # load graphs one by one before concurrent work
    for gid in sorted({s["graph_id"] for s in samples}):
        resources.get_runner(gid)
    await asyncio.gather(*(one(s) for s in samples))
    rows.sort(key=lambda r: r["instruction_id"])
    with open(out / "samples.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False, default=str) + "\n")

    agg = aggregate_metrics([_to_result(r["result"]) for r in rows])
    summary = {"method": a.method, "offline": a.offline, "n": len(rows),
               "seconds": round(time.time() - t0, 1),
               "usage": vars(llm.usage), "cost_usd": round(llm.usage.cost(), 4),
               "metrics": agg}
    json.dump(summary, open(out / "summary.json", "w"), indent=1, default=str)
    print(json.dumps({k: summary[k] for k in ("n", "seconds", "usage", "cost_usd")}))


def _to_result(d):
    from benchmarks.metrics import SampleResult
    import dataclasses
    names = {f.name for f in dataclasses.fields(SampleResult)}
    return SampleResult(**{k: v for k, v in d.items() if k in names})


if __name__ == "__main__":
    asyncio.run(main())
