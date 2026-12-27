"""Follow-up F3: distributed scoring (votes on the Spark executors), on the host.

    python -m bd24.eval.followup_f3 parity    # C, seed 0, five streams; stops on any difference
    python -m bd24.eval.followup_f3 measure   # C, replay 100, three streams, local[1], [2], [4]
    python -m bd24.eval.followup_f3 report

Plan: docs/FOLLOWUP_PLAN.md (F3, reduced). Drives `docker compose` like Step 5 (Kafka
must be up) and reuses its producer and summaries. Results go to
BD24_DATA/followup/f3, never to the Step 5 folder. Both stages skip finished runs.
"""

import argparse
import ctypes
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from bd24.eval import step5
from bd24.eval.experiment import DATA

F3 = DATA / "followup" / "f3"
RUNS = F3 / "runs"
TAG = "dist"
PARITY_STREAMS = step5.STREAMS
MEASURED, CORES, SEED = step5.MEASURED, (1, 2, 4), 100
LOW_MEMORY_GB = 1.0  # a run that starts or ends with less free host memory is flagged (fixed before any run)


def free_memory_gb() -> float:
    class Memory(ctypes.Structure):
        _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong)] + [
            (n, ctypes.c_ulonglong) for n in ("total", "avail", "pagefile_total", "pagefile_avail", "virtual_total", "virtual_avail", "extended")]  # fmt: skip

    mem = Memory()
    mem.dwLength = ctypes.sizeof(Memory)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(mem))
    return mem.avail / 2**30


def log(message: str) -> None:
    line = f"{time.strftime('%H:%M:%S')} {message}"
    print(line, flush=True)
    F3.mkdir(parents=True, exist_ok=True)
    with open(F3 / "log.txt", "a", encoding="utf-8") as f:
        f.write(line + "\n")


def name_of(stream, seed, cores) -> str:
    return step5.name_of(stream, "C", seed, cores=cores, tag=TAG)


def finished(name) -> bool:
    path = RUNS / name / "result.json"
    if not path.exists():
        return False
    if (gap := step5.largest_gap(name, RUNS)) > step5.MAX_GAP_S:
        log(f"{name}: a {gap:,.0f} s pause between micro-batches (machine asleep?): timings void, run again")
        path.unlink()
        return False
    return step5.parity_ok(json.loads(path.read_text()))


def run(stream, seed, cores) -> dict:
    name = name_of(stream, seed, cores)
    (RUNS / name / "progress.jsonl").unlink(missing_ok=True)
    before, started = free_memory_gb(), time.time()
    cmd = step5.spark_cmd(stream, "C", seed, cores=cores, tag=TAG, extra=["--distributed", "--out-root", "followup/f3"])
    done = step5.compose(*cmd, capture_output=True, text=True, check=False)
    if done.returncode != 0:
        raise SystemExit(f"{name} failed (exit {done.returncode}):\n{done.stdout[-3000:]}\n{done.stderr[-3000:]}")
    path = RUNS / name / "result.json"
    result = json.loads(path.read_text())
    result["host_free_memory_gb"] = dict(start=before, end=free_memory_gb())
    path.write_text(json.dumps(result, indent=2))
    status = "identical" if step5.parity_ok(result) else "DIFFERENT"
    log(f"{name}: {time.time() - started:.0f} s, parity {status}, executor blocks {result['executor_blocks']}, "
        f"driver fallback blocks {result['fallback_blocks']}")  # fmt: skip
    if not step5.parity_ok(result):
        raise SystemExit(f"PARITY FAILED: {name}: {result['parity']}  (stopping, as planned)")
    return result


def stage(streams, seed, cores_list) -> None:
    for stream in streams:
        todo = [c for c in cores_list if not finished(name_of(stream, seed, c))]
        if not todo:
            continue
        log(f"producer: {step5.produce(stream, seed)}")
        for cores in todo:
            run(stream, seed, cores)
        step5.delete_topic(stream, seed)


def report() -> None:
    rows = []
    for stream in PARITY_STREAMS:
        r = json.loads((RUNS / name_of(stream, 0, 1) / "result.json").read_text())
        rows.append(dict(stage="parity", stream=stream, seed=0, cores=1, parity="identical" if step5.parity_ok(r) else "DIFFERENT",
                         rows_differing=r["parity"]["rows_differing"], executor_blocks=r["executor_blocks"], fallback_blocks=r["fallback_blocks"]))  # fmt: skip
    measured = []
    for stream in MEASURED:
        for cores in CORES:
            r = json.loads((RUNS / name_of(stream, SEED, cores) / "result.json").read_text())
            dist = step5.summarize(r, RUNS / r["run"])
            base_name = step5.name_of(stream, "C", SEED, cores=cores)
            base = step5.summarize(json.loads((step5.RUNS / base_name / "result.json").read_text()))
            timings = [json.loads(line) for line in open(RUNS / r["run"] / "timings.jsonl")]
            broadcast = [t["broadcast_s"] for t in timings if t.get("executor_votes")]
            mem = r.get("host_free_memory_gb", {})
            flag = "low memory" if min(mem.values(), default=99) < LOW_MEMORY_GB else ""
            measured.append(dict(stream=stream, cores=cores, parity="identical" if step5.parity_ok(r) else "DIFFERENT",
                                 executor_blocks=r["executor_blocks"], fallback_blocks=r["fallback_blocks"],
                                 driver_rows_s=base["throughput_rows_s"], distributed_rows_s=dist["throughput_rows_s"],
                                 ratio=dist["throughput_rows_s"] / base["throughput_rows_s"],
                                 driver_trigger_ms_median=base["trigger_ms_median"], distributed_trigger_ms_median=dist["trigger_ms_median"],
                                 driver_trigger_ms_p95=base["trigger_ms_p95"], distributed_trigger_ms_p95=dist["trigger_ms_p95"],
                                 driver_collect_decode_predict_ms=base["collect_ms_median"] + base["decode_ms_median"] + base["predict_ms_median"],
                                 distributed_collect_votes_predict_ms=dist["collect_ms_median"] + dist["decode_ms_median"] + dist["predict_ms_median"],
                                 broadcast_ms_median=1000 * float(np.median(broadcast)) if broadcast else None,
                                 driver_run=base_name, free_memory_gb_start=mem.get("start"), free_memory_gb_end=mem.get("end"), flag=flag))  # fmt: skip
    pd.DataFrame(rows).to_csv("results/followup_f3_parity.csv", index=False)
    m = pd.DataFrame(measured)
    m.to_csv("results/followup_f3_throughput.csv", index=False)
    out = ["# Follow-up F3: distributed scoring", "",
           "**Follow-up experiment**, separate from the Step 3-5 results, which are unchanged. Plan: `docs/FOLLOWUP_PLAN.md` (F3, reduced).", "",
           "Votes are computed on the Spark executors (`mapInPandas`, members broadcast every scored micro-batch); training, detectors "
           "and weights stay on the driver. A block that is not exactly one micro-batch is voted on by the driver (fallback).", "",
           "## Parity (C, seed 0, local[1], against Step 4)", "",
           "| Stream | Parity | Rows differing | Executor blocks | Driver fallback blocks |", "|---|---|---|---|---|"]  # fmt: skip
    out += [f"| {r['stream']} | {r['parity']} | {r['rows_differing']} | {r['executor_blocks']:,} | {r['fallback_blocks']} |" for r in rows]
    out += ["", "## Throughput (C, replay 100, 1,000-row micro-batches, state saving on)", "",
            "Driver mode = the Step 5 run on the same replay, stream and cores. Ratio = distributed / driver throughput.", "",
            "| Stream | Cores | Driver rows/s | Distributed rows/s | Ratio | Trigger ms, median (driver / distributed) | "
            "Trigger ms, p95 (driver / distributed) | Read + votes ms, median (driver / distributed) | Broadcast ms | Fallback blocks | Parity | Flag |",
            "|---|---|---|---|---|---|---|---|---|---|---|---|"]  # fmt: skip
    for r in measured:
        out.append(f"| {r['stream']} | {r['cores']} | {r['driver_rows_s']:,.0f} | {r['distributed_rows_s']:,.0f} | {r['ratio']:.2f} | "
                   f"{r['driver_trigger_ms_median']:.0f} / {r['distributed_trigger_ms_median']:.0f} | "
                   f"{r['driver_trigger_ms_p95']:.0f} / {r['distributed_trigger_ms_p95']:.0f} | "
                   f"{r['driver_collect_decode_predict_ms']:.0f} / {r['distributed_collect_votes_predict_ms']:.0f} | "
                   f"{r['broadcast_ms_median']:.1f} | {r['fallback_blocks']} | {r['parity']} | {r['flag'] or '-'} |")  # fmt: skip
    out += ["", f"Flag: host free memory below {LOW_MEMORY_GB} GB at the start or end of the run (rule fixed before the runs). "
            "A run with a pause over 60 s between micro-batches is void and rerun by the stage."]  # fmt: skip
    Path("results/followup_f3.md").write_text("\n".join(out) + "\n", encoding="utf-8")
    print("written results/followup_f3.md")


def main() -> None:
    parser = argparse.ArgumentParser(description="Follow-up F3: distributed scoring")
    parser.add_argument("stage", choices=["parity", "measure", "report"])
    args = parser.parse_args()
    if args.stage == "report":
        return report()
    ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)  # keep the machine awake while running
    if args.stage == "parity":
        stage(PARITY_STREAMS, 0, (1,))
        log("F3 parity: all five streams identical")
    else:
        if not all(finished(name_of(s, 0, 1)) for s in PARITY_STREAMS):
            raise SystemExit("run the parity stage first; it must pass before throughput is measured")
        stage(MEASURED, SEED, CORES)
        log("F3 measurements complete")


if __name__ == "__main__":
    main()
