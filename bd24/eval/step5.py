"""Step 5 on the host: restart test, parity runs, throughput and latency runs.

    python -m bd24.eval.step5 env        # record CPU, memory and Docker settings
    python -m bd24.eval.step5 restart    # (c) hard kills of the Spark container
    python -m bd24.eval.step5 parity     # (d) C, A and H on replays 0 and 100-102
    python -m bd24.eval.step5 measure    # (e) throughput and latency
    python -m bd24.eval.step5 report

Drives `docker compose` (Kafka must be up). A check that fails stops the stage
with an error; nothing is retried or loosened. `parity` and `measure` skip runs
that already have a result, so they can be started again after an interruption.
"""

import argparse
import ctypes
import json
import os
import platform
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd

from bd24.eval.experiment import DATA

STEP5 = DATA / "step5"
RUNS, MARKERS = STEP5 / "runs", STEP5 / "markers"
STREAMS = ("credit_control", "credit_drift", "cic_thinned", "cic_thinned_drift", "cic_natural")
MEASURED = ("credit_control", "cic_thinned", "cic_natural")
VARIANTS = ("C", "A", "H")
FINAL = (100, 101, 102)
RESTART = dict(stream="cic_natural", variant="C", seed=0)
# (point, n): "mid", "save" and "after_save" count micro-batches, "replacement" counts micro-batches with a replacement
KILLS = (("mid", 600), ("replacement", 20), ("save", 1000), ("after_save", 1200))
STAGES = ("collect", "decode", "predict", "score", "detect", "weights", "replace", "train", "predictions_write", "save")
CONTAINER = "bd24-job"


def compose(*args, check=True, **kw):
    return subprocess.run(["docker", "compose", *args], check=check, **kw)


def name_of(stream, variant, seed, block=1000, cores=1, tag=""):
    return f"{stream}_{variant}_{seed}_b{block}_c{cores}" + (f"_{tag}" if tag else "")


def spark_cmd(stream, variant, seed, cores=1, block=1000, tag="", fresh=True, extra=()):
    cmd = ["run", "--rm", "--name", CONTAINER, "-e", "PYTHONDONTWRITEBYTECODE=1", "spark",
           "/opt/spark/bin/spark-submit", "--master", f"local[{cores}]", "--driver-memory", "2g",
           "/app/bd24/runners/spark.py", stream, variant, str(seed), "--block", str(block)]  # fmt: skip
    return cmd + (["--tag", tag] if tag else []) + (["--fresh"] if fresh else []) + list(extra)


def run_spark(stream, variant, seed, **kw) -> dict:
    name = name_of(stream, variant, seed, kw.get("block", 1000), kw.get("cores", 1), kw.get("tag", ""))
    if kw.get("fresh", True):
        (RUNS / name / "progress.jsonl").unlink(missing_ok=True)
    started = time.time()
    done = compose(*spark_cmd(stream, variant, seed, **kw), capture_output=True, text=True, check=False)
    if done.returncode != 0:
        raise SystemExit(f"{name} failed (exit {done.returncode}):\n{done.stdout[-3000:]}\n{done.stderr[-3000:]}")
    if "InterruptedException" in done.stdout + done.stderr:
        log(f"{name}: InterruptedException in the output")
    result = json.loads((RUNS / name / "result.json").read_text())
    note = f", parity {'identical' if parity_ok(result) else 'DIFFERENT'}" if "parity" in result else ""
    log(f"{name}: {time.time() - started:.0f} s{note}")
    return result


def parity_ok(result) -> bool:
    p = result.get("parity") or {}
    return bool(p.get("identical") and p.get("alarms_identical") and p.get("replacements_identical"))


def produce(stream, seed, *extra):
    done = compose("run", "--rm", "-e", "PYTHONDONTWRITEBYTECODE=1", "spark", "python3", "-m", "bd24.runners.producer",
                   stream, str(seed), *extra, capture_output=True, text=True, check=False)  # fmt: skip
    if done.returncode != 0:
        raise SystemExit(f"producer failed for {stream} {seed}:\n{done.stdout[-2000:]}\n{done.stderr[-2000:]}")
    return done.stdout.strip().splitlines()[-1]


def delete_topic(stream, seed):
    compose("exec", "-T", "kafka", "/opt/kafka/bin/kafka-topics.sh", "--bootstrap-server", "localhost:9092",
            "--delete", "--if-exists", "--topic", f"bd24.{stream}.{seed}", capture_output=True)  # fmt: skip


def log(message):
    line = f"{time.strftime('%H:%M:%S')} {message}"
    print(line, flush=True)
    STEP5.mkdir(parents=True, exist_ok=True)
    with open(STEP5 / "log.txt", "a", encoding="utf-8") as f:
        f.write(line + "\n")


# ---------------------------------------------------------------- environment


def record_environment() -> dict:
    class Memory(ctypes.Structure):
        _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong)] + [
            (n, ctypes.c_ulonglong) for n in ("total", "avail", "pagefile_total", "pagefile_avail", "virtual_total", "virtual_avail", "extended")]  # fmt: skip

    mem = Memory()
    mem.dwLength = ctypes.sizeof(Memory)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(mem))
    info = json.loads(subprocess.run(["docker", "info", "--format", "{{json .}}"], capture_output=True, text=True, check=True).stdout)
    cpu = subprocess.run(["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_Processor).Name"],
                         capture_output=True, text=True).stdout.strip()  # fmt: skip
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    dirty = bool(subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], capture_output=True, text=True).stdout.strip())
    wsl = Path.home() / ".wslconfig"
    env = dict(host=dict(os=platform.platform(), cpu=cpu, logical_cpus=os.cpu_count(), ram_bytes=mem.total, ram_free_bytes_at_record=mem.avail),
               docker=dict(server_version=info.get("ServerVersion"), operating_system=info.get("OperatingSystem"),
                           kernel=info.get("KernelVersion"), ncpu=info.get("NCPU"), mem_total_bytes=info.get("MemTotal")),
               wslconfig=wsl.read_text() if wsl.exists() else None, commit=commit, uncommitted_changes=dirty,
               recorded=time.strftime("%Y-%m-%d %H:%M:%S"))  # fmt: skip
    STEP5.mkdir(parents=True, exist_ok=True)
    (STEP5 / "docker_info.json").write_text(json.dumps(env, indent=2))
    return env


# ---------------------------------------------------------------- (c) restart


def restart_test() -> list[dict]:
    s, v, seed = RESTART["stream"], RESTART["variant"], RESTART["seed"]
    reference = np.load(RUNS / name_of(s, v, seed) / "predictions.npy")  # the uninterrupted run
    ref_events = json.loads((RUNS / name_of(s, v, seed) / "result.json").read_text())["parity"]
    if not ref_events["identical"]:
        raise SystemExit("the uninterrupted reference run is not identical to Step 4")
    log(f"producer: {produce(s, seed)}")
    out = []
    for point, n in KILLS:
        tag = f"kill_{point}"
        name = name_of(s, v, seed, tag=tag)
        marker = MARKERS / f"{name}.{point}.ready"
        marker.unlink(missing_ok=True)
        if (RUNS / name).exists():
            for f in (RUNS / name).glob("*"):
                f.unlink()
        job = subprocess.Popen(["docker", "compose", *spark_cmd(s, v, seed, tag=tag, extra=["--kill", f"{point}:{n}"])],
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)  # fmt: skip
        while not marker.exists():
            if job.poll() is not None:
                raise SystemExit(f"{name}: the job ended before reaching the kill point")
            time.sleep(1)
        killed_at = json.loads(marker.read_text())
        # the counter is raised before the state is saved, so at "save" and "after_save" it already includes this batch
        killed_in = killed_at["micro_batches"] + (0 if point in ("save", "after_save") else 1)
        subprocess.run(["docker", "kill", CONTAINER], check=True, capture_output=True)  # SIGKILL, no clean-up
        job.wait()
        log(f"{name}: killed hard ({point}) in micro-batch {killed_in}, rows read up to {killed_at['next_row']:,}")
        result = run_spark(s, v, seed, tag=tag, fresh=False)
        predictions = np.load(RUNS / name / "predictions.npy")
        timings = [json.loads(line) for line in open(RUNS / name / "timings.jsonl")]
        events = json.loads((RUNS / name / "events.json").read_text())
        p = result["parity"]
        same_length = len(predictions) == len(reference)
        row = dict(point=point, killed_in_micro_batch=killed_in, rows_read_when_killed=killed_at["next_row"],
                   applied_batch_id_when_killed=killed_at["last_batch_id"], restarts=result["restarts"],
                   batches_skipped_on_restart=sum(1 for t in timings if t.get("skipped_batch")),
                   micro_batches=result["micro_batches"], rows=len(predictions),
                   rows_differing_from_uninterrupted=int((predictions != reference).sum()) if same_length else None,
                   alarms=sum(e["type"] == "alarm" for e in events), replacements=sum(e["type"] == "replacement" for e in events),
                   alarms_identical=p["alarms_identical"], replacements_identical=p["replacements_identical"])  # fmt: skip
        row["passed"] = bool(row["rows_differing_from_uninterrupted"] == 0 and row["alarms_identical"] and row["replacements_identical"]
                             and row["restarts"] == 1 and row["batches_skipped_on_restart"] == (1 if point == "after_save" else 0))  # fmt: skip
        out.append(row)
        (STEP5 / "restart.json").write_text(json.dumps(out, indent=2))
        log(f"{name}: {'PASSED' if row['passed'] else 'FAILED'} {row}")
        if not row["passed"]:
            raise SystemExit(f"RESTART TEST FAILED at {point}: {row}")
    return out


# ---------------------------------------------------------------- (d) parity


def parity_runs() -> None:
    jobs = [(0, s, v) for s in STREAMS for v in ("A", "H")] + [(seed, s, v) for seed in FINAL for s in STREAMS for v in VARIANTS]
    for seed in (0, *FINAL):
        for stream in STREAMS:
            todo = [v for sd, s, v in jobs if sd == seed and s == stream and not finished(name_of(s, v, sd))]
            if not todo:
                continue
            log(f"producer: {produce(stream, seed)}")
            for variant in todo:
                result = run_spark(stream, variant, seed)
                if not parity_ok(result):
                    raise SystemExit(f"PARITY FAILED: {result['run']}: {result['parity']}")
            delete_topic(stream, seed)


MAX_GAP_S = 60  # a longer pause between micro-batches means the machine slept or stalled: the timings are void


def largest_gap(name, runs: Path = RUNS) -> float:
    """Longest pause between the end of one micro-batch and the start of the next, in seconds."""
    path = runs / name / "timings.jsonl"
    if not path.exists():
        return 0.0
    t = [json.loads(line) for line in open(path)]
    starts = [x.get("received_at", x.get("at")) for x in t]
    ends = [x.get("written_at", x.get("at")) for x in t]
    return max((s - e for s, e in zip(starts[1:], ends) if s is not None and e is not None), default=0.0)


def finished(name) -> bool:
    path = RUNS / name / "result.json"
    if not path.exists():
        return False
    result = json.loads(path.read_text())
    if "parity" in result and not parity_ok(result):
        return False
    if (gap := largest_gap(name)) > MAX_GAP_S:
        log(f"{name}: a {gap:,.0f} s pause between micro-batches (machine asleep?): timings void, run again")
        path.unlink()
        return False
    return "environment" in result


# ---------------------------------------------------------------- (e) measurements


def measure() -> None:
    for seed in FINAL:
        for stream in MEASURED:
            plan = [("C", dict(cores=c)) for c in (2, 4)] + [("A", dict(cores=c)) for c in (2, 4)]
            plan += [("C", dict(tag="nosave", extra=["--no-save"]))]
            plan += [("C", dict(block=b)) for b in (5000, 10000)]
            plan += [("C", dict(cores=c, tag="read", extra=["--read-only"])) for c in (1, 2, 4)]
            plan = [(v, kw) for v, kw in plan if not finished(name_of(stream, v, seed, kw.get("block", 1000), kw.get("cores", 1), kw.get("tag", "")))]
            if not plan:
                continue
            log(f"producer: {produce(stream, seed)}")
            for variant, kw in plan:
                result = run_spark(stream, variant, seed, **kw)
                if "parity" in result and not parity_ok(result):
                    raise SystemExit(f"PARITY FAILED: {result['run']}: {result['parity']}")
            delete_topic(stream, seed)
    for stream in MEASURED:  # end-to-end latency at a fixed producer rate, replay 100, local[1]
        base = summarize(json.loads((RUNS / name_of(stream, "C", 100) / "result.json").read_text()))
        for share in (0.5, 0.8):
            tag = f"live{int(share * 100)}"
            name = name_of(stream, "C", 100, tag=tag)
            if finished(name):
                continue
            rate = round(share * base["throughput_rows_s"])
            log(f"producer: {produce(stream, 100, '--create-only')}")
            started = MARKERS / f"{name}.started"
            started.unlink(missing_ok=True)
            (RUNS / name / "progress.jsonl").unlink(missing_ok=True)
            job = subprocess.Popen(["docker", "compose", *spark_cmd(stream, "C", 100, tag=tag, extra=["--live"])],
                                   stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)  # fmt: skip
            while not started.exists():
                if job.poll() is not None:
                    raise SystemExit(f"live run {name} ended early:\n{job.stdout.read()[-3000:]}")
                time.sleep(0.5)
            time.sleep(5)  # let the first empty triggers pass
            log(f"live {name} at {rate:,} rows/s ({share:.0%} of {base['throughput_rows_s']:,.0f}): {produce(stream, 100, '--rate', str(rate))}")
            output = job.communicate()[0]
            if job.returncode != 0:
                raise SystemExit(f"live run {name} failed:\n{output[-3000:]}")
            result = json.loads((RUNS / name / "result.json").read_text())
            if not parity_ok(result):
                raise SystemExit(f"PARITY FAILED: {name}: {result['parity']}")
            log(f"{name}: done, parity identical")
            delete_topic(stream, 100)


# ---------------------------------------------------------------- report


def load_progress(folder: Path) -> dict:
    out = {}
    if (folder / "progress.jsonl").exists():
        for line in open(folder / "progress.jsonl"):
            p = json.loads(line)
            out[p["batch_id"]] = p
    return out


def summarize(result: dict, folder: Path | None = None) -> dict:
    """Throughput and latency of one run from its per-micro-batch timings and Spark's progress events."""
    folder = folder or RUNS / result["run"]
    timings = [json.loads(line) for line in open(folder / "timings.jsonl")]
    save_of = {t["batch_id"]: n.get("previous_save_s") for t, n in zip(timings, timings[1:])}  # each record holds the previous save
    scored = [t for t in timings if t.get("scored") and not t.get("skipped_batch")]
    progress = load_progress(folder)
    span = scored[-1]["written_at"] - scored[0]["received_at"]
    with_progress = [t for t in scored if t["batch_id"] in progress]
    trigger = np.array([progress[t["batch_id"]]["duration_ms"].get("triggerExecution", np.nan) for t in with_progress], float)
    add_batch = np.array([progress[t["batch_id"]]["duration_ms"].get("addBatch", np.nan) for t in with_progress], float)
    spark_rate = np.array([progress[t["batch_id"]].get("processed_rows_per_second") or np.nan for t in with_progress], float)
    replaced = np.array([t["replaced"] for t in with_progress], bool)
    env = result.get("environment") or {}
    docker = (env.get("docker") or {}).get("docker", {})
    row = dict(run=result["run"], stream=result["stream"], variant=result["variant"], seed=result["seed"], block=result["block"],
               cores=result["cores"], state_saving=result.get("state_saving", True), throughput_only=result.get("throughput_only", False),
               live=result.get("live", False), scored_rows=sum(t["scored"] for t in scored), micro_batches=len(timings),
               progress_events=len(with_progress), throughput_rows_s=sum(t["scored"] for t in scored) / span,
               spark_processed_rows_s_median=float(np.nanmedian(spark_rate)) if len(spark_rate) else None,
               trigger_ms_median=float(np.nanmedian(trigger)) if len(trigger) else None,
               trigger_ms_p95=float(np.nanpercentile(trigger, 95)) if len(trigger) else None,
               add_batch_ms_median=float(np.nanmedian(add_batch)) if len(add_batch) else None,
               add_batch_ms_p95=float(np.nanpercentile(add_batch, 95)) if len(add_batch) else None,
               replacement_batches=int(replaced.sum()),
               trigger_ms_median_replacement=float(np.nanmedian(trigger[replaced])) if replaced.any() else None,
               trigger_ms_median_no_replacement=float(np.nanmedian(trigger[~replaced])) if (~replaced).any() else None,
               state_bytes=result.get("state_bytes"), cpu=env.get("cpu_model"), cpus_visible=env.get("cpu_count_visible"),
               container_memory_bytes=env.get("memory_total_bytes"), docker_version=docker.get("server_version"),
               docker_ncpu=docker.get("ncpu"), docker_mem_total_bytes=docker.get("mem_total_bytes"),
               spark_master=env.get("spark_master"), driver_memory=env.get("spark_driver_memory"),
               commit=(env.get("docker") or {}).get("commit"))  # fmt: skip
    for stage in STAGES:
        if stage == "save":
            values = [save_of.get(t["batch_id"]) or 0.0 for t in scored]
        elif stage in ("collect", "decode", "predictions_write"):
            values = [t.get(f"{stage}_s", 0.0) for t in scored]
        else:
            values = [t["stages"][stage] for t in scored]
        row[f"{stage}_ms_median"] = 1000 * float(np.median(values))
    if row["live"]:
        e2e = np.array([b[1] - b[0] for t in scored for b in t["blocks"] if b[2] and b[0]]) * 1000
        half = len(e2e) // 2
        row |= dict(e2e_ms_median=float(np.median(e2e)), e2e_ms_p95=float(np.percentile(e2e, 95)), e2e_ms_max=float(e2e.max()),
                    e2e_ms_median_first_half=float(np.median(e2e[:half])), e2e_ms_median_second_half=float(np.median(e2e[half:])))  # fmt: skip
    return row


def alarm_split(stream: str, variant: str, seed: int, alarms: int) -> tuple[int, int]:
    """(drift, class-ratio) alarm counts of a run whose alarm rows equal the saved Step 4
    run's (checked by parity): split from that run's alarm rows and the replay's labels."""
    import pickle

    from bd24.eval.realdata import load_meta, split_alarms
    from bd24.runners.producer import replay_folder

    folder = replay_folder(seed)
    with open(folder / "runs" / f"{stream}_{variant}_{seed}.pkl", "rb") as f:
        record = pickle.load(f)
    meta = load_meta(folder, stream, seed)
    drift, ratio = split_alarms(record, meta["y"].astype(np.int64), meta["warmup"])
    if len(drift) + len(ratio) != alarms:
        raise SystemExit(f"alarm count of {stream} {variant} {seed} differs from Step 4: {alarms} against {len(drift) + len(ratio)}")
    return len(drift), len(ratio)


def report() -> None:
    results = [json.loads(p.read_text()) for p in sorted(RUNS.glob("*/result.json"))]
    main = [r for r in results if not r.get("read_only")]
    # parity table: the plain runs at local[1], 1,000-row batches, saving on
    rows = []
    for r in main:
        if "parity" in r and r["block"] == 1000 and r["run"] == name_of(r["stream"], r["variant"], r["seed"]):
            p = r["parity"]
            drift, ratio = alarm_split(r["stream"], r["variant"], r["seed"], p["alarms"]) if p["alarms_identical"] else (None, None)
            rows.append(dict(seed=r["seed"], stream=r["stream"], variant=r["variant"], rows=p["rows"], rows_differing=p["rows_differing"],
                             identical=p["identical"], alarms=p["alarms"], drift_alarms=drift, ratio_alarms=ratio,
                             alarms_identical=p["alarms_identical"],
                             replacements=p["replacements"], replacements_identical=p["replacements_identical"]))  # fmt: skip
    parity = pd.DataFrame(rows).sort_values(["seed", "stream", "variant"])
    parity.to_csv("results/step5_parity.csv", index=False)
    other = [r for r in main if "parity" in r and r not in [x for x in main if x["run"] == name_of(x["stream"], x["variant"], x["seed"])]]
    lines = ["# Step 5 parity: Spark against Step 4, row for row", "",
             "Pass: predictions identical to the saved Step 4 run on every row, and alarms and replacements at the same rows.", "",
             f"Main runs (local[1], 1,000-row micro-batches): {len(parity)}; identical: {int(parity.identical.sum())}; "
             f"rows differing in total: {int(parity.rows_differing.sum())}; alarm rows identical: {int(parity.alarms_identical.sum())}; "
             f"replacement rows identical: {int(parity.replacements_identical.sum())}.",
             f"Every other run with 1,000-row blocks (local[2] and local[4], no state saving, live, restarted) was checked the same way: "
             f"{sum(parity_ok(r) for r in other)} of {len(other)} identical.", "",
             "Alarms are split into drift alarms (per-class error detectors; only these clear rows or replace members) and "
             "class-ratio alarms (logged only), from the alarm rows of the identical Step 4 run and the replay's labels.", "",
             "| Seed | Stream | Variant | Rows | Rows differing | Alarms: drift + ratio (same rows) | Replacements (same rows) |", "|---|---|---|---|---|---|---|"]  # fmt: skip
    lines += [f"| {r.seed} | {r.stream} | {r.variant} | {r.rows:,} | {r.rows_differing} | {r.drift_alarms:.0f} + {r.ratio_alarms:.0f} ({'yes' if r.alarms_identical else 'NO'}) "
              f"| {r.replacements} ({'yes' if r.replacements_identical else 'NO'}) |" for r in parity.itertuples()]  # fmt: skip
    Path("results/step5_parity.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    measured = pd.DataFrame([summarize(r) for r in main if r["seed"] in FINAL and r["stream"] in MEASURED])
    reads = pd.DataFrame([dict(run=r["run"], stream=r["stream"], seed=r["seed"], cores=r["cores"], rows_s=r["rows_per_second_first_to_last"],
                               collect_ms_median=r["collect_ms_median"], decode_ms_median=r["decode_ms_median"])
                          for r in results if r.get("read_only")])  # fmt: skip
    if len(measured):  # none before step (e)
        measured, reads = add_flags(measured, "throughput_rows_s"), add_flags(reads, "rows_s")
        measured.to_csv("results/step5_measurements.csv", index=False)
        reads.to_csv("results/step5_read_only.csv", index=False)
        Path("results/step5_measurements.md").write_text(measurement_tables(measured, reads), encoding="utf-8")

    if (STEP5 / "restart.json").exists():
        restart = json.loads((STEP5 / "restart.json").read_text())
        drift, ratio = alarm_split(RESTART["stream"], RESTART["variant"], RESTART["seed"], restart[0]["alarms"])
        lines = ["# Step 5 restart test: hard kills of the Spark container", "",
                 f"C on cic_natural, replay seed 0 (1,843 micro-batches, {drift + ratio} alarms: {drift} drift and {ratio} class-ratio alarms; "
                 "108 replacements). Each run was killed once with "
                 "`docker kill` (SIGKILL, no clean-up) at the point shown, then started again with the same Spark checkpoint and saved model state. "
                 "Pass: predictions identical to the uninterrupted run on every row, alarms and replacements at the same rows, and the batch "
                 "delivered again skipped exactly when its state had already been saved (after_save).", "",
                 "Kill points: **mid** = inside a micro-batch, after its block was learned in memory and before anything was written; "
                 "**replacement** = right after the micro-batch with the 20th replacement was processed, before anything was written; "
                 "**save** = halfway through writing the state file (the temporary file is left half-written); "
                 "**after_save** = after the state was saved and before Spark committed the batch, so Spark delivers it again.", "",
                 "| Kill point | Killed in micro-batch | Restarts | Batches skipped on restart | Rows | Rows differing | Alarms: drift + ratio (same rows) | Replacements (same rows) | Result |",
                 "|---|---|---|---|---|---|---|---|---|"]  # fmt: skip
        lines += [f"| {r['point']} | {r['killed_in_micro_batch']:,} | {r['restarts']} | {r['batches_skipped_on_restart']} | {r['rows']:,} "
                  f"| {r['rows_differing_from_uninterrupted']} | {drift} + {ratio} ({'yes' if r['alarms_identical'] and r['alarms'] == drift + ratio else 'NO'}) "
                  f"| {r['replacements']} ({'yes' if r['replacements_identical'] else 'NO'}) | {'passed' if r['passed'] else 'FAILED'} |" for r in restart]  # fmt: skip
        Path("results/step5_restart.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


# Memory pressure: Claude Code stopped the stage three times for low memory (Windows logged no
# resource-exhaustion events). Window: 10 minutes before the last log line ahead of the stop, to the
# moment the stop was seen. The machine also slept 2026-12-26 02:04-10:41; the run it hit was voided and redone.
PRESSURE = (("2026-12-25 22:35:58", "2026-12-25 22:50:59", "memory pressure (stage stopped 1)"),
            ("2026-12-25 23:38:34", "2026-12-25 23:55:00", "memory pressure (stage stopped 2)"),
            ("2026-12-26 15:53:43", "2026-12-26 16:08:00", "memory pressure (stage stopped 3)"))  # fmt: skip
SLOW = 2.0  # flag a run with less than 1/SLOW of the median throughput of its setting


def run_span(name) -> tuple[float, float]:
    t = [json.loads(line) for line in open(RUNS / name / "timings.jsonl")]
    starts = [x.get("received_at", x.get("at")) for x in t if x.get("received_at", x.get("at"))]
    ends = [x.get("written_at", x.get("at")) for x in t if x.get("written_at", x.get("at"))]
    return min(starts), max(ends)


def add_flags(df: pd.DataFrame, rate: str) -> pd.DataFrame:
    """Flag runs from a memory-pressure window and runs more than SLOW x slower than their setting's median."""
    df = df.copy()
    windows = [(time.mktime(time.strptime(a, "%Y-%m-%d %H:%M:%S")), time.mktime(time.strptime(b, "%Y-%m-%d %H:%M:%S")), why) for a, b, why in PRESSURE]
    spans = [run_span(n) for n in df.run]
    df["started"] = [time.strftime("%Y-%m-%d %H:%M", time.localtime(s)) for s, _ in spans]
    df["setting"] = [n.replace(f"_{s}_", "_", 1) for n, s in zip(df.run, df.seed)]
    median = df.groupby("setting")[rate].transform("median")
    flags = []
    for (s, e), r, med in zip(spans, df[rate], median):
        f = [why for a, b, why in windows if s <= b and e >= a]
        if r < med / SLOW:
            f.append(f"slow: {r:,.0f} rows/s, under half the setting median {med:,.0f}")
        flags.append("; ".join(f))
    df["flag"] = flags
    return df


def spread(values, fmt="{:,.0f}"):
    v = np.asarray([x for x in values if x is not None and x == x], float)
    if not len(v):
        return "-"
    return f"{fmt.format(np.median(v))} [{fmt.format(v.min())}, {fmt.format(v.max())}]"


def table(subset, key, label, cols):
    """Rows holding a flagged run are marked with a dagger; flagged runs are kept, never dropped."""
    lines = ["| " + " | ".join([label] + [c[1] for c in cols]) + " |", "|---" * (len(cols) + 1) + "|"]
    for k, part in subset.groupby(key, sort=False):
        mark = " †" if "flag" in part and part.flag.astype(bool).any() else ""
        lines.append(f"| {k}{mark} | " + " | ".join(spread(part[c[0]], c[2] if len(c) > 2 else "{:,.0f}") for c in cols) + " |")
    return lines


def measurement_tables(m: pd.DataFrame, reads: pd.DataFrame) -> str:
    env = json.loads((STEP5 / "docker_info.json").read_text())
    wsl = (env.get("wslconfig") or "").strip().splitlines()
    out = ["# Step 5 throughput and latency", "",
           f"**Setup.** Host: {env['host']['cpu']}, {env['host']['logical_cpus']} logical CPUs, {env['host']['ram_bytes'] / 2**30:.1f} GiB RAM, "
           f"{env['host']['os']}. Docker {env['docker']['server_version']} ({env['docker']['operating_system']}, kernel {env['docker']['kernel']}): "
           f"{env['docker']['ncpu']} CPUs and {env['docker']['mem_total_bytes'] / 2**30:.2f} GiB visible (WSL 2 limit `{wsl[-1] if wsl else 'none'}`). "
           "Kafka 3.9.2 (one broker, 512 MB heap), Spark 3.5.10, driver memory 2 GB, Python 3.10.12, one job at a time. "
           "Every run's CPU, memory, Docker and Spark settings are recorded with its result (`results/step5_measurements.csv`, `result.json`).", "",
           "**What runs where.** The ensemble runs on the Spark driver: Spark provides ingestion from Kafka and micro-batching, not parallel "
           "learning. Rows are processed one 1,000-row micro-batch at a time, in order, because each batch's predictions depend on the model "
           "trained on all earlier batches.", "",
           "**Definitions.** Cells are median [min, max] over replays 100-102 (one run each). Throughput: scored rows / wall time from the "
           "start of the first scored micro-batch to the end of the last, measured in the driver; the topic is filled before the query starts. "
           "Spark rows/s: Spark's own `processedRowsPerSecond`, median over micro-batches. Micro-batch time: Spark's `triggerExecution` per "
           "scored micro-batch (read from Kafka, our `foreachBatch` work, offset commit); `addBatch` is the `foreachBatch` part. "
           "p95 = 95th percentile over micro-batches.", ""]  # fmt: skip
    base = m[(m.block == 1000) & (m.cores == 1) & m.state_saving & ~m.live]
    latency = [("throughput_rows_s", "Throughput rows/s"), ("spark_processed_rows_s_median", "Spark rows/s"),
               ("trigger_ms_median", "Micro-batch ms, median"), ("trigger_ms_p95", "p95"), ("add_batch_ms_median", "addBatch ms, median"),
               ("trigger_ms_median_replacement", "median, batches with a replacement"),
               ("trigger_ms_median_no_replacement", "median, without")]  # fmt: skip
    for stream in MEASURED:
        out += ["", f"## {stream}: variants, local[1], 1,000-row micro-batches", ""]
        out += table(base[base.stream == stream], "variant", "Variant", latency)
    scaling = m[(m.block == 1000) & m.state_saving & ~m.live & m.variant.isin(["C", "A"])].sort_values(["stream", "variant", "cores"])
    out += ["", "## Scaling with Spark cores: local[1], local[2], local[4] (1,000-row micro-batches)", "",
            "Only Kafka reading and Spark's own tasks can use more cores; the ensemble itself runs on the driver.", ""]
    out += table(scaling.assign(k=lambda d: d.stream + ", " + d.variant + ", local[" + d.cores.astype(str) + "]"), "k", "Stream, variant, cores",
                 [("throughput_rows_s", "Throughput rows/s"), ("trigger_ms_median", "Micro-batch ms, median"), ("trigger_ms_p95", "p95")])  # fmt: skip
    if len(reads):
        out += ["", "## Kafka-to-Spark read time on its own (a query that only collects and decodes)", ""]
        out += table(reads.sort_values(["stream", "cores"]).assign(k=lambda d: d.stream + ", local[" + d.cores.astype(str) + "]"), "k",
                     "Stream, cores", [("rows_s", "Rows/s"), ("collect_ms_median", "collect ms, median", "{:.1f}"),
                                       ("decode_ms_median", "decode ms, median", "{:.1f}")])  # fmt: skip
    c = m[(m.variant == "C") & (m.block == 1000) & (m.cores == 1) & ~m.live].sort_values(["stream", "state_saving"], ascending=[True, False])
    out += ["", "## C: cost of fault tolerance (model state saved after every micro-batch, or not), local[1]", ""]
    out += table(c.assign(k=lambda d: d.stream + d.state_saving.map({True: ", state saved", False: ", not saved"})), "k", "Stream",
                 [("throughput_rows_s", "Throughput rows/s"), ("trigger_ms_median", "Micro-batch ms, median"), ("trigger_ms_p95", "p95"),
                  ("save_ms_median", "State save ms, median", "{:.1f}"), ("state_bytes", "State bytes")])  # fmt: skip
    staged = c[c.state_saving]
    out += ["", "## C: where a micro-batch's time goes (median ms per scored micro-batch, local[1], state saved)", "",
            "collect = Spark `collect()` of the batch to the driver; decode = bytes to arrays; predict, score, detect, weights, replace, "
            "train = the pipeline's own timers; predictions_write = appending predictions; save = writing the model state.", ""]
    out += table(staged, "stream", "Stream", [(f"{s}_ms_median", s, "{:.1f}") for s in STAGES])
    big = pd.concat([m[(m.variant == "C") & (m.block != 1000)], staged]).sort_values(["stream", "block"])
    out += ["", "## C: throughput-only runs at larger micro-batches (local[1])", "",
            "**Throughput only, no accuracy claims.** Batch size is a method setting, frozen at 1,000 rows; at 5,000 and 10,000 rows the "
            "method's detectors, weights and replacement run on different blocks, so these runs are not the method under test.", ""]  # fmt: skip
    out += table(big.assign(k=lambda d: d.stream + ", " + d.block.map("{:,}".format) + " rows"), "k", "Stream, micro-batch",
                 [("throughput_rows_s", "Throughput rows/s"), ("trigger_ms_median", "Micro-batch ms, median"), ("trigger_ms_p95", "p95")])  # fmt: skip
    live = m[m.live]
    if len(live):
        out += ["", "## C: end-to-end latency at a fixed producer rate (replay 100, local[1], state saved)", "",
                "Time from the Kafka timestamp of the newest row in a 1,000-row block to the moment its predictions are made. It includes "
                "the time the block takes to fill at the producer's rate and Spark's trigger wait. A second-half median well above the "
                "first-half median would mean the system falls behind at that rate.", "",
                "| Stream | Producer rate | Throughput rows/s | End-to-end ms, median | p95 | max | median, first half | median, second half |",
                "|---|---|---|---|---|---|---|---|"]  # fmt: skip
        for r in live.sort_values(["stream", "run"]).itertuples():
            out.append(f"| {r.stream} | {r.run.split('_live')[-1]}% of the measured maximum | {r.throughput_rows_s:,.0f} | {r.e2e_ms_median:,.0f} "
                       f"| {r.e2e_ms_p95:,.0f} | {r.e2e_ms_max:,.0f} | {r.e2e_ms_median_first_half:,.0f} | {r.e2e_ms_median_second_half:,.0f} |")  # fmt: skip
    flagged = pd.concat([m[m.flag.astype(bool)][["run", "started", "throughput_rows_s", "flag"]].rename(columns={"throughput_rows_s": "rate"}),
                         reads[reads.flag.astype(bool)][["run", "started", "rows_s", "flag"]].rename(columns={"rows_s": "rate"})])  # fmt: skip
    out += ["", "## † Flagged runs (kept in the tables above)", "",
            "A row marked † contains at least one flagged run. Flags: **memory pressure** = the run overlaps one of the three periods when "
            "Claude Code stopped the stage for low memory (from 10 minutes before the last log line ahead of the stop to when the stop was "
            "seen); **slow** = throughput under half the median of the same setting (stream, variant, cores, batch size, saving, mode) over "
            "the three replays. Windows logged no resource-exhaustion events. One run hit by the machine sleeping overnight "
            "(a 31,038 s pause) was voided and run again; only the rerun is in the tables.", ""]  # fmt: skip
    if len(flagged):
        out += ["| Run | Started | Rows/s | Flag |", "|---|---|---|---|"]
        out += [f"| {r.run} | {r.started} | {r.rate:,.0f} | {r.flag} |" for r in flagged.itertuples()]
    else:
        out.append("No run was flagged.")
    return "\n".join(out) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Step 5: restart test, parity, throughput and latency")
    parser.add_argument("stage", choices=["env", "restart", "parity", "measure", "report"])
    args = parser.parse_args()
    if args.stage == "env":
        print(json.dumps(record_environment(), indent=2))
    elif args.stage == "report":
        report()
    else:
        record_environment()
        # ask Windows not to sleep while this process runs (ES_CONTINUOUS | ES_SYSTEM_REQUIRED); released when it ends
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)
        dict(restart=restart_test, parity=parity_runs, measure=measure)[args.stage]()


if __name__ == "__main__":
    main()
