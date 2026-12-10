#!/usr/bin/env python3
"""The clock: starts each model's build when its run is out, from a timetable of run times (schedule.json).

    python3 clock.py --once          # print what is due now, start nothing
    python3 clock.py --loop 320      # every 5 minutes for 320 minutes, starting what is due

For each model the timetable says when its runs start (UTC) and how long after that the whole run is usually out.
From 20 minutes before that time the clock asks, every 5 minutes, whether the run's last forecast hour is published.
The moment it is, and the server does not have the run, the model's build is started for exactly that run. If the
newest run is not out yet and the server lacks the one before it, that one is built instead, so nothing is left
behind after a gap.

GitHub's own timer (schedule:) is not relied on: it starts late or not at all on a quiet repository. The clock is
one small job that runs for a few hours and starts its successor before it ends.

It needs: GWCFC_BASE and GWCFC_UPLOAD_KEY (to ask the server and to unlock the code that knows each model's file
names), and GITHUB_TOKEN with "actions: write" to start workflows in this repository.
"""
import argparse
import json
import os
import sys
import time
from datetime import datetime, timedelta, timezone

import build as B

HERE = os.path.dirname(os.path.abspath(__file__))
EARLY_MIN = 20          # start asking this long before the timetable's time
TICK_S = 300
RECHECK_S = 540         # a run found not out yet is asked about again after this long
REDO_MIN = 25           # the same model is not started again within this long (a build that failed is retried then)
API = "https://api.github.com"


def log(msg):
    print(time.strftime("%H:%M:%S", time.gmtime()), msg, flush=True)


def load(repo=""):
    """The timetable: the copy on the main branch when it can be read (so an edit to schedule.json is picked up by a
    clock that is already running), else the one this job checked out."""
    if repo:
        try:
            import requests
            r = requests.get(f"https://raw.githubusercontent.com/{repo}/main/schedule.json", timeout=30)
            if r.status_code == 200 and isinstance(r.json().get("models"), list):
                return r.json()
        except Exception:                               # noqa: BLE001
            pass
    with open(os.path.join(HERE, "schedule.json")) as fh:
        return json.load(fh)


def runs_due(entry, now):
    """The two newest runs of a model whose time to look has come, newest first, as (date, cyc) pairs."""
    cycles = list(range(24)) if entry["cycles"] == "hourly" else sorted(entry["cycles"])
    weekday = entry.get("weekday")                      # a model that runs once a week (0 is Monday)
    t = (now - timedelta(minutes=max(0, entry["ready_min"] - EARLY_MIN))).replace(minute=0, second=0, microsecond=0)
    out = []
    for _ in range(24 * 16 if weekday is not None else 96):
        if t.hour in cycles and (weekday is None or t.weekday() == weekday):
            out.append((t.strftime("%Y%m%d"), f"{t.hour:02d}"))
            if len(out) == 2:
                break
        t -= timedelta(hours=1)
    return out


def listed(base):
    """{"model/region": run} of the runs listed as whole by both the server and the site's store (B.STORE). A run one
    of them is missing is built and sent again; a server that does not answer at all is left out."""
    # With Hugging Face set up (hf_store.py), its list alone decides.
    import hf_store
    if hf_store.enabled():
        return _from_models(hf_store.read_list().get("models") or {})
    # With the store set up, its list alone decides (the parsing server is retired: see B.server_has).
    if B.STORE:
        st = _listed(B.STORE)
        if st is not None:
            return st
    return _listed(base) or {}


def _listed(base):
    import requests
    try:
        # The site's store keeps the list as list.json: its host refuses models/latest.json itself (Nov 2026).
        name = "/models/list.json" if base == B.STORE else "/models/latest.json"
        r = requests.get(base + name, timeout=90, headers={"User-Agent": "gwcfc-model-builder"})
        if r.status_code != 200:
            return None
        models = r.json().get("models") or {}
    except requests.ConnectionError:
        return None
    except Exception:                                   # noqa: BLE001
        return {}
    return _from_models(models)


def _from_models(models):
    out = {}
    for name, m in models.items():
        for region, e in (m.get("regions") or {}).items():
            if e.get("run") and not e.get("partial"):
                out[f"{name}/{region}"] = e["run"]
    return out


def _one(e, base, G, now, cache, have):
    model, region = e["t"].split("/")
    if model not in G.MODELS:
        return None
    m = G.region_spec(G.MODELS[model], region)
    for date_str, cyc in runs_due(e, now):
        run = f"{date_str}_{cyc}"
        if have.get(e["t"]) == run or B.server_has(base, model, region, run):
            return None                                 # the server has this one: nothing older is wanted
        key = (e["t"], run)
        hit = cache.get(key)
        if hit is True:
            return {"t": e["t"], "run": run}
        if isinstance(hit, float) and time.time() - hit < RECHECK_S:
            continue                                    # asked a few minutes ago: not out yet
        try:
            ok = bool(G.run_is_complete(m, date_str, cyc))
        except Exception:                               # noqa: BLE001
            ok = False
        cache[key] = True if ok else time.time()
        if ok:
            return {"t": e["t"], "run": run}
    return None


def due(sched, base, G, now, complete_cache):
    """[{t, run}] to build now: for each model region, the newest published run the server does not have."""
    from concurrent.futures import ThreadPoolExecutor
    have = listed(base)
    with ThreadPoolExecutor(max_workers=8) as ex:
        got = list(ex.map(lambda e: _one(e, base, G, now, complete_cache, have), sched["models"]))
    return [d for d in got if d]


def gh(method, path, token, **kw):
    import requests
    return requests.request(method, API + path, timeout=60, headers={
        "Authorization": f"Bearer {token}", "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28", "User-Agent": "gwcfc-model-builder"}, **kw)


def building(repo, token):
    """The model regions being built or waiting to be, read from the build workflow's unfinished jobs."""
    out = set()
    for status in ("in_progress", "queued"):
        try:
            r = gh("GET", f"/repos/{repo}/actions/workflows/build.yml/runs?status={status}&per_page=50", token)
            for run in (r.json().get("workflow_runs") or []):
                j = gh("GET", f"/repos/{repo}/actions/runs/{run['id']}/jobs?per_page=100", token)
                for job in (j.json().get("jobs") or []):
                    name = job.get("name") or ""
                    if job.get("status") != "completed" and name.startswith("build "):
                        out.add(name.split()[1].strip("(),"))
        except Exception:                               # noqa: BLE001
            pass
    return out


def superseded(repo, token):
    """Whether a newer clock is waiting for this one to end (started after a change to the code or by hand)."""
    me = int(os.environ.get("GITHUB_RUN_ID") or 0)
    for status in ("pending", "queued", "waiting", "requested"):
        try:
            r = gh("GET", f"/repos/{repo}/actions/workflows/clock.yml/runs?status={status}&per_page=20", token)
            if any(int(x.get("id") or 0) > me for x in (r.json().get("workflow_runs") or [])):
                return True
        except Exception:                               # noqa: BLE001
            pass
    return False


def start(repo, token, workflow, inputs=None):
    r = gh("POST", f"/repos/{repo}/actions/workflows/{workflow}/dispatches", token,
           json={"ref": "main", "inputs": inputs or {}})
    return r.status_code in (200, 201, 204)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--once", action="store_true")
    ap.add_argument("--loop", type=int, default=0, help="minutes to keep going")
    a = ap.parse_args(argv)
    base = (os.environ.get("GWCFC_BASE") or "").strip().rstrip("/")
    token = os.environ.get("GITHUB_TOKEN") or ""
    repo = os.environ.get("GITHUB_REPOSITORY") or ""
    if not base or not B.unlock_pipeline():
        print("::warning::The clock did nothing: the repository secrets GWCFC_BASE and GWCFC_UPLOAD_KEY are needed.",
              flush=True)
        return 0 if a.once else 3            # not 0: a clock that cannot run must not start its successor
    import gfs_pipeline as G
    sched = load()
    cache = {}
    if a.once:
        print(json.dumps(due(sched, base, G, datetime.now(timezone.utc), cache)))
        return 0
    cap = int(sched.get("max_at_once") or 5)
    per_day = {e["t"]: (24 if e["cycles"] == "hourly" else len(e["cycles"])) for e in sched["models"]}
    last = {}                                           # model region or workflow -> when it was last started
    started_run = {}                                    # model region -> the run it was last started for
    end = time.time() + a.loop * 60
    while True:
        t0 = time.time()
        now = datetime.now(timezone.utc)
        try:
            sched = load(repo)
            cap = int(sched.get("max_at_once") or 5)
            per_day = {e["t"]: (24 if e["cycles"] == "hourly" else len(e["cycles"])) for e in sched["models"]}
            ready_min = {e["t"]: int(e.get("ready_min") or 0) for e in sched["models"]}
            for job in sched.get("jobs") or []:
                if t0 - last.get(job["workflow"], 0) >= job["every_min"] * 60 - 30:
                    if start(repo, token, job["workflow"]):
                        last[job["workflow"]] = t0
                        log(f"started {job['workflow']}")
            # The site's own jobs (Dec 4, 2026): GitHub's timer skips most of them in the site's repository (RAWS ran 5
            # times in 3 days, hourly), so this clock starts them on time. Needs the secret SITE_DISPATCH_TOKEN, a
            # token allowed to start workflows there and nothing else.
            site_tok = (os.environ.get("SITE_DISPATCH_TOKEN") or "").strip()
            site_repo = sched.get("site_repo") or "ralphhtml/GWCFCRadar"
            for job in (sched.get("site_jobs") or []) if site_tok else []:
                k = "site:" + job["workflow"]
                if t0 - last.get(k, 0) >= job["every_min"] * 60 - 30:
                    if start(site_repo, site_tok, job["workflow"]):
                        last[k] = t0
                        log(f"started {site_repo} {job['workflow']}")
            want = due(sched, base, G, now, cache)
            busy = building(repo, token)
            room = cap - len(busy)
            go = []
            # The ones that have waited longest go first, so the models that come round every hour do not take every
            # free place from the ones that come round every six.
            # Among those that have waited the same (every one, when a clock has just started), the models that come
            # round most often go first: a new HRRR every hour is worth more than a sixth ensemble member, and in
            # name order the hourly models waited behind a hundred others.
            #
            # Dec 10, 2026: that let a whole GFS and GEFS cycle (sixty regions, none started yet by a clock that had
            # just taken over) go ahead of HRRR and RAP for over two hours, and the hourly models fell three runs
            # behind. Now a run that has not been started yet goes before a retry, and among those the one latest
            # for its own cycle goes first: an hour late is a whole HRRR cycle but a sixth of a GEFS one.
            def lateness(d):
                try:
                    ran = datetime.strptime(d["run"], "%Y%m%d_%H").replace(tzinfo=timezone.utc)
                except ValueError:
                    return 0.0
                ready = ran + timedelta(minutes=ready_min.get(d["t"], 0))
                late_min = max(0.0, (now - ready).total_seconds() / 60)
                return late_min / (1440 / max(1, per_day.get(d["t"], 1)))
            want.sort(key=lambda d: (started_run.get(d["t"]) == d["run"], -lateness(d), last.get(d["t"], 0)))
            for d in want:
                if d["t"] in busy or t0 - last.get(d["t"], 0) < REDO_MIN * 60:
                    continue
                if len(go) >= room:
                    break
                go.append(d)
            if go and start(repo, token, "build.yml", {"targets": json.dumps(go)}):
                for d in go:
                    last[d["t"]] = t0
                    started_run[d["t"]] = d["run"]
            log(f"due {len(want)}, building {len(busy)}, started {len(go)}: "
                + (", ".join(f"{d['t']} {d['run']}" for d in go) or "-"))
        except Exception as e:                          # noqa: BLE001
            log(f"tick failed: {e.__class__.__name__}")
        if superseded(repo, token):
            # It starts by itself when this job ends, so this one does not start a successor of its own.
            log("a newer clock is waiting: handing over to it now")
            out = os.environ.get("GITHUB_OUTPUT")
            if out:
                with open(out, "a") as fh:
                    fh.write("handover=no\n")
            break
        if time.time() + TICK_S > end:
            break
        time.sleep(max(5, TICK_S - (time.time() - t0)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
