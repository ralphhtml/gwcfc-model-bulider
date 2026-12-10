#!/usr/bin/env python3
"""Health check for the Guta Forecasting Center site and its data (Dec 4, 2026).

Things stopped this week with nobody noticing for hours: every model upload failed (the Hugging Face store was full),
GitHub's timer skipped most scheduled jobs, the RAWS feed went a day without an update. This looks at all of it once
an hour (started by the clock, clock.py) and says what is wrong, in two places:

  * health.json in the public dataset gwcfc/gwcfc-health, which the site's System Status card reads;
  * a GitHub issue in this repository ("Health check: ..."), opened when something is badly wrong, kept up to date while
    it is, and closed when it is fixed. The owner is told of a new issue by GitHub, by email and in the app.

Each check is ok, warn (worth a look) or bad (broken now). Nothing here changes anything it checks.

Env: HF_TOKEN (to write health.json), GITHUB_TOKEN and GITHUB_REPOSITORY (the issue), SITE_CLOCK ("1" when the
SITE_DISPATCH_TOKEN secret is set, so the site's own jobs are started by the clock).
"""
import json
import os
import re
import sys
import time
from datetime import datetime, timedelta, timezone

import requests

import hf_store

SITE = "https://radar.gwcfc.net"
UA = {"User-Agent": "Guta Forecasting Center health check"}
NOW = datetime.now(timezone.utc)
HEALTH_REPO = "gwcfc/gwcfc-health"
checks = []


def add(cid, name, level, detail):
    checks.append({"id": cid, "name": name, "level": level, "detail": detail})
    print(f"[{level:4}] {name}: {detail}", flush=True)


def age_min(dt):
    return (NOW - dt).total_seconds() / 60


def get(url, **kw):
    kw.setdefault("timeout", 30)
    kw.setdefault("headers", UA)
    r = requests.get(url, **kw)
    # The site's host screens traffic from GitHub's machines with a bot check, which answers 202 and a challenge
    # page instead of the page (Dec 10, 2026: the System Status card went red for the app, the Event Database and
    # every relay while every one of them answered people with 200). Asked again the way a browser asks.
    if r.status_code == 202 and url.startswith(SITE):
        kw["headers"] = BROWSER
        try:
            r = requests.get(url, **kw)
        except requests.RequestException:
            pass
    return r


# The way a browser asks for a page, for the host's bot check (see get).
BROWSER = {"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0 Safari/537.36",
           "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8", "Accept-Language": "en-US,en;q=0.9"}


def screened(r):
    """The host's bot check answered instead of the site (202, or its challenge page)."""
    if r is None:
        return False
    if r.status_code == 202:
        return True
    try:
        return r.status_code == 200 and "sgcaptcha" in (r.text[:4000] if "html" in (r.headers.get("Content-Type") or "") else "")
    except Exception:                                   # noqa: BLE001
        return False


def last_modified(url):
    try:
        r = requests.head(url, headers=UA, timeout=30, allow_redirects=True)
        if r.status_code == 202:
            r = requests.head(url, headers=BROWSER, timeout=30, allow_redirects=True)
        if r.status_code != 200:
            return None, r.status_code
        lm = r.headers.get("Last-Modified")
        if not lm:
            return None, 200
        from email.utils import parsedate_to_datetime
        return parsedate_to_datetime(lm), 200
    except requests.RequestException:
        return None, 0


def fmt_age(m):
    if m is None:
        return "unknown"
    return f"{m:.0f} min" if m < 120 else f"{m / 60:.1f} h" if m < 72 * 60 else f"{m / 1440:.1f} days"


# -- 1. Models: is every model's newest run there? -------------------------------------------------------------------
def check_models():
    import clock
    try:
        sched = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "schedule.json")))
        lst = (hf_store.read_list() or {}).get("models") or {}
    except Exception as e:                              # noqa: BLE001
        add("models", "Model runs", "bad", f"could not read the model list ({e.__class__.__name__})")
        return
    behind, missing = [], []
    for e in sched.get("models") or []:
        m, r = e["t"].split("/")
        ent = ((lst.get(m) or {}).get("regions") or {}).get(r) or {}
        due = clock.runs_due(e, NOW)
        if len(due) < 2:
            continue
        older = due[1][0] + "_" + due[1][1]
        run = ent.get("run")
        if not run:
            missing.append(e["t"])
        elif run < older:
            behind.append(f"{e['t']} ({run})")
    total = len(sched.get("models") or [])
    late = len(behind) + len(missing)
    level = "ok" if late == 0 else "warn" if late <= max(5, total // 10) else "bad"
    detail = f"{total - late} of {total} models are on one of their two newest runs"
    if behind:
        detail += f"; behind: {', '.join(behind[:12])}{' and more' if len(behind) > 12 else ''}"
    if missing:
        detail += f"; never built: {', '.join(missing[:8])}{' and more' if len(missing) > 8 else ''}"
    add("models", "Model runs", level, detail)


# -- 2. Builds: are the builder's jobs failing? ----------------------------------------------------------------------
def check_builds():
    repo = os.environ.get("GITHUB_REPOSITORY") or "ralphhtml/gwcfc-model-bulider"
    tok = os.environ.get("GITHUB_TOKEN") or ""
    hdr = dict(UA, Accept="application/vnd.github+json", **({"Authorization": f"Bearer {tok}"} if tok else {}))
    try:
        runs = get(f"https://api.github.com/repos/{repo}/actions/runs?per_page=100", headers=hdr).json().get("workflow_runs") or []
    except Exception:                                   # noqa: BLE001
        add("builds", "Model builds", "warn", "could not read the build history")
        return
    done = [x for x in runs if x.get("status") == "completed" and x.get("conclusion") in ("success", "failure")]
    by = {}
    for x in done:
        by.setdefault(x["name"], []).append(x["conclusion"])
    lines, worst = [], "ok"
    for name, cs in sorted(by.items()):
        recent = cs[:20]
        fails = recent.count("failure")
        streak = next((i for i, c in enumerate(cs) if c != "failure"), len(cs))
        lvl = "bad" if (fails / len(recent) > 0.5 and len(recent) >= 4) or streak >= 6 else "warn" if fails / len(recent) > 0.2 or streak >= 3 else "ok"
        if lvl != "ok":
            lines.append(f"{name}: {fails} of the last {len(recent)} failed")
        worst = max(worst, lvl, key=["ok", "warn", "bad"].index)
    add("builds", "Model builds", worst, "; ".join(lines) or f"{len(by)} kinds of job, none failing")


# -- 3. The site: do its pages and relays answer? --------------------------------------------------------------------
def check_site():
    pages = [("/", "the app"), ("/assets/events/index.json", "Event Database"), ("/opera.php?list=DBZH", "OPERA relay"),
             ("/cira.php?season=2024", "microwave archive relay"), ("/sitemodels/built.json", "site models stamp")]
    bad, slow, screen = [], [], []
    for path, what in pages:
        t0 = time.time()
        try:
            r = get(SITE + path, timeout=45)
            ms = (time.time() - t0) * 1000
            if screened(r):
                screen.append(what)
            elif r.status_code != 200:
                bad.append(f"{what} answered {r.status_code}")
            elif ms > 8000:
                slow.append(f"{what} took {ms / 1000:.1f} s")
        except requests.RequestException as e:
            bad.append(f"{what} did not answer ({e.__class__.__name__})")
    if screen:
        slow.append(("the host's bot check stopped this check from GitHub's machines for " + ", ".join(screen)
                     + " (not a fault in the site; people get the pages)"))
    level = "bad" if bad else "warn" if slow else "ok"
    add("site", "Site pages and relays", level, "; ".join(bad + slow) or f"all {len(pages)} answered")


# -- 4. The site's own data: are the files its jobs write fresh? -----------------------------------------------------
def check_site_data():
    files = [("/raws.json", "RAWS stations", 3 * 60), ("/indices.json", "climate indices", 20 * 60)]
    lines, worst = [], "ok"
    for path, what, max_min in files:
        lm, code = last_modified(SITE + path)
        if code == 202:
            lines.append(f"{what}: the host's bot check stopped this check (not a fault in the site)")
            worst = max(worst, "warn", key=["ok", "warn", "bad"].index)
            continue
        if code != 200:
            lines.append(f"{what}: answered {code or 'nothing'}")
            worst = "bad"
            continue
        a = age_min(lm) if lm else None
        if a is not None and a > max_min:
            lines.append(f"{what}: last updated {fmt_age(a)} ago (should be under {fmt_age(max_min)})")
            worst = max(worst, "bad" if a > 3 * max_min else "warn", key=["ok", "warn", "bad"].index)
    try:
        b = get(f"{SITE}/sitemodels/built.json?t={int(time.time())}").json()
        a = age_min(datetime.fromisoformat(b["at"].replace("Z", "+00:00")))
        if a > 15 * 60:
            lines.append(f"site models: last built {fmt_age(a)} ago (should be under 15 h)")
            worst = max(worst, "bad" if a > 30 * 60 else "warn", key=["ok", "warn", "bad"].index)
    except Exception:                                   # noqa: BLE001
        lines.append("site models: no build stamp")
        worst = max(worst, "warn", key=["ok", "warn", "bad"].index)
    if os.environ.get("SITE_CLOCK") != "1":
        lines.append("the site's jobs are left to GitHub's timer, which skips most runs: add the SITE_DISPATCH_TOKEN secret here")
        worst = max(worst, "warn", key=["ok", "warn", "bad"].index)
    add("sitedata", "Site data files", worst, "; ".join(lines) or "all fresh")


# -- 5. Upstream: is the data the site reads arriving? ----------------------------------------------------------------
def newest_key(bucket, prefix):
    try:
        x = get(f"https://{bucket}.s3.amazonaws.com/?list-type=2&prefix={prefix}&max-keys=1000").text
        keys = re.findall(r"<Key>([^<]+)</Key>", x)
        mods = re.findall(r"<LastModified>([^<]+)</LastModified>", x)
        if not mods:
            return None
        return max(datetime.fromisoformat(m.replace("Z", "+00:00")) for m in mods), len(keys)
    except Exception:                                   # noqa: BLE001
        return None


def check_upstream():
    d = NOW.strftime("%Y%m%d")
    srcs = [("MRMS (NOAA)", "noaa-mrms-pds", f"CONUS/MergedReflectivityQComposite_00.50/{d}/", 30),
            ("NEXRAD Level 2 (KTLX)", "unidata-nexrad-level2", f"{NOW:%Y/%m/%d}/KTLX/", 30),
            ("GOES-East", "noaa-goes19", f"ABI-L2-CMIPF/{NOW:%Y}/{NOW.timetuple().tm_yday:03d}/{NOW:%H}/", 45)]
    lines, worst = [], "ok"
    for what, bucket, prefix, max_min in srcs:
        got = newest_key(bucket, prefix)
        if got is None and what == "GOES-East":
            prev = NOW - timedelta(hours=1)
            got = newest_key(bucket, f"ABI-L2-CMIPF/{prev:%Y}/{prev.timetuple().tm_yday:03d}/{prev:%H}/")
        if got is None:
            lines.append(f"{what}: nothing listed")
            worst = max(worst, "warn", key=["ok", "warn", "bad"].index)
            continue
        a = age_min(got[0])
        if a > max_min:
            lines.append(f"{what}: newest file {fmt_age(a)} old")
            worst = max(worst, "warn", key=["ok", "warn", "bad"].index)
    try:
        files = get(f"{SITE}/opera.php?list=DBZH").json().get("files") or []
        t = files[-1]["t"]
        a = age_min(datetime.strptime(t, "%Y%m%dT%H%M").replace(tzinfo=timezone.utc))
        if a > 60:
            lines.append(f"OPERA (Europe): newest composite {fmt_age(a)} old")
            worst = max(worst, "warn", key=["ok", "warn", "bad"].index)
    except Exception:                                   # noqa: BLE001
        lines.append("OPERA (Europe): no list")
        worst = max(worst, "warn", key=["ok", "warn", "bad"].index)
    add("upstream", "Data sources (NOAA, EUMETNET)", worst, "; ".join(lines) or "radar, satellite and OPERA all current")


# -- Reporting ----------------------------------------------------------------------------------------------------
def write_json():
    worst = max((c["level"] for c in checks), key=["ok", "warn", "bad"].index, default="ok")
    out = {"at": NOW.strftime("%Y-%m-%dT%H:%M:%SZ"), "level": worst, "checks": checks}
    if not hf_store.enabled():
        print(json.dumps(out, indent=1))
        return out
    from huggingface_hub import CommitOperationAdd, HfApi
    api = HfApi(token=os.environ["HF_TOKEN"].strip())
    api.create_repo(HEALTH_REPO, repo_type="dataset", exist_ok=True, private=False)
    api.create_commit(HEALTH_REPO, repo_type="dataset", commit_message=f"health {out['at']} {worst}",
                      operations=[CommitOperationAdd(path_in_repo="health.json", path_or_fileobj=json.dumps(out, indent=1).encode())])
    return out


def issue(out):
    repo, tok = os.environ.get("GITHUB_REPOSITORY"), os.environ.get("GITHUB_TOKEN")
    if not repo or not tok:
        return
    hdr = dict(UA, Accept="application/vnd.github+json", Authorization=f"Bearer {tok}")
    api = f"https://api.github.com/repos/{repo}"
    open_ = [i for i in requests.get(f"{api}/issues?state=open&labels=health&per_page=10", headers=hdr, timeout=30).json()
             if isinstance(i, dict) and "pull_request" not in i]
    bad = [c for c in out["checks"] if c["level"] == "bad"]
    body = (f"Health check at {out['at']} (runs every hour; this issue closes itself when everything is back).\n\n"
            + "\n".join(f"- **{c['level'].upper()}** {c['name']}: {c['detail']}" for c in out["checks"]))
    if bad:
        title = "Health check: " + ", ".join(c["name"] for c in bad)
        if open_:
            requests.patch(f"{api}/issues/{open_[0]['number']}", headers=hdr, json={"title": title, "body": body}, timeout=30)
        else:
            requests.post(f"{api}/issues", headers=hdr, json={"title": title, "body": body, "labels": ["health"]}, timeout=30)
    else:
        for i in open_:
            requests.post(f"{api}/issues/{i['number']}/comments", headers=hdr, json={"body": "Fixed: everything checks out now.\n\n" + body}, timeout=30)
            requests.patch(f"{api}/issues/{i['number']}", headers=hdr, json={"state": "closed"}, timeout=30)


def main():
    for f in (check_models, check_builds, check_site, check_site_data, check_upstream):
        try:
            f()
        except Exception as e:                          # noqa: BLE001
            add(f.__name__.replace("check_", ""), f.__name__.replace("check_", "").title(), "warn", f"the check itself failed ({e.__class__.__name__})")
    out = write_json()
    try:
        issue(out)
    except Exception as e:                              # noqa: BLE001
        print(f"issue not updated: {e.__class__.__name__}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
