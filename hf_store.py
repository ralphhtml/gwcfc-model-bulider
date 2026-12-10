"""Model runs kept on Hugging Face (the dataset gwcfc/gwcfc-models) instead of the web host.

The web host's plan is about 10 GB and was at twice that (Nov 2026), and it drops any request body over about 2 MB,
so runs could no longer be sent there at all. A public Hugging Face dataset holds files of any size, and anyone can
read them straight from the page (it allows other sites to read its files), so the page reads the models from it.

Layout, the same as the web host's store so the page reads both the same way:
  models/list.json                              every model and region, its newest run (the store's list.json shape)
  models/<model>/<region>/<run>/manifest.json   and the run's pictures beside it

One commit holds a run's files, the updated list and the removal of the older run, so the list never names a run
that is not all there. Builders run side by side, so the commit says which version of the list it started from
(parent_commit): when another builder committed first, the list is read again and the commit tried again.

The token is the repository secret HF_TOKEN (a Hugging Face write token). It is never printed.
"""
import json
import os
import time

REPO = os.environ.get("GWCFC_HF_REPO") or "gwcfc/gwcfc-models"
# Where the runs themselves go (Dec 4, 2026). Hugging Face allows a million files in one dataset, and the models' newest
# runs alone came to that (209 model regions, about 5,000 pictures a run), after which every upload failed. The runs
# are now spread over these datasets by model, each with its own million; REPO keeps the list (and the runs not yet
# moved). A list entry names the dataset its run is in ("repo"), which is how the page finds it.
DATA_REPOS = [x.strip() for x in (os.environ.get("GWCFC_HF_DATA_REPOS")
              or "gwcfc/gwcfc-models-1,gwcfc/gwcfc-models-2,gwcfc/gwcfc-models-3,gwcfc/gwcfc-models-4").split(",") if x.strip()]


def repo_for(model):
    """The dataset a model's runs go in: the same one every time."""
    if not DATA_REPOS:
        return REPO
    h = 0
    for c in model:
        h = (h * 31 + ord(c)) & 0xFFFFFFFF
    return DATA_REPOS[h % len(DATA_REPOS)]


def read_base(repo):
    return f"https://huggingface.co/datasets/{repo}/resolve/main"
KEEP_RUNS = int(os.environ.get("GWCFC_HF_KEEP") or "1")
READ = f"https://huggingface.co/datasets/{REPO}/resolve/main"


SHARDS = 64   # Hugging Face takes at most 10,000 files in one folder; a GEFS member run has more (Nov 26, 2026)


def shard(name):
    """Which of the run's SHARDS subfolders a file goes in. The page works out the same number (_hfShard)."""
    h = 0
    for c in name:
        h = (h * 31 + ord(c)) & 0xFFFFFFFF
    return "s%02d" % (h % SHARDS)


def enabled():
    return bool((os.environ.get("HF_TOKEN") or "").strip())


_made = set()


def _api(repo=None):
    from huggingface_hub import HfApi
    api = HfApi(token=os.environ["HF_TOKEN"].strip())
    for r in {REPO, repo or REPO}:
        if r not in _made:
            api.create_repo(r, repo_type="dataset", exist_ok=True, private=False)
            _made.add(r)
    return api


def read_list(rev=None, strict=False):
    """The list as it is now (or at commit `rev`), or an empty one.

    Read at the commit about to be built on (Dec 4, 2026): the main branch is served through a cache that can hand
    back an older list, and a commit made on top of an old list dropped every model added since. Those models' old
    runs were then never removed, and the dataset filled to Hugging Face's limit of a million files, after which
    every upload failed."""
    import requests
    url = f"https://huggingface.co/datasets/{REPO}/resolve/{rev}/models/list.json" if rev else f"{READ}/models/list.json"
    try:
        r = requests.get(url, params={"t": int(time.time())}, timeout=60,
                         headers={"User-Agent": "gwcfc-model-builder"})
        if r.status_code == 200:
            j = r.json()
            if isinstance(j, dict) and isinstance(j.get("models"), dict):
                return j
    except Exception:                                   # noqa: BLE001
        if strict:
            raise
    # strict (every caller that writes the list back, Dec 9, 2026): a list that could not be read is never taken as
    # empty. A build at 14:31 UTC got nothing back for one read, wrote its one model over the list as if it were the
    # whole of it, and 104 models dropped off the site at once (the status panel's "never built: hrrr/conus...").
    if strict:
        raise RuntimeError("the model list could not be read")
    return {"models": {}}


def has(model, region, run):
    e = ((read_list().get("models") or {}).get(model) or {}).get("regions", {}).get(region) or {}
    return e.get("run") == run or run in (e.get("runs") or [])


def _entry(idx, model, region, run, man, repo=None):
    models = idx.setdefault("models", {})
    head = models.get(model)
    if not isinstance(head, dict):
        head = {"label": man.get("label") or model, "res": man.get("res") or "", "regions": {}}
    regions = head.setdefault("regions", {})
    old = regions.get(region) if isinstance(regions.get(region), dict) else {}
    runs = sorted(set([run] + list(old.get("runs") or [])), reverse=True)
    keep, gone = runs[:KEEP_RUNS], runs[KEEP_RUNS:]
    newest = keep[0]
    ent = dict(old)
    ent.update({"label": man.get("label") or old.get("label") or head.get("label") or model,
                "res": man.get("res") or old.get("res") or head.get("res") or ""})
    if newest == run:
        ent["run"] = run
        ent["shard"] = SHARDS
        ent["cycle"] = man.get("cycle", ent.get("cycle", ""))
        ent["path"] = f"{model}/{region}/{run}/manifest.json"
        if repo and repo != REPO:
            ent["repo"] = repo
        else:
            ent.pop("repo", None)
        ent["fields"] = sorted((man.get("fields") or {}).keys())
        if man.get("bounds"):
            ent["bounds"] = man["bounds"]
        if man.get("ext") == "webp":
            ent["ext"] = "webp"
        else:
            ent.pop("ext", None)
    ent["runs"] = keep
    for k in ("partial", "hours_done", "hours_planned", "slim"):
        ent.pop(k, None)
    regions[region] = ent
    models[model] = head
    idx["updated"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    return gone


def run_folders(api, model, region, rev=None, repo=None):
    """The run folders (YYYYMMDD_HH) stored for a model and region, read from the dataset itself."""
    import re
    try:
        return [x.path.rsplit("/", 1)[-1] for x in api.list_repo_tree(repo or REPO, repo_type="dataset", path_in_repo=f"models/{model}/{region}",
                                                                      revision=rev)
                if re.fullmatch(r"\d{8}_\d{2}", x.path.rsplit("/", 1)[-1])]
    except Exception:                                   # noqa: BLE001
        return []


# Hugging Face answers that mean "busy or slow, try again": another builder committed first (409, 412), too many
# requests (429), or its servers or gateway failing or timing out (500, 502, 503, 504, 408). 504 was missing: a
# Gateway Time-out on the commit ended two builds today with the run drawn and not sent (Dec 10, 2026).
RETRY_CODES = (408, 409, 412, 429, 500, 502, 503, 504)


def _commit(api, repo, ops, msg, tries=12):
    import requests
    from huggingface_hub.utils import HfHubHTTPError
    for attempt in range(tries):
        try:
            head = api.repo_info(repo, repo_type="dataset").sha
            api.create_commit(repo, operations=ops, repo_type="dataset", parent_commit=head, commit_message=msg)
            return True
        except HfHubHTTPError as e:
            code = getattr(getattr(e, "response", None), "status_code", 0)
            if code in RETRY_CODES:
                time.sleep(min(60, 3 * 2 ** attempt))
                continue
            # An old run to remove was already gone (another builder removed it first): the run goes in without
            # the removals, which the next upload of this model makes.
            if code == 404 and any(type(o).__name__ == "CommitOperationDelete" for o in ops):
                ops = [o for o in ops if type(o).__name__ != "CommitOperationDelete"]
                time.sleep(3)
                continue
            raise
        except (requests.ConnectionError, requests.Timeout):
            time.sleep(min(60, 3 * 2 ** attempt))
            continue
        except ValueError:
            time.sleep(3)
            continue
    return False


def send_run(run_dir, model, region, run, log=print):
    """Uploads one run to its model's dataset (repo_for), then lists it. Returns the number of files sent."""
    from huggingface_hub import CommitOperationAdd, CommitOperationDelete
    from huggingface_hub.utils import HfHubHTTPError
    repo = repo_for(model)
    api = _api(repo)
    with open(os.path.join(run_dir, "manifest.json")) as fh:
        man = json.load(fh)
    names = sorted(n for n in os.listdir(run_dir)
                   if not n.startswith(".") and os.path.isfile(os.path.join(run_dir, n)))
    prefix = f"models/{model}/{region}/{run}"
    adds = [CommitOperationAdd(path_in_repo=f"{prefix}/{n}" if n == "manifest.json" else f"{prefix}/{shard(n)}/{n}",
                               path_or_fileobj=os.path.join(run_dir, n)) for n in names]
    # 1. The run, with every older run of this model and region in that dataset removed in the same commit.
    api.preupload_lfs_files(repo, additions=adds, repo_type="dataset")
    older = sorted(r for r in run_folders(api, model, region, repo=repo) if r != run)
    keep_old = set(sorted(older, reverse=True)[:max(0, KEEP_RUNS - 1)])
    # Hugging Face takes at most 25,000 files in one commit (GEFS extended runs have more, Dec 4, 2026): a big run goes
    # in parts, and the old runs are removed with the last part, so the list never names a run that is not all there.
    dels = [CommitOperationDelete(path_in_repo=f"models/{model}/{region}/{g}/", is_folder=True) for g in older if g not in keep_old]
    parts = [adds[i:i + 20000] for i in range(0, len(adds), 20000)] or [[]]
    for k, part in enumerate(parts):
        ops = list(part) + (dels if k == len(parts) - 1 else [])
        if not _commit(api, repo, ops, f"{model}/{region} {run}" + (f" (part {k + 1} of {len(parts)})" if len(parts) > 1 else "")):
            raise RuntimeError(f"Hugging Face commit of {model}/{region} {run} did not go through")
    # 2. The list (in REPO), naming the dataset; this model and region's runs still in REPO go in the same commit.
    for attempt in range(12):
        head = api.repo_info(REPO, repo_type="dataset").sha
        idx = read_list(head, strict=True)
        _entry(idx, model, region, run, man, repo=repo)
        ops = [CommitOperationAdd(path_in_repo="models/list.json", path_or_fileobj=json.dumps(idx, separators=(",", ":")).encode())]
        if repo != REPO:
            ops += [CommitOperationDelete(path_in_repo=f"models/{model}/{region}/{g}/", is_folder=True)
                    for g in run_folders(api, model, region, head, repo=REPO)]
        try:
            api.create_commit(REPO, operations=ops, repo_type="dataset", parent_commit=head,
                              commit_message=f"list: {model}/{region} {run} in {repo}")
            log(f"on Hugging Face ({repo}): {len(names)} files of {model}/{region} {run}"
                + (f", {len(older) - len(keep_old)} older run(s) removed" if len(older) > len(keep_old) else ""))
            return len(names)
        except HfHubHTTPError as e:
            code = getattr(getattr(e, "response", None), "status_code", 0)
            if code in RETRY_CODES or code == 404:     # busy, or a folder already gone: read again and retry
                time.sleep(min(60, 3 * 2 ** attempt))
                continue
            raise
        except ValueError:                              # an old run folder already gone: list read again
            time.sleep(3)
            continue
        except Exception as e:                          # noqa: BLE001  (a dropped connection)
            if e.__class__.__name__ in ("ConnectionError", "Timeout", "ReadTimeout", "ConnectTimeout"):
                time.sleep(min(60, 3 * 2 ** attempt))
                continue
            raise
    raise RuntimeError(f"Hugging Face list update for {model}/{region} {run} did not go through")
