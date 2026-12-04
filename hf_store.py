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


# -- Archive: every past run of the models no one else keeps (Dec 4, 2026) -------------------------------------------
# 58 of the site's models have public archives (NOAA's buckets and others) that the page reads by itself. These have
# none: their sources keep a day or two, or the site makes them. Every run of theirs is also kept here, packed into ONE
# file per run (about 5,000 pictures each, and a dataset holds at most a million files, which is what stopped every
# upload on Dec 4). The page reads one picture out of a pack with a range request (assets/model_pack.js).
#
# A pack: b"GWPK", version (uint32 LE, 1), index length L (uint32 LE), then L bytes of JSON
# {"v": 1, "files": {name: [offset, length], ...}} (offsets from the start of the file), then the files back to back.
# Path in its dataset: <model>/<region>/<YYYYMM>/<run>.pack (a month folder stays far under 10,000 files).
ARCHIVE_REPOS = [x.strip() for x in (os.environ.get("GWCFC_ARCHIVE_REPOS")
                 or "gwcfc/gwcfc-archive-1,gwcfc/gwcfc-archive-2,gwcfc/gwcfc-archive-3,gwcfc/gwcfc-archive-4").split(",") if x.strip()]
ARCHIVE_MODELS = set((os.environ.get("GWCFC_ARCHIVE_MODELS") or
                      "aigefs aigefsspr aromearctic cansips cfsmon cmce cmcext dkss dmiwam dmiwamdw dmiwamnsb ecmwfens ewam "
                      "fens gem geos gfssat glwu gwam gwcfm hgefs hgefsspr hrdps hrrrakprs iconch1 iconch2 icond2 iconeu meps "
                      "mpashtpo mpasrn naefs navgem rdps refs refspmmn refssprd rrfs rrfssub ukv wn2 woofnam").split())


def archive_repo_for(model):
    """The archive dataset a model's packs go in: the same one every time."""
    h = 0
    for c in model:
        h = (h * 31 + ord(c)) & 0xFFFFFFFF
    return ARCHIVE_REPOS[h % len(ARCHIVE_REPOS)]


def archive_path(model, region, run):
    return f"{model}/{region}/{run[:6]}/{run}.pack"


def pack_run(run_dir, out_path):
    """Writes every file of a run into one pack (layout above). Returns (files, bytes)."""
    import struct
    names = sorted(n for n in os.listdir(run_dir)
                   if not n.startswith(".") and os.path.isfile(os.path.join(run_dir, n)))
    sizes = [os.path.getsize(os.path.join(run_dir, n)) for n in names]
    # The index holds absolute offsets, which depend on its own length: settle that first (two passes are enough).
    head = 12
    for _ in range(3):
        files, off = {}, head
        for n, s in zip(names, sizes):
            files[n] = [off, s]
            off += s
        idx = json.dumps({"v": 1, "files": files}, separators=(",", ":")).encode()
        if 12 + len(idx) == head:
            break
        head = 12 + len(idx)
    with open(out_path, "wb") as out:
        out.write(b"GWPK" + struct.pack("<II", 1, len(idx)))
        out.write(idx)
        for n in names:
            with open(os.path.join(run_dir, n), "rb") as fh:
                while True:
                    b = fh.read(1 << 20)
                    if not b:
                        break
                    out.write(b)
    return len(names), os.path.getsize(out_path)


def archive_run(run_dir, model, region, run, log=print):
    """Packs a run and sends it to its archive dataset. Returns that dataset's name."""
    import tempfile
    from huggingface_hub import CommitOperationAdd
    repo = archive_repo_for(model)
    api = _api(repo)
    fd, tmp = tempfile.mkstemp(suffix=".pack")
    os.close(fd)
    try:
        n, size = pack_run(run_dir, tmp)
        op = CommitOperationAdd(path_in_repo=archive_path(model, region, run), path_or_fileobj=tmp)
        api.preupload_lfs_files(repo, additions=[op], repo_type="dataset")
        if not _commit(api, repo, [op], f"archive {model}/{region} {run}"):
            raise RuntimeError("commit did not go through")
        log(f"archived ({repo}): {model}/{region} {run}, {n} files in one pack of {size / 1e6:.0f} MB")
        return repo
    finally:
        try:
            os.remove(tmp)
        except OSError:
            pass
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


def read_list(rev=None):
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
            return r.json()
    except Exception:                                   # noqa: BLE001
        pass
    return {"models": {}}


def has(model, region, run):
    e = ((read_list().get("models") or {}).get(model) or {}).get("regions", {}).get(region) or {}
    return e.get("run") == run or run in (e.get("runs") or [])


def _mark_arc(ent, run, arc):
    """The list entry says where its archive is and its first run ("arc": {"repo", "from"}): the page's "how far back"."""
    cur = ent.get("arc") if isinstance(ent.get("arc"), dict) else {}
    frm = cur.get("from") if cur.get("repo") == arc and cur.get("from") else run
    ent["arc"] = {"repo": arc, "from": min(frm, run)}


def _entry(idx, model, region, run, man, repo=None, arc=None):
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
    if arc:
        _mark_arc(ent, run, arc)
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


def _commit(api, repo, ops, msg, tries=12):
    from huggingface_hub.utils import HfHubHTTPError
    for attempt in range(tries):
        try:
            head = api.repo_info(repo, repo_type="dataset").sha
            api.create_commit(repo, operations=ops, repo_type="dataset", parent_commit=head, commit_message=msg)
            return True
        except HfHubHTTPError as e:
            code = getattr(getattr(e, "response", None), "status_code", 0)
            if code in (409, 412, 429, 500, 502, 503):
                time.sleep(min(60, 3 * 2 ** attempt))
                continue
            raise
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
    ops = list(adds) + [CommitOperationDelete(path_in_repo=f"models/{model}/{region}/{g}/", is_folder=True) for g in older if g not in keep_old]
    if not _commit(api, repo, ops, f"{model}/{region} {run}"):
        raise RuntimeError(f"Hugging Face commit of {model}/{region} {run} did not go through")
    # 1b. The archive copy, for the models no public archive keeps. A failure here never stops the run being listed.
    arc = None
    if model in ARCHIVE_MODELS and ARCHIVE_REPOS:
        try:
            arc = archive_run(run_dir, model, region, run, log=log)
        except Exception as e:                          # noqa: BLE001
            log(f"archive of {model}/{region} {run} failed ({type(e).__name__}), the run is listed anyway")
    # 2. The list (in REPO), naming the dataset; this model and region's runs still in REPO go in the same commit.
    for attempt in range(12):
        head = api.repo_info(REPO, repo_type="dataset").sha
        idx = read_list(head)
        _entry(idx, model, region, run, man, repo=repo, arc=arc)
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
            if code in (409, 412, 429, 500, 502, 503):  # another builder committed first, or busy: read and try again
                time.sleep(min(60, 3 * 2 ** attempt))
                continue
            raise
        except ValueError:                              # an old run folder already gone: list read again
            time.sleep(3)
            continue
    raise RuntimeError(f"Hugging Face list update for {model}/{region} {run} did not go through")
