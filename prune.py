"""Clear the Hugging Face store of runs nothing lists any more, and rebuild its list from what is stored (Dec 4, 2026).

The dataset reached Hugging Face's limit of a million files (999,988 on Dec 4), after which every model upload failed
with 422, and the models on the site fell behind. Most of it was old runs: builders had committed on top of an older
list (read through a cache), which dropped models from the list, and only runs the list remembered were ever
removed. hf_store.py now reads the list at the commit it builds on and removes every older run folder it finds.

This sweep does the same for everything at once:
  1. every models/<model>/<region>/ keeps only its newest run folder (GWCFC_HF_KEEP, default 1); the rest are removed,
     a few hundred folders to a commit;
  2. the list is rebuilt from the newest run of every model and region actually stored (with its manifest), so every
     model the site can draw is listed again.
Safe to run at any time: a commit that clashes with a builder's is tried again on top of it.

Usage: HF_TOKEN=... python3 prune.py [--dry-run]
"""
import json
import re
import sys
import time

import hf_store

RUN_RE = re.compile(r"^\d{8}_\d{2}$")


def main():
    dry = "--dry-run" in sys.argv
    from huggingface_hub import CommitOperationAdd, CommitOperationDelete
    from huggingface_hub.utils import HfHubHTTPError
    import requests
    api = hf_store._api()
    keep_n = hf_store.KEEP_RUNS
    newest, old = {}, {}
    models = set()
    for repo in [hf_store.REPO] + [x for x in hf_store.DATA_REPOS if x != hf_store.REPO]:
        try:
            head = api.repo_info(repo, repo_type="dataset").sha
            ms = [x.path.split("/")[-1] for x in api.list_repo_tree(repo, repo_type="dataset", path_in_repo="models", revision=head)
                  if not x.path.endswith(".json")]
        except Exception:                               # noqa: BLE001 (a dataset not made yet)
            continue
        for m in ms:
            models.add(m)
            regions = [x.path.split("/")[-1] for x in api.list_repo_tree(repo, repo_type="dataset", path_in_repo=f"models/{m}", revision=head)
                       if not x.path.endswith(".json")]
            for r in regions:
                runs = sorted(hf_store.run_folders(api, m, r, head, repo=repo), reverse=True)
                if not runs:
                    continue
                if (m, r) not in newest or runs[0] > newest[(m, r)][0]:
                    newest[(m, r)] = (runs[0], repo)
                old.setdefault(repo, []).extend(f"models/{m}/{r}/{x}/" for x in runs[keep_n:])
    print(f"{len(models)} models, {len(newest)} model/regions, {sum(len(v) for v in old.values())} old run folders to remove", flush=True)
    if dry:
        for repo, lst in old.items():
            for o in lst[:50]:
                print("  would remove", repo, o)
        return 0

    def commit(ops, msg, repo):
        for attempt in range(10):
            try:
                h = api.repo_info(repo, repo_type="dataset").sha
                api.create_commit(repo, operations=ops, repo_type="dataset", parent_commit=h, commit_message=msg)
                return True
            except HfHubHTTPError as e:
                code = getattr(getattr(e, "response", None), "status_code", 0)
                if code in (409, 412, 429, 500, 502, 503):
                    time.sleep(min(60, 3 * 2 ** attempt))
                    continue
                raise
            except ValueError:
                return False
        return False

    for repo, lst in old.items():
        for i in range(0, len(lst), 200):
            part = lst[i:i + 200]
            ok = commit([CommitOperationDelete(path_in_repo=p, is_folder=True) for p in part], f"prune: {len(part)} old runs", repo)
            print(f"{repo}: removed {i + len(part)} of {len(lst)}" + ("" if ok else " (that batch failed, skipped)"), flush=True)

    # The list, from what is stored.
    for attempt in range(10):
        head = api.repo_info(hf_store.REPO, repo_type="dataset").sha
        idx = hf_store.read_list(head, strict=True)
        idx.setdefault("models", {})
        added = 0
        for (m, r), (run, repo) in sorted(newest.items()):
            cur = ((idx["models"].get(m) or {}).get("regions") or {}).get(r) or {}
            if cur.get("run") and cur.get("run") >= run:
                continue
            try:
                man = requests.get(f"{hf_store.read_base(repo)}/models/{m}/{r}/{run}/manifest.json", timeout=60).json()
            except Exception:                           # noqa: BLE001
                continue
            hf_store._entry(idx, m, r, run, man, repo=repo)
            added += 1
        try:
            api.create_commit(hf_store.REPO, repo_type="dataset", parent_commit=head, commit_message=f"prune: list rebuilt ({added} entries)",
                              operations=[CommitOperationAdd(path_in_repo="models/list.json",
                                                             path_or_fileobj=json.dumps(idx, separators=(",", ":")).encode())])
            print(f"list rebuilt: {added} model/regions added or brought up to date, "
                  f"{sum(len(v.get('regions', {})) for v in idx['models'].values())} listed", flush=True)
            return 0
        except HfHubHTTPError as e:
            if getattr(getattr(e, "response", None), "status_code", 0) in (409, 412, 429, 500, 502, 503):
                time.sleep(min(60, 3 * 2 ** attempt))
                continue
            raise
    return 1


def squash(dry):
    """Squash each dataset's history to one commit (Dec 7, 2026). Removed runs stay in a dataset's history, and
    Hugging Face counts that history against the account's storage: 6.9 TB, after which every upload failed with
    403 "exceeded your public storage space". The newest runs are kept; only the old history goes."""
    from huggingface_hub.utils import HfHubHTTPError
    api = hf_store._api()
    for repo in [hf_store.REPO] + [x for x in hf_store.DATA_REPOS if x != hf_store.REPO]:
        if dry:
            print(f"squash {repo}: would squash its history", flush=True)
            continue
        for attempt in range(6):
            try:
                api.super_squash_history(repo_id=repo, repo_type="dataset", commit_message="Squash history: old runs freed")
                print(f"squash {repo}: done", flush=True)
                break
            except HfHubHTTPError as e:
                print(f"squash {repo}: {getattr(getattr(e, 'response', None), 'status_code', '?')}, trying again", flush=True)
                time.sleep(min(120, 10 * 2 ** attempt))


if __name__ == "__main__":
    rc = main()
    squash("--dry-run" in sys.argv)
    sys.exit(rc)
