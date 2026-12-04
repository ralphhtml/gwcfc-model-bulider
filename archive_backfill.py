"""Start the archive with the runs already on Hugging Face (Dec 4, 2026).

hf_store.send_run packs every new run of the models no public archive keeps (hf_store.ARCHIVE_MODELS) into the
archive datasets. The runs stored right now would otherwise be lost when their next run replaces them, so this packs
each of them once: it reads the run from its dataset, packs it (hf_store.pack_run), sends the pack and marks the list
entry with where the archive is and its first run. A run already packed is skipped, so it is safe to run again.

Usage: HF_TOKEN=... python3 archive_backfill.py [model ...]
"""
import json
import os
import shutil
import sys
import tempfile
import time

import hf_store


def mark(api, done):
    """One list commit for the (model, region, run, archive) just packed."""
    from huggingface_hub import CommitOperationAdd
    from huggingface_hub.utils import HfHubHTTPError
    for attempt in range(12):
        head = api.repo_info(hf_store.REPO, repo_type="dataset").sha
        idx = hf_store.read_list(head)
        for m, r, run, arc in done:
            ent = ((idx.get("models") or {}).get(m) or {}).get("regions", {}).get(r)
            if isinstance(ent, dict):
                hf_store._mark_arc(ent, run, arc)
        try:
            api.create_commit(hf_store.REPO, repo_type="dataset", parent_commit=head, commit_message=f"list: archive marks ({len(done)})",
                              operations=[CommitOperationAdd(path_in_repo="models/list.json",
                                                             path_or_fileobj=json.dumps(idx, separators=(",", ":")).encode())])
            return True
        except HfHubHTTPError as e:
            if getattr(getattr(e, "response", None), "status_code", 0) in (409, 412, 429, 500, 502, 503):
                time.sleep(min(60, 3 * 2 ** attempt))
                continue
            raise
    return False


def fetch_run(api, repo, m, r, run, flat):
    """Every file of one stored run into one folder (its sNN subfolders flattened), 16 at a time.

    Only the run's own folder is listed: a whole-dataset download lists every file in the dataset first (up to a
    million), which takes longer than the run itself."""
    from concurrent.futures import ThreadPoolExecutor
    import requests
    files = [x.path for x in api.list_repo_tree(repo, repo_type="dataset", path_in_repo=f"models/{m}/{r}/{run}", recursive=True)
             if getattr(x, "size", None) is not None]
    s = requests.Session()

    def one(path):
        for attempt in range(5):
            try:
                with s.get(f"{hf_store.read_base(repo)}/{path}", timeout=120, stream=True) as resp:
                    resp.raise_for_status()
                    with open(os.path.join(flat, path.rsplit("/", 1)[-1]), "wb") as fh:
                        for b in resp.iter_content(1 << 20):
                            fh.write(b)
                return
            except Exception:                           # noqa: BLE001
                time.sleep(2 * (attempt + 1))
        raise RuntimeError(f"could not read {path}")
    with ThreadPoolExecutor(16) as ex:
        list(ex.map(one, files))
    return len(files)


def main():
    only = set(sys.argv[1:])
    api = hf_store._api()
    models = (hf_store.read_list().get("models") or {})
    total = 0
    for m in sorted(models):
        if m not in hf_store.ARCHIVE_MODELS or (only and m not in only):
            continue
        done = []
        for r, ent in sorted((models[m].get("regions") or {}).items()):
            run, repo = ent.get("run"), ent.get("repo") or hf_store.REPO
            if not run:
                continue
            arc = hf_store.archive_repo_for(m)
            hf_store._api(arc)
            try:
                if api.file_exists(arc, hf_store.archive_path(m, r, run), repo_type="dataset"):
                    print(f"{m}/{r} {run}: already archived", flush=True)
                    done.append((m, r, run, arc))
                    continue
            except Exception:                           # noqa: BLE001
                pass
            tmp = tempfile.mkdtemp()
            try:
                flat = os.path.join(tmp, "flat")
                os.makedirs(flat)
                fetch_run(api, repo, m, r, run, flat)
                if not os.path.exists(os.path.join(flat, "manifest.json")):
                    print(f"{m}/{r} {run}: no manifest, skipped", flush=True)
                    continue
                hf_store.archive_run(flat, m, r, run, log=lambda s: print(s, flush=True))
                done.append((m, r, run, arc))
                total += 1
            except Exception as e:                      # noqa: BLE001
                print(f"{m}/{r} {run}: failed ({type(e).__name__})", flush=True)
            finally:
                shutil.rmtree(tmp, ignore_errors=True)
        if done:
            print(f"{m}: list marked" if mark(api, done) else f"{m}: list mark failed", flush=True)
    print(f"{total} runs packed", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
