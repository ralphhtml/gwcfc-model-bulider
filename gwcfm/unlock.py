#!/usr/bin/env python3
"""
Unlock GWCFM (the Guta Weather and Climate Forecasting Model) for development.

gwcfm.bin is GWCFM's source, its tests, and its radar truth set and scorer, packed (tar.gz) and encrypted with
AES-256 (openssl enc -aes-256-cbc -pbkdf2 -iter 200000), the same way pipeline.bin is kept in this public
repository: nobody reading the repository can read it.

The password is the GWCFM_BUNDLE_PASS secret (the owner keeps it; it is never in this repository). With it:

    GWCFM_BUNDLE_PASS=... python3 gwcfm/unlock.py           # unpacks to gwcfm/plain/ (ignored by git)
    GWCFM_BUNDLE_PASS=... python3 gwcfm/unlock.py --pack    # packs gwcfm/plain/GWCFM back into gwcfm.bin

Work in gwcfm/plain/, then --pack and commit gwcfm.bin. Never commit gwcfm/plain/.
"""
import os
import subprocess
import sys
import tarfile
import io

HERE = os.path.dirname(os.path.abspath(__file__))
BIN = os.path.join(HERE, "gwcfm.bin")
PLAIN = os.path.join(HERE, "plain")
ARGS = ["-aes-256-cbc", "-pbkdf2", "-iter", "200000", "-pass", "env:GWCFM_BUNDLE_PASS"]


def main():
    if not os.environ.get("GWCFM_BUNDLE_PASS"):
        sys.exit("GWCFM_BUNDLE_PASS is not set (it is the owner's secret, never stored in this repository)")
    if "--pack" in sys.argv:
        buf = io.BytesIO()
        with tarfile.open(fileobj=buf, mode="w:gz") as tf:
            tf.add(os.path.join(PLAIN, "GWCFM"), arcname="GWCFM",
                   filter=lambda ti: None if "/.git" in ti.name or ti.name.endswith(".pyc") else ti)
        out = subprocess.run(["openssl", "enc", "-salt", *ARGS, "-out", BIN], input=buf.getvalue(), capture_output=True)
        if out.returncode:
            sys.exit("packing failed: " + out.stderr.decode(errors="replace"))
        print("packed", BIN)
        return
    dec = subprocess.run(["openssl", "enc", "-d", *ARGS, "-in", BIN], capture_output=True)
    if dec.returncode:
        sys.exit("wrong password, or gwcfm.bin is damaged")
    os.makedirs(PLAIN, exist_ok=True)
    with tarfile.open(fileobj=io.BytesIO(dec.stdout), mode="r:gz") as tf:
        tf.extractall(PLAIN, filter="data")
    print("unpacked to", os.path.join(PLAIN, "GWCFM"))


if __name__ == "__main__":
    main()
