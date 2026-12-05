#!/usr/bin/env python3
"""Opens the sealed logs of a run (the "sealed-logs-..." artifact of the site-* and deploy workflows).

Every step of those workflows writes what it prints into a file encrypted with AES-256, so the public log of this
public repository shows nothing of the site's code or server. The key is derived from the GWCFC_UPLOAD_KEY secret:
the same key file you keep for it.

    python3 unseal-logs.py path/to/upload-key.pem path/to/unzipped-artifact-folder
"""
import hashlib, pathlib, subprocess, sys

if len(sys.argv) != 3:
    sys.exit(__doc__)
key = pathlib.Path(sys.argv[1]).read_text()
body = "".join(ln.strip() for ln in key.splitlines() if ln.strip() and "-----" not in ln)
pw = hashlib.sha256(body.encode()).hexdigest()
for f in sorted(pathlib.Path(sys.argv[2]).glob("*.enc")):
    out = subprocess.run(["openssl", "enc", "-d", "-aes-256-cbc", "-pbkdf2", "-iter", "200000", "-pass", "pass:" + pw,
                          "-in", str(f)], capture_output=True)
    print(f"===== {f.name}")
    print(out.stdout.decode(errors="replace") if out.returncode == 0 else "(could not open: wrong key?)")
