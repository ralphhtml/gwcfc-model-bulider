# GWCFM

The Guta Forecasting Center's own forecast model (the Guta Weather and Climate Forecasting Model), developed here
while it is built up and checked. It is not shown on https://radar.gwcfc.net/ until it is ready.

- `gwcfm.bin` holds its source, tests, and the radar truth set and scorer used to grade it, encrypted (AES-256), the
  same way `pipeline.bin` is kept: nobody reading this public repository can read it.
- `unlock.py` unpacks it to `gwcfm/plain/` (ignored by git) for the owner, with the `GWCFM_BUNDLE_PASS` secret, and
  packs it back after changes.
