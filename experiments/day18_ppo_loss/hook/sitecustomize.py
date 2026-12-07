"""Day 18: Python imports this module at start-up in every process that has hook/ on PYTHONPATH (verl_step.sh puts it
there; the driver, the raylet and every Ray worker inherit it). It does nothing unless DAY18_TRACE_DIR is set; then it
installs the import-time patches in verl_trace.py. A failure here must never break verl: it is printed and ignored.
(This shadows Ubuntu's /usr/lib/python3.12/sitecustomize.py, which only installs apport's crash handler.)"""
import os

if os.environ.get("DAY18_TRACE_DIR"):
    try:
        import verl_trace

        verl_trace.install()
    except Exception as e:  # noqa: BLE001
        import sys

        print(f"[day18 trace] not installed: {e!r}", file=sys.stderr)
