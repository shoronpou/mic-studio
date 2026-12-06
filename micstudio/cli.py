"""Command line: python -m micstudio <command>."""
from __future__ import annotations

import argparse
import json
import sys

from . import __version__, config


def _cmd_devices(a):
    from .devices import list_devices
    print(list_devices())


def _cmd_live(a):
    from .live import run_live
    snap = run_live(a.chain, a.input, a.output, target_q=a.target_q, seconds=a.seconds,
                    status_file=a.status_file, quiet=a.quiet, watch=not a.no_watch)
    if a.seconds is not None:
        print(json.dumps(snap, indent=1))


def _cmd_render(a):
    from .render import render_file
    res = render_file(a.input, a.output, config.load_chain(a.chain))
    print(f"wrote {a.output}  {res['seconds']:.1f} s  rtf={res['rtf']:.3f}  peak={res['peak_dbfs']:.1f} dBFS")


def _cmd_calibrate(a):
    from .render import calibrate_gain
    r = calibrate_gain(a.input, config.load_chain(a.chain), a.target_lufs)
    print(f"typical speech level {r['short_term_lufs_median']:.1f} LUFS; target {r['target_lufs']:.1f}. "
          f"Add {r['adjust_db']:+.2f} dB to the last gain stage of the chain.")


def _cmd_chains(a):
    print("\n".join(config.list_chains()))


def _cmd_models(a):
    from .models_fetch import check, download
    if a.action == "download":
        sys.exit(download(a.which, accept_nisqa_license=a.accept_nisqa_license))
    sys.exit(check())


def main(argv=None):
    p = argparse.ArgumentParser(prog="micstudio", description=__doc__)
    p.add_argument("--version", action="version", version=f"micstudio {__version__}")
    p.add_argument("--data", help="data directory (default: $MIC_STUDIO_DATA or ./data)")
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("devices", help="list audio devices (index, direction, name, host API)")
    s.set_defaults(fn=_cmd_devices)

    s = sub.add_parser("live", help="microphone -> chain -> output device (e.g. a virtual cable)")
    s.add_argument("--input", required=True, help='microphone: device index or (part of) the name, e.g. "Razer Barracuda X"')
    s.add_argument("--output", required=True, help='where to send the result, e.g. "CABLE Input" (VB-CABLE)')
    s.add_argument("--chain", default="starter", help="chain name or JSON path (see `micstudio chains`)")
    s.add_argument("--target-q", type=int, default=3, help="output buffer in 10 ms blocks (default 3)")
    s.add_argument("--seconds", type=float, help="stop after N seconds and print statistics as JSON")
    s.add_argument("--status-file", help="write statistics as JSON to this file every second")
    s.add_argument("--no-watch", action="store_true", help="do not reload the chain file when it changes")
    s.add_argument("--quiet", action="store_true")
    s.set_defaults(fn=_cmd_live)

    s = sub.add_parser("render", help="process a recording offline with a chain")
    s.add_argument("input")
    s.add_argument("output")
    s.add_argument("--chain", default="starter")
    s.set_defaults(fn=_cmd_render)

    s = sub.add_parser("calibrate", help="suggest the output gain so speech lands on a target loudness")
    s.add_argument("input", help="a recording of you talking normally (>= 10 s)")
    s.add_argument("--chain", default="starter")
    s.add_argument("--target-lufs", type=float, default=-20.0)
    s.set_defaults(fn=_cmd_calibrate)

    s = sub.add_parser("chains", help="list available chains")
    s.set_defaults(fn=_cmd_chains)

    s = sub.add_parser("models", help="check or download third-party model weights")
    s.add_argument("action", choices=["check", "download"])
    s.add_argument("which", nargs="?", default="dpdfnet", choices=["dpdfnet", "nisqa", "all"],
                   help="what to download (default dpdfnet; nisqa is CC BY-NC-SA, see README)")
    s.add_argument("--accept-nisqa-license", action="store_true",
                   help="confirm you accept CC BY-NC-SA 4.0 for the NISQA weights (non-commercial use only)")
    s.set_defaults(fn=_cmd_models)

    a = p.parse_args(argv)
    if a.data:
        import os
        os.environ["MIC_STUDIO_DATA"] = a.data
    a.fn(a)


if __name__ == "__main__":
    main()
