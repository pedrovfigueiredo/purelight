from __future__ import annotations

import argparse
import datetime
import os
import sys
from pathlib import Path

import mitsuba as mi

mi.set_variant("cuda_ad_rgb")

repo_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if repo_root not in sys.path:
    sys.path.insert(0, repo_root)

from vis_scripts.mitsuba_scripts.luminaire.integrator import CustomPath
from vis_scripts.mitsuba_scripts.luminaire.scene_cli import run_cli


class _Tee:
    def __init__(self, *streams) -> None:
        self._streams = streams

    def write(self, data):
        for s in self._streams:
            try:
                s.write(data)
            except Exception:
                pass
        return len(data)

    def flush(self):
        for s in self._streams:
            try:
                s.flush()
            except Exception:
                pass

    def isatty(self) -> bool:
        return any(getattr(s, "isatty", lambda: False)() for s in self._streams)


def _install_output_logging() -> None:
    pre_parser = argparse.ArgumentParser(add_help=False)
    pre_parser.add_argument("--out_dir", type=str, default="outputs")
    args_known, _ = pre_parser.parse_known_args()

    out_dir = Path(args_known.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "render.log"

    log_file = open(log_path, "a", buffering=1, encoding="utf-8")
    log_file.write(
        f"\n===== run started {datetime.datetime.now().isoformat(timespec='seconds')} "
        f"=====\ncmd: {' '.join(sys.argv)}\n"
    )

    sys.stdout = _Tee(sys.stdout, log_file)
    sys.stderr = _Tee(sys.stderr, log_file)


mi.register_integrator("mypath", lambda props: CustomPath(props))


if __name__ == "__main__":
    _install_output_logging()
    run_cli(integrator_type="mypath", integrator_profile="default")
