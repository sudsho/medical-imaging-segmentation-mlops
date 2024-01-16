"""Single CLI entrypoint exposing preprocess / train / eval / predict / export."""
from __future__ import annotations

import argparse
import sys


def main(argv=None):
    p = argparse.ArgumentParser(prog="med-seg")
    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("preprocess")
    sub.add_parser("train")
    sub.add_parser("eval")
    sub.add_parser("predict")
    sub.add_parser("export")

    args, rest = p.parse_known_args(argv)
    sys.argv = [args.cmd] + rest

    if args.cmd == "preprocess":
        from . import preprocess
        return preprocess.main()
    if args.cmd == "train":
        from . import train
        return train.main()
    if args.cmd == "eval":
        from . import eval as ev
        return ev.main()
    if args.cmd == "predict":
        from . import predict as pr
        return pr.main()
    if args.cmd == "export":
        from . import export
        return export.main()
    raise SystemExit(f"unknown cmd: {args.cmd}")


if __name__ == "__main__":
    main()
