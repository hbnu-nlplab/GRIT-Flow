"""Run or resume GRIT-Flow workflow optimization."""

import sys

from scripts.cli import main

if __name__ == "__main__":
    raise SystemExit(main(["optimize", *sys.argv[1:]]))
