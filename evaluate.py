"""Evaluate a fixed workflow."""

import sys

from scripts.cli import main

if __name__ == "__main__":
    raise SystemExit(main(["evaluate", *sys.argv[1:]]))
