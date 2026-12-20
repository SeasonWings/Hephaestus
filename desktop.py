"""Windowed launcher. A dropped recording opens directly in the review UI."""

import multiprocessing
import sys

if __name__ == "__main__":
    multiprocessing.freeze_support()
    from hephaestus.__main__ import main

    if "--cli" in sys.argv:
        sys.argv.remove("--cli")
    else:
        sys.argv.insert(1, "--gui")
    raise SystemExit(main())
