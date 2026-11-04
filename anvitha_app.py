"""Desktop window for ANVITHA (same as `python anvitha.py --desktop`)."""

import sys

from anvitha import main

if __name__ == "__main__":
    sys.argv.append("--desktop")
    main()
