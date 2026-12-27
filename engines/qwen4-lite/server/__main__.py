"""`python -m server ...` starts the HTTP server. See `server/README.md` for the options."""
import sys

from .launch import main

if __name__ == "__main__":
    sys.exit(main())
