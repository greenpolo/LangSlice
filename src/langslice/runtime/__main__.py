"""``python -m langslice.runtime service | worker ADDRESS``: the engine service or one worker."""

import sys

from langslice.runtime.executor import main

main(sys.argv[1:])
