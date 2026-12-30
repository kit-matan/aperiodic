"""What the stand-alone program runs."""
import logging
import multiprocessing
import sys

from aperiodic.app import main

if __name__ == "__main__":
    # hdf5plugin complains about the compressions that aperiodic.spec leaves out
    logging.getLogger("hdf5plugin").setLevel(logging.CRITICAL)
    # a copy that was started to share the work does that, and goes no further
    multiprocessing.freeze_support()
    sys.exit(main())
