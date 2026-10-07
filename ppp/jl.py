"""Boot Julia against the ppp pricing engine (labeling + enumerator)."""

import logging
import os
import sys
import time

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

_MAIN = None


def boot_julia(logger=None):
    """Start Julia and include ppp's ESPPRC engine; return the cached `Main` proxy.

    Compiling takes ~15s, so a process should boot once and reuse the module.
    """
    global _MAIN
    if _MAIN is not None:
        return _MAIN
    logger = logger or logging.getLogger("ppp")
    t0 = time.time()
    logger.info("Starting Julia (first call compiles; subsequent calls are fast)...")
    from julia.api import Julia
    Julia(compiled_modules=False)
    from julia import Main
    Main.include(os.path.join(HERE, "ppp", "julia_src", "ESPPRC_include.jl"))
    logger.info("Julia ready in %.1fs.", time.time() - t0)
    _MAIN = Main
    return Main
