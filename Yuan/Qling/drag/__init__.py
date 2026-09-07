"""Nova2 tabletop-drag RL package (Qling).

Known gotcha of the `one` conda env: matplotlib must be imported BEFORE
torch, or its C extension fails with CXXABI_1.3.15 missing. The IJRR
import chain (Yuan.IJRR.env.env -> one/__init__ -> one/utils/constant)
pulls matplotlib, so pre-import it here while torch is not yet loaded.
"""
try:
    import matplotlib  # noqa: F401  (must precede torch in this env)
except Exception:
    pass
