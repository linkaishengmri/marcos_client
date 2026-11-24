Array compiler preparation optimization
========================================

This repository and its sibling MaSeqMimo worktree use branch
``codex/prepare-fast-20261124``. Use the two worktrees together. The original
client directory remains on ``mimo_vib_stop``.

``compile_arrays.ordered_events`` constructs a contiguous int64 changelist,
preserving the legacy per-channel stable sort, global gradient-pair stable
sort, SPI adjustments, and final stable sort. It calls the existing instruction
generator. ``bdata_fast`` accepts this array without an additional copy.

Supported fast modes are USE_BDATA_FAST 1 and 3 above 20,000 events. Small
programs, unsupported array types, debug modes, and SPI-warning cases retain
the old path. Set ``marcompile.USE_ARRAY_COMPILER = False`` to disable the
array path. No PS/FPGA protocol, transport, instruction encoding, or hardware
configuration has changed.

Run ``python -m unittest test_compile_arrays -v`` for byte comparisons across
OCRA1, OCRA1_5761, GPA-FHDO, trigger values, stable timestamp ties, the size
threshold, and fallback behavior. A separate check ensures real uint16
hardware latencies do not accidentally disable acceleration.

The companion MaSeqMimo/PREPARATION_PERFORMANCE.rst documents complete TSE
measurements and the frozen-baseline regression command. For 256 x 256 x 10,
combined changes reduced measured preparation wall time from 54.362 seconds
to 10.903-11.402 seconds, with all 5,628,343 machine words byte-identical.
No hardware or packaging validation was performed.
