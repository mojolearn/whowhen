# SPDX-FileCopyrightText: 2026 Andrew Hendel
# SPDX-License-Identifier: Apache-2.0
"""Running whowhen's independent tasks (a repeat of a test, a column set's fit).

Serial by measurement, not by default: almost all of a task's time is one GradientBoosting fit in
libmojolearn_core, which spreads itself over the cores, and concurrent fits there contend instead
of adding throughput. Measured on an Apple M-series Mac (10 cores), 2026-12-08, fits of 20,000 x
27 (the pair tests' size): one fit 2.9 s wall at 2.1 busy cores; four fits on four threads 10.2 s
wall (11.7 s one after another) at 47 s of CPU (24 s one after another). Running whowhen's tasks on
a Mojo thread pool around those fits (max.algorithm.sync_parallelize) spun for minutes at about
three busy cores on work that takes 8.6 s serially: the fits' own splits nest inside the pool.

So the cores are used inside each fit, and the place to raise the busy-core count is mojolearn's
GradientBoosting (its share of a fit that runs on one core, and its concurrent fits), not here.
Each task still writes only its own result slot, so a parallel runner can replace this one
without changing a bit of the results.
"""


def run_tasks[F: def(Int) -> None](ref func: F, n: Int):
    """func(0) .. func(n - 1), one after another (see the module note)."""
    for i in range(n):
        func(i)
