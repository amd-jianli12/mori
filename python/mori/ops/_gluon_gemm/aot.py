# Copyright © Advanced Micro Devices, Inc. All rights reserved.
#
# MIT License
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
"""Build the fused operators' code objects ahead of time.

    python -m mori.ops._gluon_gemm.aot --arch gfx950 [--models 1b 13b] [--jobs N]

Compiles the support matrix (:mod:`mori.ops._gluon_gemm.support`) into a store
that :func:`mori.ops._gluon_gemm.store.load` finds without compiling: the
installed package's (or ``--out``). Needs Triton and the CCO device library (or
hipcc to build it), but no GPU, so it runs where an image is built.
"""

import argparse
import re
import shutil
import sys
import time
from pathlib import Path

from mori.ops._gluon_gemm import store, support


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="python -m mori.ops._gluon_gemm.aot")
    p.add_argument("--arch", nargs="+", default=["gfx950"])
    p.add_argument("--out", type=Path, default=store.default_dir())
    p.add_argument("--models", nargs="+", choices=sorted(support.MODELS))
    p.add_argument("--jobs", type=int, default=None, help="compiling processes")
    p.add_argument("--list", action="store_true", help="only count the variants")
    p.add_argument(
        "--clean",
        action="store_true",
        help="remove the stores of other sources for these archs (a build ships "
        "the directory as it is)",
    )
    a = p.parse_args(argv)
    todo = support.shipped_specs(a.models)
    if a.list:
        print(f"{len(todo)} variants")
        return 0
    for arch in a.arch:
        t0 = time.time()
        dest = store.ship(todo, a.out, arch, jobs=a.jobs)
        if a.clean:
            for other in (a.out / arch).iterdir():
                if other != dest and re.fullmatch("[0-9a-f]{16}", other.name):
                    shutil.rmtree(other)
        print(f"{len(todo)} variants for {arch} in {dest} ({time.time() - t0:.0f} s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
