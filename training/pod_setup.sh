#!/usr/bin/env bash
# Install the training stack inside the vLLM pod.
#
# The pod's Python packages live on the container disk and vanish on every restart;
# /workspace survives.  Everything here is installed with --no-deps on purpose: the
# image already pins torch 2.14 and transformers for vLLM 0.34, and a dependency
# resolve would upgrade them and break serving.
set -euo pipefail

python3 -m pip install --no-deps -q \
    trl peft accelerate datasets multiprocess dill pandas pyyaml xxhash scipy nashpy pytest

python3 - <<'PY'
import vllm, trl, peft, datasets, pyarrow, nashpy, scipy
print(f"vllm {vllm.__version__} trl {trl.__version__} peft {peft.__version__} "
      f"datasets {datasets.__version__} scipy {scipy.__version__}")
PY
