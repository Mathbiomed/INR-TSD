# --------------------------------------------------------------------------- #
# Environment setup                                                           #
# --------------------------------------------------------------------------- #

import os
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import random

import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf

from config import DATA_SEED, GLOBAL_TF_SEED


def configure_environment():
    """Configure the GPU, logging, plotting style, and determinism flags."""
    # Device visibility must be set before TensorFlow initialises its runtime.
    _configure_gpu()

    os.environ["PYTHONHASHSEED"] = str(GLOBAL_TF_SEED)
    os.environ["TF_DETERMINISTIC_OPS"] = "1"

    tf.get_logger().setLevel("ERROR")
    plt.style.use("default")

    tf.random.set_seed(GLOBAL_TF_SEED)
    np.random.seed(GLOBAL_TF_SEED)


def _configure_gpu():
    """Restrict TensorFlow to the first visible GPU and enable memory growth.

    Select a different card with ``CUDA_VISIBLE_DEVICES``, e.g.
    ``CUDA_VISIBLE_DEVICES=1 python main.py``. Without a GPU this is a no-op
    and TensorFlow runs on the CPU.
    """
    gpus = tf.config.list_physical_devices("GPU")
    if not gpus:
        return
    try:
        if not _gpu_supported_by_build(gpus[0]):
            # e.g. Blackwell (compute capability 12.x) with the official
            # TensorFlow <= 2.19 wheels: PTX JIT fails with CUDA_ERROR_INVALID_HANDLE.
            tf.config.set_visible_devices([], "GPU")
            print("[warn] This TensorFlow build has no CUDA kernels for the GPU's "
                  "architecture; running on the CPU instead.")
            return
        tf.config.set_visible_devices(gpus[0], "GPU")
        tf.config.experimental.set_memory_growth(gpus[0], True)
    except RuntimeError as err:  # runtime already initialised
        print(f"[warn] GPU configuration skipped: {err}. "
              f'To force the CPU, run with CUDA_VISIBLE_DEVICES="".')


def _arch_major(arch):
    """Major compute capability of 'sm_89', 'compute_90', 'sm_120' or '8.9'."""
    if "." in arch:
        return int(arch.split(".")[0])
    return int("".join(ch for ch in arch if ch.isdigit())) // 10


def _gpu_supported_by_build(gpu):
    """Whether this TensorFlow build ships kernels for the GPU's major architecture.

    CUDA binaries are only forward-compatible within a major architecture, so a
    GPU whose major compute capability is absent from the build is unusable.
    Returns True when this cannot be determined, leaving TensorFlow to try.
    """
    try:
        capability = tf.config.experimental.get_device_details(gpu).get("compute_capability")
        archs = tf.sysconfig.get_build_info().get("cuda_compute_capabilities") or []
        built_majors = {_arch_major(a) for a in archs}
    except Exception:
        return True
    if not capability or not built_majors:
        return True
    return capability[0] in built_majors


def seed_data_pipeline(seed=DATA_SEED):
    """Reset the Python and NumPy RNGs so each dataset is processed identically."""
    random.seed(seed)
    np.random.seed(seed)
