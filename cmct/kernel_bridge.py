"""
Python ctypes Bridge to the Native C11 L1-Resident Microcolumn Kernel
=====================================================================
Provides zero-copy float32 execution of the `O(1)` shared microcolumn bank
pinned in CPU L1D cache, plus direct silicon benchmarking vs `O(L * D^2)` DRAM GEMV.
"""

import ctypes
import os
import platform
from typing import Optional

import numpy as np
import torch

from .microcolumn import CorticalMicrocolumnBank


def _default_lib_path() -> str:
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    system = platform.system().lower()
    if "windows" in system:
        lib_name = "cortical_l1_kernel.dll"
    elif "darwin" in system:
        lib_name = "libcortical_l1_kernel.dylib"
    else:
        lib_name = "libcortical_l1_kernel.so"
    return os.path.join(root, "kernel", lib_name)


class L1MicrocolumnKernel:
    """Wrapper around compiled `cortical_l1_kernel` C11 shared library."""

    def __init__(self, lib_path: Optional[str] = None):
        path = lib_path or _default_lib_path()
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"Compiled C11 kernel not found at '{path}'. Run `python kernel/build_kernel.py` first."
            )
        self.lib_path = path
        self._lib = ctypes.CDLL(path)

        f_ptr = ctypes.POINTER(ctypes.c_float)
        self._lib.cmct_eval_microcolumns_f32.argtypes = [
            f_ptr,  # patches: (K, r_in)
            f_ptr,  # weights: (K, M)
            f_ptr,  # W_g: (M, r_in, h)
            f_ptr,  # b_g: (M, h)
            f_ptr,  # W_u: (M, r_in, h)
            f_ptr,  # b_u: (M, h)
            f_ptr,  # W_d: (M, h, r_out)
            f_ptr,  # b_d: (M, r_out)
            f_ptr,  # out: (K, r_out)
            ctypes.c_int,  # K
            ctypes.c_int,  # M
            ctypes.c_int,  # r_in
            ctypes.c_int,  # h_col
            ctypes.c_int,  # r_out
        ]
        self._lib.cmct_eval_microcolumns_f32.restype = None

        self._lib.cmct_bench_l1_microcolumns_us.argtypes = [
            ctypes.c_int,  # num_layers
            ctypes.c_int,  # k_zones
            ctypes.c_int,  # m_circuits
            ctypes.c_int,  # r_in
            ctypes.c_int,  # h_col
            ctypes.c_int,  # r_out
            ctypes.c_int,  # iters
        ]
        self._lib.cmct_bench_l1_microcolumns_us.restype = ctypes.c_double

        self._lib.cmct_bench_dram_dense_swiglu_us.argtypes = [
            ctypes.c_int,  # num_layers
            ctypes.c_int,  # d_model
            ctypes.c_int,  # d_ff
            ctypes.c_int,  # tied_albert (0 = untied L layers, 1 = ALBERT 1 shared D x d_ff layer)
            ctypes.c_int,  # iters
        ]
        self._lib.cmct_bench_dram_dense_swiglu_us.restype = ctypes.c_double

    def eval_bank(
        self,
        bank: CorticalMicrocolumnBank,
        patches: torch.Tensor,
        dispatch_weights: torch.Tensor,
    ) -> torch.Tensor:
        """
        Executes `bank` on `patches` `(K, r_in)` with `dispatch_weights` `(K, M)` in C11.
        """
        p_np = np.ascontiguousarray(patches.detach().cpu().numpy(), dtype=np.float32)
        w_np = np.ascontiguousarray(dispatch_weights.detach().cpu().numpy(), dtype=np.float32)
        wg = np.ascontiguousarray(bank.W_g.detach().cpu().numpy(), dtype=np.float32)
        bg = np.ascontiguousarray(bank.b_g.detach().cpu().squeeze(1).numpy(), dtype=np.float32)
        wu = np.ascontiguousarray(bank.W_u.detach().cpu().numpy(), dtype=np.float32)
        bu = np.ascontiguousarray(bank.b_u.detach().cpu().squeeze(1).numpy(), dtype=np.float32)
        wd = np.ascontiguousarray(bank.W_d.detach().cpu().numpy(), dtype=np.float32)
        bd = np.ascontiguousarray(bank.b_d.detach().cpu().squeeze(1).numpy(), dtype=np.float32)

        k_zones = p_np.shape[0]
        out = np.zeros((k_zones, bank.r_out), dtype=np.float32)
        f_ptr = ctypes.POINTER(ctypes.c_float)

        self._lib.cmct_eval_microcolumns_f32(
            p_np.ctypes.data_as(f_ptr),
            w_np.ctypes.data_as(f_ptr),
            wg.ctypes.data_as(f_ptr),
            bg.ctypes.data_as(f_ptr),
            wu.ctypes.data_as(f_ptr),
            bu.ctypes.data_as(f_ptr),
            wd.ctypes.data_as(f_ptr),
            bd.ctypes.data_as(f_ptr),
            out.ctypes.data_as(f_ptr),
            k_zones,
            bank.num_circuits,
            bank.r_in,
            bank.h_col,
            bank.r_out,
        )
        return torch.from_numpy(out)

    def bench_l1_microcolumns_us(
        self,
        num_layers: int,
        k_zones: int,
        m_circuits: int = 1,
        r_in: int = 36,
        h_col: int = 32,
        r_out: int = 16,
        iters: int = 200,
    ) -> float:
        """Returns average microseconds per token across `num_layers` (`m_circuits=1` simulates Top-1 STE)."""
        return float(
            self._lib.cmct_bench_l1_microcolumns_us(
                num_layers, k_zones, m_circuits, r_in, h_col, r_out, iters
            )
        )

    def bench_dram_dense_swiglu_us(
        self,
        num_layers: int,
        d_model: int,
        d_ff: int,
        tied_albert: bool = False,
        iters: int = 200,
    ) -> float:
        """Returns average microseconds per token for `O(L*D^2)` untied or `O(D^2)` ALBERT SwiGLU."""
        return float(
            self._lib.cmct_bench_dram_dense_swiglu_us(
                num_layers, d_model, d_ff, 1 if tied_albert else 0, iters
            )
        )
