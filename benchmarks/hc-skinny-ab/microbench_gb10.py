#!/usr/bin/env python3
"""GB10 (SM121) microbenchmark for:
1. Fused HyperConnection up+gate+mix (CuTe DSL small-M + Triton prefill) vs unfused F.linear + hc_gate_mix
2. CuTe DSL skinny GEMM vs cuBLAS for TP=2 Qwen4 + DFlash2 BF16 shapes
"""
import json
import torch
import torch.nn.functional as F

from vllm.model_executor.kernels.linear.cute_dsl.skinny_gemm import (
    SkinnyGemmConfig,
    shape_dynamic_skinny_gemm,
)
from vllm.models.qwen4_exp.nvidia.ops.hc import (
    hc_gate_mix,
    hc_up_gate_mix_small_m_supported,
    hc_up_gate_mix_triton,
    hc_up_gate_mix_triton_supported,
)
from vllm.models.qwen4_exp.nvidia.ops.cute_dsl.hc_up_gate_mix_small_m import (
    hc_up_gate_mix_small_m,
)


def bench_fn(fn, iters=60, warmup=10):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    s = torch.cuda.Event(enable_timing=True)
    e = torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(iters):
        fn()
    e.record()
    torch.cuda.synchronize()
    return s.elapsed_time(e) * 1000.0 / iters  # us


def bench_hc():
    print("\n================ 1. HyperConnection up+gate+mix (H=2048, R=256, HC=4) ================", flush=True)
    H, R, HC = 2048, 256, 4
    w_up = torch.randn(HC * H, R, dtype=torch.bfloat16, device="cuda") * 0.02
    print("small_m_supported:", hc_up_gate_mix_small_m_supported(w_up, HC))
    print("triton_supported: ", hc_up_gate_mix_triton_supported(w_up, HC))

    # Small M: CuTe DSL vs unfused
    print("\n--- Small-M decode (CuTe DSL vs unfused F.linear + hc_gate_mix) ---", flush=True)
    hc_small_results = {}
    for M in [1, 2, 4, 6, 8, 12, 16, 20, 24, 32, 48, 64]:
        low = torch.randn(M, R, dtype=torch.bfloat16, device="cuda") * 0.1
        xn = torch.randn(M, HC * H, dtype=torch.bfloat16, device="cuda") * 0.5
        ref = hc_gate_mix(xn, F.linear(low, w_up), HC)
        unfused_us = bench_fn(lambda: hc_gate_mix(xn, F.linear(low, w_up), HC), iters=80, warmup=15)
        try:
            out = hc_up_gate_mix_small_m(low, xn, w_up)
            err = (out - ref).abs().max().item()
            rel = err / (ref.abs().max().item() + 1e-6)
            fused_us = bench_fn(lambda: hc_up_gate_mix_small_m(low, xn, w_up), iters=80, warmup=15)
            ratio = unfused_us / fused_us
            # 81 calls per step -> ms saved per step
            saved_ms_81 = (unfused_us - fused_us) * 81.0 / 1000.0
            print(
                f"  M={M:3d}: unfused={unfused_us:6.2f}us  small_m={fused_us:6.2f}us  "
                f"speedup={ratio:5.2f}x  saved/step(81x)={saved_ms_81:+.2f}ms  max_err={err:.4f} (rel={rel:.4f})",
                flush=True,
            )
            hc_small_results[M] = {
                "unfused_us": round(unfused_us, 2),
                "fused_us": round(fused_us, 2),
                "speedup": round(ratio, 3),
                "saved_ms_81": round(saved_ms_81, 3),
                "max_err": round(err, 5),
            }
        except Exception as exc:
            print(f"  M={M:3d}: FAILED: {exc}", flush=True)

    # Large M: Triton vs unfused
    print("\n--- Prefill / Large-M (Triton vs unfused F.linear + hc_gate_mix) ---", flush=True)
    hc_triton_results = {}
    for M in [128, 256, 512, 1024, 2048, 4096, 8192, 16384]:
        low = torch.randn(M, R, dtype=torch.bfloat16, device="cuda") * 0.1
        xn = torch.randn(M, HC * H, dtype=torch.bfloat16, device="cuda") * 0.5
        ref = hc_gate_mix(xn, F.linear(low, w_up), HC)
        iters = 30 if M <= 4096 else 12
        unfused_us = bench_fn(lambda: hc_gate_mix(xn, F.linear(low, w_up), HC), iters=iters, warmup=5)
        try:
            out = hc_up_gate_mix_triton(low, xn, w_up)
            err = (out - ref).abs().max().item()
            rel = err / (ref.abs().max().item() + 1e-6)
            fused_us = bench_fn(lambda: hc_up_gate_mix_triton(low, xn, w_up), iters=iters, warmup=5)
            ratio = unfused_us / fused_us
            saved_ms_81 = (unfused_us - fused_us) * 81.0 / 1000.0
            print(
                f"  M={M:5d}: unfused={unfused_us:8.1f}us  triton={fused_us:8.1f}us  "
                f"speedup={ratio:5.2f}x  saved/chunk(81x)={saved_ms_81:+.2f}ms  max_err={err:.4f} (rel={rel:.4f})",
                flush=True,
            )
            hc_triton_results[M] = {
                "unfused_us": round(unfused_us, 1),
                "fused_us": round(fused_us, 1),
                "speedup": round(ratio, 3),
                "saved_ms_81": round(saved_ms_81, 2),
                "max_err": round(err, 5),
            }
        except Exception as exc:
            print(f"  M={M:5d}: FAILED: {exc}", flush=True)
    return {"small_m": hc_small_results, "triton": hc_triton_results}


def bench_skinny():
    print("\n================ 2. TP=2 Qwen4 + DFlash2 Skinny BF16 GEMMs ================", flush=True)
    assert shape_dynamic_skinny_gemm.is_available(), "skinny_gemm unavailable"
    SHAPES = [
        ("gdn.in_proj_ba_tp2", 32, 2048, 30),
        ("dflash.qkv_tp2", 1280, 2048, 5),
        ("dflash.o_proj_tp2", 2048, 1024, 5),
        ("dflash.gate_up_tp2", 6144, 2048, 5),
        ("dflash.down_tp2", 2048, 3072, 5),
        ("dflash.conv_proj", 512, 2048, 10),
        ("dflash.fc", 2048, 10240, 1),
    ]
    MS = [1, 2, 4, 8, 16]
    results = {}
    for name, N, K, count in SHAPES:
        w = torch.randn(N, K, dtype=torch.bfloat16, device="cuda") * 0.02
        for M in MS:
            x = torch.randn(M, K, dtype=torch.bfloat16, device="cuda") * 0.1
            ref = F.linear(x, w)
            cublas_us = bench_fn(lambda: F.linear(x, w), iters=60, warmup=10)
            best_us = 1e18
            best_cfg = None
            for bs in (64, 128, 256):
                for opb in (1, 2):
                    for ku in (1, 2, 4):
                        for vw in (4, 8):
                            cfg = SkinnyGemmConfig(
                                M, bs, opb, k_unroll=ku, vector_width=vw, static_k=K
                            )
                            try:
                                out = shape_dynamic_skinny_gemm(x, w, cfg)
                                if not torch.isfinite(out).all():
                                    continue
                                err = (out - ref).abs().max().item() / (ref.abs().max().item() + 1e-6)
                                if err > 0.05:
                                    continue
                                us = bench_fn(lambda c=cfg: shape_dynamic_skinny_gemm(x, w, c), iters=40, warmup=5)
                                if us < best_us:
                                    best_us = us
                                    best_cfg = dict(
                                        num_rows=M,
                                        block_size=bs,
                                        outputs_per_block=opb,
                                        k_unroll=ku,
                                        vector_width=vw,
                                        static_k=K,
                                    )
                            except Exception:
                                continue
            win = best_us < cublas_us
            speedup = (cublas_us / best_us) if best_cfg else 0.0
            saved_us = (cublas_us - best_us) * count if win else 0.0
            key = f"{N}x{K}x{M}"
            results[key] = {
                "name": name,
                "N": N,
                "K": K,
                "M": M,
                "count": count,
                "cublas_us": round(cublas_us, 2),
                "skinny_us": round(best_us, 2) if best_cfg else None,
                "speedup": round(speedup, 3),
                "saved_us_step": round(saved_us, 1),
                "win": win,
                "cfg": best_cfg,
            }
            print(
                f"  {name:20s} ({N:5d}x{K:5d}) M={M:2d}: cublas={cublas_us:6.2f}us  skinny={best_us:6.2f}us  "
                f"{'WIN ' if win else 'LOSE'} ({speedup:.2f}x, {saved_us:+.1f}us/step)  {best_cfg}",
                flush=True,
            )
    return results


def main():
    hc_res = bench_hc()
    sk_res = bench_skinny()
    print("\nJSON_START")
    print(json.dumps({"hc": hc_res, "skinny": sk_res}, indent=2))


if __name__ == "__main__":
    main()
