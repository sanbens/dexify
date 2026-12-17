# Fast Training Path & Device Memory

Two switches — enabled by default — remove host synchronization from the training loop:

- **`algo.fast_step`** (`dexify/sim/fast_step.py`): the collector on `--backend unilab` runs as one fixed-shape pass over all environments (outcome, masked reset of ended worlds, and buffer write) with no host read per step. Ended worlds restart through `set_state_tensor_mask` instead of a packed reset (no mass restaging, no `forward` replay, no host mirror refresh), drawing start frames from per-object tables instead of dense masks. The step is captured as two CUDA graphs around the physics step, which the simulator keeps on its own graphs.
- **`algo.cuda_graphs`** (`dexify/core/cuda_graphs.py`): the world-model epoch, policy gradient, and critic fit each record into a CUDA graph after a few eager warmup iterations, using fused capturable Adam with a device-resident learning rate. Log metrics are read from the device once per log period, and the only host read per iteration is the policy gradient norm deciding whether to skip a spike step. This path runs `torch.compile` in `default` mode.

Smaller sync-free pieces are shared by both paths:
- The wrist limiter solves its 3x3 systems by Cramer's rule instead of `torch.linalg.solve` (no cuSOLVER call or host error check).
- The `cumprod` backward of the imagination rollout avoids host synchronization (`cumprod_without_host_sync`).
- Running normalizers never read their sample count on the host.
- The reset-frame sampler is rejection-free.

Set either switch to `false` for the eager path; checkpoints are fully interchangeable across eager and graphed paths, and any capture failure falls back to eager execution with a warning.

## `torch.compile` & GPU-Bound Optimizations

`torch.compile` is enabled by default (`algo.compile: true`). With Triton 3.8 (PyTorch 2.14), Inductor's LLVM backend previously aborted on fused pointwise hand-kinematics kernels when contracting multiply-adds (`Cannot BITCAST between types of different sizes`). `dexify/core/compile.py` configures Inductor to emit Triton kernels without FMA contraction so each operation rounds individually as in eager mode.

Once GPU-bound, additional gains come from removing redundant device work:
- The world model's object encoder embeds every resident object slot once per batch without encoding padded rows of oversized lazy SDF tables (`lazy_sdf_objects: 4000` vs. 1,280 objects in the HF release).
- Critic inputs for imagination rollouts and real TD windows are extracted in a single batched call instead of per step.
- The reset-frame sampler gathers each bin's softmax weight directly from its table slot instead of scattering padded rows.

## Device Memory Breakdown (4,096 Environments, UniLab)

The paper recipe at 4,096 environments uses roughly **46 GiB** on a single GPU with `--backend unilab`:

- **Simulator scratch (~11.5 GiB)**: MuJoCo-Warp allocates one GJK/EPA + multi-CCD scratch row per convex geom pair (`42 KB` per row for Dexify's convex object parts). `unisim` defaults to 200 pairs/world (33 GiB at 4,096 worlds), while the busiest step uses ~25 pairs/world. `sim.nccdmax` sets this budget (`64` per world by default; `0` keeps `unisim`'s default). Exceeding the budget drops extra pairs and logs a `MuJoCo-Warp overflow` warning.
- **Policy update CUDA graph pool (~17 GiB)**: saved activations of the 24-step imagined rollout at `algo.pi_batch_size=4096` (scales with `algo.pi_batch_size` and `algo.horizon`). Setting `models.policy.mlp_ckpt=true` recomputes policy MLPs during backward, saving ~5 GiB VRAM for ~5% step time.
- **Resident buffers (~12 GiB)**: resident object SDF grids (~3.5 GiB for the 1,280 HF objects), replay buffer (~4.9 GiB at `algo.buffer_steps=1000`), batched critic inputs (~1 GiB), and reset tables (~0.9 GiB).
