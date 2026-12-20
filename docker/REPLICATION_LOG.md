---
venue: RAL
year: 2024
repo: btx0424__OmniDrones
url: https://github.com/btx0424/OmniDrones
commit: 9ce7c20
paper: "OmniDrones: An Efficient and Flexible Platform for Reinforcement Learning in Drone Control"
languages: Python (PyTorch, TorchRL, Isaac Sim)
ros: none
upstream_docker: none
replication_files: "CLAUDE.md, docker/Dockerfile.demo, docker/demo/run_demo.sh, docker/demo/parse_log.py"
base_image: nvcr.io/nvidia/isaac-sim:4.1.0
gpu_required: "yes"
data: none (simulation; drone USD assets bundled)
demo: "run_demo.sh: Track (Hummingbird, PPO policy) rollout throughput at 1024/2048/4096 parallel envs (paper Table III), then PPO training on Hover (Firefly, direct rotor control, 4096 envs) for the paper's 125M frames (Fig. 3a)"
run_command: "docker build -f docker/Dockerfile.demo -t osrr/btx0424__omnidrones:demo . && docker run --rm --gpus all -e NVIDIA_DRIVER_CAPABILITIES=all -e TRAIN_FRAMES=125000000 -v <out>:/out -e OUT_DIR=/out osrr/btx0424__omnidrones:demo"
result: success
result_detail: "RTX 3080 Laptop, Isaac Sim 4.1.0 + main: Track rollout FPS 100.5k / 200.6k / 355.8k at 1024/2048/4096 envs (paper RTX 4090 + Isaac Sim 2022.2.0: 196k / 385k / 732k), 4096/1024 scaling 3.54 (paper 3.73), so over 1e5 FPS and near-linear scaling hold at ~50% of the 4090 numbers; PPO Hover 125M frames trained in 15 min (paper: PPO agents train in 10-20 min), return 1044 at 8.5M frames, 1241 at 21M, 1328 at 125M, episode length 497.6/500, position error 4.6 cm, uprightness 0.998; [demo] RESULT: PASS. Return values are on the code's reward scale (max ~1550 per 500-step episode) and cannot be compared numerically with Fig. 3a (y-axis 0-600); train.py's final video evaluation crashes on Isaac Sim 4.1.0 after training"
fixes: "base image ENTRYPOINT (streaming app) cleared; torchrl 0.3.1/tensordict 0.3.2 installed with --no-deps to keep Isaac Sim's bundled torch 2.2.2+cu118; Isaac Lab v1.1.0 core extension installed (pinball.py imports omni.isaac.lab for every task) with --no-build-isolation and wheel; documented workaround get_world_poses(usd=usd) -> get_world_poses() in Isaac Sim's xform_prim_view.py; wandb.mode=offline; demo log parser handles tqdm-prefixed YAML lines"
image_size: 18.3 GB
build_minutes: 2
work_minutes: 80
date: "2026-12-20"
---

## Summary

OmniDrones is a GPU-parallel multirotor simulator for reinforcement learning, built on NVIDIA Isaac
Sim (PhysX) with TorchRL/TensorDict wrappers, a suite of single- and multi-agent tasks and RL
baselines. The paper makes two main claims. The first is efficiency: over 10^5 frames per second
during rollout collection, with near-linear scaling in the number of environments (Table III).
The second is baselines: PPO, SAC, DDPG and DQN on the single-agent tasks (Fig. 3a), with
"PPO-based agents can be trained within 10-20 minutes".

The repository's `main` targets Isaac Sim 4.1.0. The public NGC image
`nvcr.io/nvidia/isaac-sim:4.1.0` pulls anonymously (8.5 GB compressed, 17.4 GB unpacked); only
the EULA environment variable is needed, with no login. On an RTX 3080 Laptop GPU (16 GB), Track
throughput was 100k / 201k / 356k FPS at 1024 / 2048 / 4096 envs. That is about half of the paper's
RTX 4090 numbers, with the same near-linear scaling (x3.54 from 1024 to 4096 envs; paper x3.73).
PPO on Hover with the paper's 125M-frame budget trained in 15 minutes. The policy hovers: full
500-step episodes, 4.6 cm position error, uprightness 0.998. So both claims reproduce. The
absolute return values cannot be checked against Fig. 3a, because the reward scale in the released
code differs from the plotted one.

## Repository

- `omni_drones/`: `IsaacEnv` base and tasks (`envs/single/hover.py`, `track.py`, ...), drone models
  with bundled USD assets, PyTorch rotor dynamics and controllers, RL algorithms (`learning/`).
- `cfg/` Hydra configs (`base/env_base.yaml` 4096 envs, dt 0.016); `scripts/train.py` is the
  entry point (W&B logging; `wandb.mode=online` by default).
- `scripts_paper/` holds the W&B sweeps used for the paper. The paper was written against Isaac
  Sim 2022.2.0 (`release` branch; it needs Isaac Sim 2022.2.0 with Python 3.7, which has no
  anonymous container or pip package). This replication uses `main` (HEAD 9ce7c20) with Isaac Sim
  4.1.0, as the README now recommends.
- No upstream Dockerfile. No pretrained policies are released, so the RL results need training.

## Steps

1. **Paper and criteria.** I got arXiv 2309.12825 and fixed the pass criteria before running.
   Table III (RTX 4090, Isaac Sim 2022.2.0, 3-layer MLP policy) gives Track at 196,074 /
   385,027 / 732,109 FPS for 1024 / 2048 / 4096 envs. Fig. 3a gives PPO learning curves over 125M
   frames with 4096 envs. Criteria: (a) Track at 4096 envs >= 1e5 FPS and 4096/1024 FPS ratio >= 2.5;
   (b) PPO Hover final `train/stats.return` >= 350 (read from Fig. 3a's PPO curve of ~420-440).
2. **Isaac Sim availability and size.** `docker manifest inspect nvcr.io/nvidia/isaac-sim:4.1.0`
   worked anonymously: 37 layers, 8.47 GB compressed. Pulled with no login (17.4 GB unpacked).
   The pypi.nvidia.com `isaacsim-4.1.0.0` wheel is also public, but the container was simpler.
   The image bundles Python 3.10.14 and torch 2.2.2+cu118 (`omni.isaac.ml_archive`), as the docs
   require.
3. **Dockerfile.** `docker/Dockerfile.demo` installs hydra/omegaconf/wandb/moviepy/av/einops/pandas/
   setproctitle into Isaac Sim's Python. It installs `tensordict==0.3.2 torchrl==0.3.1` with `--no-deps`,
   so pip does not replace the bundled torch. Errors fixed along the way:
   - The base image's `ENTRYPOINT` is `runheadless.native.sh` (a streaming app), so the first test
     run only started a streaming server. Fix: `ENTRYPOINT []`.
   - `ModuleNotFoundError: No module named 'omni.isaac.lab'` comes from
     `omni_drones/envs/single/pinball.py`, which `omni_drones.envs` imports for every task. Fix:
     install the Isaac Lab v1.1.0 (the release for Isaac Sim 4.1.0) core extension
     `source/extensions/omni.isaac.lab` from the GitHub tarball. The editable install needed
     `--no-build-isolation` (a fresh setuptools' `develop` runs `python -m pip` outside Isaac Sim's
     environment: "No module named pip") and `wheel` (`invalid command 'bdist_wheel'`).
   - `TypeError: ArticulationView.get_world_poses() got an unexpected keyword argument 'usd'` is
     the known Isaac Sim 4.x incompatibility in the repo's `docs/source/troubleshooting.md`. Fix:
     the documented one-line `sed` on Isaac Sim's `xform_prim_view.py` (in the image, not in the
     repo).
4. **Smoke test** (Track, 1024 envs, 4 iterations). Training iterations ran at ~1e5 FPS. Then
   `train.py`'s final `evaluate()` crashed. It turns on rendering for a video, and PhysX reports
   `PxArticulationLink::setGlobalPose(): it is illegal to call this method if
   PxSceneFlag::eENABLE_DIRECT_GPU_API is enabled!` (1000x), followed by
   `Exception: Failed to get root link transforms from backend` and a segfault. This happens
   after the training loop, so training statistics are unaffected. However, `checkpoint_final.pt`
   is never written (it is saved after the evaluation). I did not fix it: it would need upstream
   changes to the render path.
5. **Demo script.** `docker/demo/run_demo.sh` runs `scripts/train.py` unchanged
   (`wandb.mode=offline`). It runs Track for 12 iterations at each env count and averages
   `rollout_fps` over iterations 2-12; this is the collector's frames/s during rollout, the paper's
   metric. It then trains PPO on Hover. `parse_log.py` reads the per-iteration YAML that `train.py`
   prints. The first version missed lines prefixed by tqdm output and looked for
   `train/return`; the actual key is `train/stats.return`.
6. **Full run.** Detached container with `TRAIN_FRAMES=125000000` (the paper's single-agent
   budget). Throughput took ~8 min including three Isaac Sim start-ups (~2 min each, mostly shader
   compilation). Training took 15:06 for 953 iterations (17 min wall with start-up). Peak GPU
   memory was ~6 GB. The GPU ran at 86-88 °C for the training part; it was not paused because the
   run was short.
7. **Return scale check.** Our returns (~1300) are about 3x the Fig. 3a values, so I compared the
   reward code. On `main`, on `release`, and in the first public commit (f8f65d3, 2023-09-29), the
   Hover reward per step is `pose + pose*(up + spin) + 0.1*exp(-effort)`. Its maximum is about 3.1,
   so a 500-step episode can reach about 1550. Fig. 3a's y-axis spans 0-600 for every task, so the
   plotted returns must use a different scale or normalisation, which the paper does not state.
   Criterion (b) therefore passes, but only on magnitude; it is not a like-for-like match with the
   figure. The per-step quantities below show what was learned.

## Result

```
[demo] throughput: Track, 1024 envs, 12 iterations
[demo] Track 1024 envs: rollout FPS = 100516
[demo] Track 2048 envs: rollout FPS = 200616
[demo] Track 4096 envs: rollout FPS = 355783
[demo] throughput check: PASS (4096 envs 355783 FPS >= 1e5; 4096/1024 ratio 3.54 >= 2.5)
[demo] training: PPO on Hover, 4096 envs, 125000000 frames
[demo] training exit code 1, wall time 1025 s
[demo] ~   0.5 M frames: train return    16.24
[demo] ~   8.5 M frames: train return  1043.67
[demo] ~  20.7 M frames: train return  1240.62
[demo] ~  45.5 M frames: train return  1292.59
[demo] ~  83.0 M frames: train return  1320.56
[demo] ~ 124.9 M frames: train return  1328.30
[demo] Hover PPO final train/stats.return (mean of last 3 reports) = 1327.64 (threshold 350)
[demo] RESULT: PASS
```

| Track rollout FPS | 1024 envs | 2048 envs | 4096 envs | 4096/1024 |
|---|---|---|---|---|
| Paper (RTX 4090, Isaac Sim 2022.2.0) | 196,074 ± 3,754 | 385,027 ± 6,688 | 732,109 ± 10,362 | 3.73 |
| This run (RTX 3080 Laptop, Isaac Sim 4.1.0) | 100,516 | 200,616 | 355,783 | 3.54 |
| Ratio to paper | 0.51 | 0.52 | 0.49 | |

Per-iteration FPS at 4096 envs (iterations 2-12) ranged from 318k to 369k.

Final Hover PPO training statistics (Firefly, direct rotor control, 125M frames):
`episode_len` 497.6 / 500, `pos_error` 0.046 m, `heading_alignment` 0.997, `uprightness` 0.998,
`return` 1328. The curve plateaus by ~20M frames, the same shape as the PPO curve in Fig. 3a. The
training loop took 15 min, consistent with the paper's "PPO-based agents can be trained within
10-20 minutes" (on a 4090), even though this GPU is about half as fast.

## How to reproduce

```bash
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/btx0424__OmniDrones.git
cd btx0424__OmniDrones
docker build -f docker/Dockerfile.demo -t osrr/btx0424__omnidrones:demo .   # pulls nvcr.io/nvidia/isaac-sim:4.1.0 (no login)
mkdir -p <out>
docker run --rm --gpus all -e NVIDIA_DRIVER_CAPABILITIES=all \
    -e TRAIN_FRAMES=125000000 -e OUT_DIR=/out -v <out>:/out osrr/btx0424__omnidrones:demo
# throughput only: -e TRAIN_FRAMES=0 ; default training budget is 50M frames
```

Needs an NVIDIA RTX GPU with Vulkan support (Isaac Sim needs the graphics capability even when
headless) and about 20 GB of disk for the image. Running the image accepts the NVIDIA Omniverse
EULA (`ACCEPT_EULA=Y` is set in the Dockerfile). Full logs per stage are written to `<out>`.

## Limitations / notes

- Software differs from the paper: Isaac Sim 4.1.0 and `main` instead of Isaac Sim 2022.2.0 and the
  `release` branch. The GPU differs too: RTX 3080 Laptop instead of RTX 4090.
- The Fig. 3a return values are not reproducible numerically. With the released reward, Hover
  returns reach ~1330 (max ~1550), while the paper plots ~440 on a 0-600 axis. The paper does not
  say how its curves are scaled. Only the curve shape, convergence speed and hover quality
  were compared.
- Only one seed, one task and one algorithm (PPO, Hover, Firefly: the `Hover.yaml` default; the
  paper's top row uses Hummingbird) were trained. SAC/DDPG/DQN and the multi-agent tasks were not
  run. Over-Hover throughput (Table III, second column) was not measured.
- `train.py`'s final evaluation (rendering a video) crashes on Isaac Sim 4.1.0 after training
  (PhysX direct-GPU-API `setGlobalPose` error), so no final checkpoint or video is saved. This is
  why the training stage reports exit code 1. Rendering/video evaluation is therefore untested.
- The container runs as root, like the upstream Isaac Sim image. Isaac Sim writes its caches
  under `/isaac-sim` and `/root`, and a non-root `USER` was not tested.
- No CPU-only path for the demo: the config uses the GPU pipeline (`sim.use_gpu: true`). Isaac
  Sim offers CPU PhysX, but it was not tried.
