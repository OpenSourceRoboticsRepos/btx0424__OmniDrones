# CLAUDE.md

## What this is

OmniDrones (Xu et al., RA-L 2024, "OmniDrones: An Efficient and Flexible Platform for
Reinforcement Learning in Drone Control"): a GPU-parallel multirotor simulator built on NVIDIA
Isaac Sim (PhysX), with TorchRL/TensorDict environment wrappers, a suite of single- and
multi-agent benchmark tasks (Hover, Track, FlyThrough, Payload*, InvPendulum*, Platform,
Transport, Formation, ...) and RL baselines (PPO, MAPPO, HAPPO, SAC, TD3, DQN, QMIX, ...).

The paper was written against Isaac Sim 2022.2.0 (upstream `release` branch). `main` targets
Isaac Sim 4.1.0 (Python 3.10, torch 2.2.2+cu118, torchrl 0.3.1, tensordict 0.3.2).

## Layout

- `omni_drones/__init__.py`: `init_simulation_app(cfg)` starts Isaac Sim (`isaacsim.SimulationApp`)
  with `$EXP_PATH/omni.isaac.sim.python.kit`.
- `omni_drones/envs/`: `IsaacEnv` base (`isaac_env.py`, registry `IsaacEnv.REGISTRY`) and tasks;
  `single/hover.py`, `single/track.py`, ... Only `forest.py`/`pinball.py` import Isaac Lab.
- `omni_drones/robots/`: drone models (Hummingbird, Firefly, Crazyflie, Omav, Dragon...) with
  bundled USD assets in `robots/assets/usd`; rotor dynamics are PyTorch (`actuators/`).
- `omni_drones/controllers/`: Lee position / attitude / rate controllers.
- `omni_drones/learning/`: algorithms (`ALGOS` dict in `__init__.py`); PPO config registered in
  Hydra's ConfigStore (`learning/ppo/ppo.py`), so there is no `cfg/algo/ppo.yaml`.
- `cfg/`: Hydra configs (`task/*.yaml`, `base/env_base.yaml` with `num_envs: 4096`,
  `base/sim_base.yaml` with dt 0.016). `scripts/train.py` + `scripts/train.yaml` is the entry point.
- `scripts_paper/`: older training script and the W&B sweeps used for the paper.

## Run

```bash
cd scripts
python train.py task=Hover algo=ppo headless=true wandb.mode=offline \
    task.env.num_envs=4096 total_frames=50_000_000
```

Each iteration prints a YAML dict with `rollout_fps` (frames/s during collection, the paper's
Table III metric) and `train/stats.return` etc. once enough episodes finished. `wandb.mode=online`
is the default and needs a W&B account; use `offline` or `disabled`.

## Docker (replication)

- `docker/Dockerfile.demo`: `FROM nvcr.io/nvidia/isaac-sim:4.1.0` (anonymous pull, 17.4 GB
  unpacked; sets `ACCEPT_EULA=Y`, clears the base image's streaming-app ENTRYPOINT), installs
  OmniDrones' Python deps into Isaac Sim's Python (`--no-deps` for torchrl/tensordict so the
  bundled torch 2.2.2+cu118 is kept), Isaac Lab v1.1.0 core extension (imported by
  `envs/single/pinball.py`/`forest.py` for every task), and applies the documented
  `get_world_poses(usd=usd)` workaround to Isaac Sim's `xform_prim_view.py`.
- Known issue: `train.py`'s final `evaluate()` (video rendering) crashes on Isaac Sim 4.1.0 with
  PhysX `setGlobalPose ... eENABLE_DIRECT_GPU_API` and "Failed to get root link transforms", after
  training has finished, so `checkpoint_final.pt` is not written; training stats are unaffected.
- `docker/demo/parse_log.py`: extracts `rollout_fps` and `train/stats.return` from the stdout.
- `docker/demo/run_demo.sh`: (1) throughput of Track (Hummingbird, PPO policy) at 1024/2048/4096
  envs, (2) PPO training on Hover with a reduced frame budget, then prints
  `[demo] RESULT: PASS|FAIL`.

```bash
docker build -f docker/Dockerfile.demo -t osrr/btx0424__omnidrones:demo .
docker run --rm --gpus all -e NVIDIA_DRIVER_CAPABILITIES=all osrr/btx0424__omnidrones:demo
```

Needs an RTX GPU with Vulkan (Isaac Sim requires graphics even headless).
