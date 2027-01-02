<div align="center">

# PAC: Progress-Augmented Advantage Curriculum for Multi-Task Reinforcement Learning of LLMs

</div>

<p align="center">
<img src="assets/main.png" width="1000"/>
</p>

PAC is an online curriculum method for multi-task RL post-training of LLMs. At each iteration, a Thompson Sampling controller allocates rollout budget across task arms to construct a mixed batch. The sampled responses are evaluated with verifiable reward functions, GRPO estimates group-normalized advantages, and PAC fuses advantage-derived learnability with reward-derived progress into utility observations. These observations update task posteriors, which are then used to allocate the next rollout batch.

This implementation is based on [ServiceNow/sec](https://github.com/ServiceNow/sec).

## Installation

```bash
conda create -n pac python=3.10 -y
conda activate pac
pip install -e ./verl "tensordict<0.6" "pyarrow>=15" pandas mlflow
```

## Training

Both commands below launch GRPO training with Qwen2.5-7B, the progress-augmented advantage objective, and Thompson sampling.

### Multi-level reasoning setting

This setting trains over multiple reasoning difficulty levels. The script `examples/puzzle_2d.sh` uses Countdown, Zebra, and ARC data, and groups bandit arms by the joint feature `[difficulty,type]`.

Data files used by this setting:

- Training: `data/combined/train_countdown.parquet`, `data/combined/train_zebra.parquet`, `data/combined/train_arc.parquet`
- Validation: `data/combined/test_countdown.parquet`, `data/combined/test_zebra.parquet`, `data/combined/test_arc.parquet`

```bash
nohup sh examples/puzzle_2d.sh puzzle_2d_pac_qwen25_7b \
    trainer.sec.enable=True \
    trainer.sec.strategy=bandit \
    trainer.total_training_steps=500 \
    trainer.sec.bandit.temperature=0.2 \
    trainer.sec.bandit.objective=modulated_adv \
    actor_rollout_ref.model.path=Qwen/Qwen2.5-7B \
    trainer.sec.bandit.method=thompson \
    trainer.sec.bandit.lr=1 \
    2>&1 &
```

Training logs are written by the script to `logs/puzzle/puzzle_2d_pac_qwen25_7b.log`.

### Multi-domain reasoning setting

This setting trains on a multi-domain curriculum across math, code, and logic tasks. The script `examples/math_code_kk.sh` uses DAPO-style math data, Code-R1/BigCodeBench code data, and Knights-and-Knaves logic data, and groups bandit arms by the task `type`.

Data files used by this setting:

- Training: `data/math/math_train_dapo.parquet`, `data/code/train.parquet`, `data/logic/kk_train.parquet`
- Validation (fast default): `data/math/math_test.parquet`, `data/code/test_mini.parquet` (100-item BigCodeBench subset), `data/logic/kk_test.parquet`
- Full BigCodeBench validation (`1,140` items): pass `data.val_files="[data/math/math_test.parquet,data/code/test.parquet,data/logic/kk_test.parquet]"` as an extra argument to `examples/math_code_kk.sh`.

```bash
nohup sh examples/math_code_kk.sh math_code_kk_pac_qwen25_7b \
    trainer.sec.enable=True \
    trainer.sec.strategy=bandit \
    trainer.total_training_steps=400 \
    trainer.sec.bandit.temperature=0.2 \
    trainer.sec.bandit.objective=modulated_adv \
    actor_rollout_ref.model.path=Qwen/Qwen2.5-7B \
    trainer.sec.bandit.method=thompson \
    trainer.sec.bandit.lr=1 \
    2>&1 &
```

Training logs are written by the script to `logs/mixed/math_code_kk_pac_qwen25_7b.log`.

## Curriculum Options

The [bandit controller](verl/verl/utils/auto_curriculum/priority.py) reads curriculum settings from `trainer.sec` and `trainer.sec.bandit`:

| Method | `strategy` | `objective` | `method` | Key options |
| --- | --- | --- | --- | --- |
| PAC | `bandit` | `modulated_adv` | `thompson` | `sample_buffer_size=16`, `cold_start_steps=50`, `ts_drift=0.02` |
| Random | `random` | - | - | Uniform sampling (or `trainer.sec.enable=False`) |
| SEC | `bandit` | `adv` | `boltzmann` | `temperature=0.2`, `lr=0.1` |
| DUMP | `bandit` | `adv` | `ucb` | `ucb_window_size=300` |

## Logged Metrics

Validation samples `actor_rollout_ref.rollout.n_val=16` responses per item by default (set `n_val=1` for quick debugging) and logs per-source accuracy (`val/accuracy/<source>`) and raw scores (`val/test_score/<source>`). During PAC training, the controller logs per-arm reward progress (`bandit/<arm>_valp`, `bandit/<arm>_progress_norm`), advantage signal (`bandit/<arm>_adv_signal`), utility (`bandit/<arm>_utility`), and posterior parameters (`bandit/<arm>_ts_mu`, `bandit/<arm>_ts_sigma`).

## Acknowledgements

- This codebase is based on [ServiceNow/sec](https://github.com/ServiceNow/sec) and built on [verl](https://github.com/volcengine/verl).
- PAC extends SEC with a progress-augmented advantage objective and Thompson Sampling.
- We use [DeepScaleR](https://github.com/agentica-project/rllm) components for mathematics data preprocessing and reward functions.
