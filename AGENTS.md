# Reading this repository

- Start with [README.md](README.md), then read [EXPERIMENTS.md](EXPERIMENTS.md) for the sequence of experiments and their scope.
- Prefer the checked [three-round summary](results/summary.json) for evaluation claims. Each model was evaluated on 10 unique held-out tasks over three trials per task.
- The first-round observation and aggregate result answer different questions. PRM-Lite led the first round, while vanilla GRPO led the aggregate.
- Keep training-signal statistics separate from held-out task success. The 5/8 and 8/8 figures count optimizer steps with nonzero group-relative advantages.
- Treat [experiment.json](configs/experiment.json) as a record of the observed run settings. [reproduce.md](docs/reproduce.md) describes what can be rerun from this repository.
