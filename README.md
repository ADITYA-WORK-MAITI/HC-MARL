# HC-MARL: Human-Centric Multi-Agent Reinforcement Learning

Companion code for the paper *Fatigue-Aware Multi-Agent Reinforcement
Learning in a Simulated Warehouse: An Empirical Audit of Four Modular
Components*, by Aditya Maiti, Amrit Pal Singh, Amar Arora, and Arshpreet Kaur.

The paper audits the scheduler in this repository. The code implements four
components for fatigue-aware task allocation in a simulated warehouse:

1. **3CC-r physiological fatigue model**: a three-compartment ODE with a
   reperfusion factor (`hcmarl/three_cc_r.py`).
2. **Exponential Control Barrier Function (ECBF) safety filter**: a dual-
   barrier CBF-QP solved with OSQP (`hcmarl/ecbf_filter.py`).
3. **Nash Social Welfare (NSWF) allocator**: Hungarian assignment with a
   divergent disagreement utility (`hcmarl/nswf_allocator.py`).
4. **Multi-Modal Inverse Constrained RL (MMICRL)**: CFDE normalising flows
   for per-worker safety thresholds (`hcmarl/mmicrl.py`).

In the discrete mode of all training runs, the workers do not interact. The
transition and the reward of a worker depend only on that worker's own state
and action. The paper is an audit of independent worker controllers.

## Notes for readers of the paper

- **Time unit.** The fatigue rates in `hcmarl/three_cc_r.py` are the population
  rates of Frey-Law et al. (2012). These rates are per second. The environment
  integrates with a step of 1, so each step is one second, and an episode of
  480 steps covers eight minutes. Some docstrings and comments, and the
  configuration file `config/hcmarl_full_config.yaml`, describe the rates as
  per minute and an episode as an eight-hour shift. They are kept unchanged,
  so that the code matches the release that the paper audits. See Section VII-H
  of the paper.
- **Safety filter used in training.** Training applies the filter in closed form
  inside the environment step (`hcmarl/envs/pettingzoo_wrapper.py`). Training
  does not use the OSQP version in `hcmarl/ecbf_filter.py`.
- **Allocator.** All 110 training runs of EXP1 and EXP2 use the discrete action
  mode. In this mode, the policy picks the task of each worker directly, and the
  environment does not use the output of the allocator (paper, Table 3 and
  Section VII-F).
- **Test count.** The paper cites the stored EXP0 record
  (`paper_artifacts/exp0_quant_analysis.json`), which lists 583 tests: 581
  passed and 2 skipped. The count under Quick start is for the current suite,
  which includes the tests added for the revision.
- **Python version.** The pinned numpy 1.26.4 and scipy 1.13.1 have wheels for
  Python 3.9 to 3.12 only. Use Python 3.10, 3.11 or 3.12.
- **Bootstrap seeds.** `hcmarl/aggregation.py` and `scripts/analyze_results_4.py`
  carry the seeds that produced the stored outputs in `paper_artifacts/`
  (20260416, 20260502 and 20260426). The release of 10 May 2026 shipped other
  values (4271316, 4271502 and 4271326); with those, the stored intervals do not
  reproduce. The seeds were restored on 6 October 2026. No stored output changed.
- **Provenance.** The folder `provenance/` holds the provenance snapshots and the
  console logs of EXP1, EXP2 and the continuous-mode probe. They record the
  devices (NVIDIA L4), Python 3.12.3, PyTorch 2.6.0+cu124, and the determinism
  settings printed at the start of every run.

## Quick start

```bash
python -m venv venv
source venv/bin/activate            # Linux/macOS
# venv\Scripts\activate              # Windows
pip install -r requirements.txt
pip install -e .
pytest tests/ -q
```

Expected with the pinned versions on CPU, without the raw dataset:
`621 passed, 5 skipped, 1 failed` (627 collected).

- Three skips are the tests that need the raw WSD4FEDSRM dataset (see
  `data/README.md`). One skip is the constants-audit muscle-groups guard on the
  `dry_run_50k.yaml` config. The other is a CUDA-only deterministic-log
  assertion that skips on CPU.
- The failing test, `tests/test_ecbf.py::TestQPFilter::test_analytical_matches_qp_scalar`,
  compares the OSQP version of the filter with the closed-form filter at a
  tolerance of 1e-4. With the pinned osqp 0.6.7, the two differ by 1.2e-3. With
  the solver CLARABEL, the largest gap over the grid of the EXP0 self-test is
  below 1e-4 (`audit/feasibility/qp_gap_check.py`). The test fails in the same
  way at commit 006b909. Training does not use the OSQP version of the filter.

## Reproducing the paper

The configs are matrix-driven from `config/experiment_matrix.yaml`.

### EXP1: headline (5 methods × 10 seeds, 2M steps each)

```bash
python scripts/run_baselines.py --matrix config/experiment_matrix.yaml
python scripts/aggregate_learning_curves.py
```

The summed run time of the 50 runs is 249.1 hours on NVIDIA L4 GPUs, from the
stored run summaries.

### EXP2: per-component remove-one ablation (5 rungs × 10 seeds)

```bash
python scripts/run_ablations.py --matrix config/experiment_matrix.yaml
```

The summed run time of the 60 runs is 103.3 hours on NVIDIA L4 GPUs.

### EXP3 Part A: synthetic K-recovery for MMICRL (CPU)

```bash
python scripts/run_exp3_part1.py
```

### Continuous-mode probe (3 seeds × 50K steps)

```bash
python scripts/train.py --config config/exp2_continuous_probe_hcmarl.yaml
```

### Local validation (CPU, ~6 minutes)

```bash
python scripts/experiment_0_runner.py
```

Runs a 9-stage smoke test that exercises every framework component on a
small grid and verifies determinism. Its filter self-test is repaired for the
revision (see below).

## Reproducibility provenance

- Hardware: NVIDIA L4 GPUs (24 GB) for EXP1 and EXP2; CPU only for EXP0 and
  EXP3 Part A. The runs added for the revision ran on a CPU (see below).
- Determinism: `torch.use_deterministic_algorithms(True)`,
  `CUBLAS_WORKSPACE_CONFIG=:4096:8`, `cudnn.deterministic=True`,
  `matmul=highest`. Set in `scripts/train.py` at startup.
- Seeds: `[0, 1, ..., 9]` per `config/experiment_matrix.yaml`.
- Per-seed wall time, total steps, episode counts: see
  `artifacts/exp1/<method>/seed_<i>/summary.json` and
  `artifacts/exp2/<rung>/seed_<i>/summary.json`.

## Pre-computed paper artifacts

Lightweight CSVs and JSONs that back every paper table and figure are in
`paper_artifacts/`. The `artifacts/` directory holds, for each of the 110
EXP1+EXP2 runs, the per-seed `training_log.csv`, `summary.json`, and resolved
`config.yaml`, the final policy checkpoint `checkpoint_final.pt` and the run
state `run_state.pt`, plus the MMICRL pretrain JSON per seed. Reviewers can
regenerate the figures of the first release from these files with
`scripts/aggregate_learning_curves.py` + `scripts/visualize_results_4.py`
without retraining. The runs added for the revision are in
`artifacts/resubmission/`. In the revised paper, Fig. 2 also uses the corrected
runs of Shielded-MAPPO and MAPPO-Lag in that folder; the script that draws it is
in the supplementary material of the paper. Figs. 4 and 5 come from
`audit/feasibility/`.

## Material added for the revision

The code of this repository is commit 006b909 with four changes: corrected
baselines, a corrected IPPO, design rules 1 and 2, and a repaired filter test.
The corrected baselines, the corrected IPPO and the design rules keep the
earlier behaviour as an option, so the released runs can still be repeated.

### Corrected baselines and the released modes

| Method | Correction | Key (default) | Config of the released behaviour |
|---|---|---|---|
| Shielded-MAPPO | The PPO update uses the action that the policy sampled and its log-probability. The environment still steps on the shielded action. | `shield.likelihood: intended` | `config/shielded_mappo_released_config.yaml` (`executed_rest`) |
| MAPPO-Lag | The multiplier follows the PID update of Stooke et al. (2020), Algorithm 2, on the dense cost that the cost critic learns, with the objective rescaled by 1/(1 + λ). | `algorithm.pid_mode: reference` | `config/mappo_lag_released_config.yaml` (`legacy`) |
| IPPO | The critic uses its own learning rate, and the buffer stores the critic value of each worker. | `algorithm.ippo_mode: corrected` | `config/ippo_released_config.yaml` (`released`) |

The saved `config.yaml` files of the released runs of Shielded-MAPPO and
MAPPO-Lag do not contain these keys, so they now select the corrected
behaviour. To repeat one of these runs, use the config of the released
behaviour. IPPO is not among the 110 released runs. The IPPO runs in
`artifacts/resubmission/further_runs/ippo_released_code` used the IPPO code
before the correction, which `config/ippo_released_config.yaml` selects.
`config/mappo_lag_violations_config.yaml` runs the corrected controller on the
violation count instead of the dense cost (two runs, Appendix B of the paper).

### Design rules 1 and 2

The section `design_rules` of a config selects the rules:

- `reward_load: delivered` is design rule 1. The load term of the reward is
  the delivered activation of the step. The default `nominal` is the released
  reward.
- `blocked_rest: true` is design rule 2. A worker rests for the step when the
  filter would set the drive of a muscle to zero although the task asks for a
  positive drive on that muscle. The default `false` is the released behaviour.

Configs: `rule1_filter_on_config.yaml`, `rule2_filter_on_config.yaml`,
`rules12_filter_on_config.yaml` (the variant without the MMICRL step, filter
on), and `rule1_mappo_config.yaml` (MAPPO). The two configs with rule 2 also
switch off the lazy-agent stop of `scripts/train.py`. The single-worker control
uses `single_worker_mappo_config.yaml` (4,167 episodes) and
`single_worker_mappo_long_config.yaml` (25,002 episodes).

### Repaired filter test

`scripts/experiment_0_runner.py` now calls the filter with the argument names
that it accepts. The self-test skips the grid points that are not valid states
and checks the others. `tests/test_ecbf_training_filter.py` adds six tests,
including a test that the filter inside the training environment equals the
tested function.

### Runs added for the revision

Each run folder in `artifacts/resubmission/` holds `training_log.csv`,
`config.yaml`, `summary.json`, `checkpoint_final.pt`, `run_state.pt`,
`environment.txt` and `run_times.txt`.

| Folder | Runs | Paper |
|---|---|---|
| `corrected_baselines/shielded_mappo`, `corrected_baselines/mappo_lag` | 10 seeds each; seed 0 is the repeat with one thread | Tables 4 and 15 |
| `controls/ippo_corrected`, `controls/mappo_cpu` | 10 seeds each | Section VI-A, Table 6 |
| `further_runs/ippo_released_code` | 10 seeds of IPPO before the correction | Appendix B |
| `further_runs/shielded_mappo_seed_0_first_run`, `further_runs/mappo_lag_seed_0_first_run` | first runs of seed 0, default thread setting | Appendix B |
| `further_runs/mappo_lag_violation_cost` | 2 seeds | Appendix B |
| `design_rules/rule1_filter_on`, `rule2_filter_on`, `rules12_filter_on`, `rule1_mappo`, `no_mmicrl_repeat` | 10 seeds each | Section VIII-A, Table 14 |
| `design_rules/single_worker`, `design_rules/single_worker_long` | 10 seeds each | Section VI-A, Table 7, Appendix B |

These runs ran on a CPU with Python 3.13.18, PyTorch 2.15.0, NumPy 2.5.3 and
Gymnasium 1.4.0. All of them ran with one thread, apart from the two first runs
of seed 0. These versions are newer than the pinned versions of
`requirements.txt`. `environment.txt` records the versions. For 82 runs (the
corrected IPPO, the two repeats of seed 0 with one thread, and the 70 runs in
`design_rules/`), it also records the state of the code as commit 006b909 plus
the changes listed above. The other 42 runs (seeds 1 to 9 of the corrected
Shielded-MAPPO and MAPPO-Lag, the two first runs of seed 0, the MAPPO control,
IPPO before its correction and the two violation-count runs) used commit 006b909
with the baseline correction only. In
`run_times.txt`, `code=repo_v1` and `code=repo_v3` name the code with version 1
or version 3 of the design-rule change. The changes made after a run only add
options, and the config of each run leaves these options off.
Run seed 7 of `design_rules/rule1_mappo` was resumed from its checkpoint at
step 1,800,000 after a restart. Its `parts/` folder holds the log of the first
part as it was before it was cut back to that step (3,934 episodes). Its first
3,750 rows equal those of the final log. `run_times.txt` gives the times of both
parts. Each run of `design_rules/single_worker_long` ran in one part, although
its `run_times.txt` calls it part 1.

A run is started as follows, here for seed 0 of design rule 1 with the filter on:

```bash
python scripts/train.py --config config/rule1_filter_on_config.yaml --method hcmarl --seed 0 --device cpu --run-name rule1_filter_on
```

### Replays of the trained policies: `audit/replay/`

`replay_trained.py` loads the final checkpoint of a run, rebuilds the
environment of the run, and plays 20 episodes with actions sampled from the
policy, under three conditions: the filter on, the filter off, and the filter
on with design rule 2. At every step it records the intended and the executed
task, the nominal and the filtered drive, the activation, the fatigue and the
violations of every muscle. It checks its own next state, reward, number of
clipped muscles and violation flag against the environment at every step.

```bash
python -I audit/replay/replay_trained.py <code root> <manifest.tsv> <out dir> 20
```

| Folder | Content |
|---|---|
| `released_110_runs` | the 110 released runs and four fixed rules |
| `new_runs` | corrected Shielded-MAPPO and MAPPO-Lag (seed 0: the first runs), the MAPPO control, and IPPO before the correction; 40 runs |
| `ippo_corrected_and_seed_0_repeats` | corrected IPPO and the two repeats of seed 0 with one thread; 12 runs |
| `table_set_40_runs` | the runs of `new_runs`, with the two repeats of seed 0 in place of the two first runs, built by `make_table_set.py` |
| `design_rule_runs` | the 70 runs of `artifacts/resubmission/design_rules/` |

Each folder holds `episodes_*.csv` (one row per episode) and, where present,
`manifest.tsv`, and `runs.csv` and `methods.csv` from `aggregate_replay.py`. Each
folder `traces/` holds the per-step record of the first episode of each run and
condition. In the manifests, `<repo>` and the other code placeholders stand for
the root of this repository, `<checkpoints>` for `artifacts/`, and
`<run folders>` for the run folders listed in `run_folder_names.csv`. Replace
them with real paths before a replay.

### Feasibility of the filter: `audit/feasibility/`

`replay_heavy.py` replays constant heavy lifting for one worker with the filter
on. It records the barrier quantities, the bounds, the drive and the fatigue of
every muscle at every step, and checks each next state against the
environment. It also repeats the run with smaller integration steps and with the
filter off. `plot_and_tables.py` draws Figs. 4 and 5 and the key times of
Table 12 from its output. `extra_diag.py` gives the switching and
state-correction diagnostics, `gain_check.py` and `gain_reward_check.py` the
gain checks, and `qp_gap_check.py` the QP check of Section VII-D.
`exp0_original_call.py` and `exp0_fixed_run.py` run the original and the
repaired EXP0 filter self-test.
`output/` holds the per-step file `heavy_lift_dt1_per_step.csv` and the key
times, made with the pinned numpy 1.26.4, and Figs. 4 and 5 of the paper, drawn
from that file.

```bash
python -I audit/feasibility/replay_heavy.py . <out dir>
python -I audit/feasibility/plot_and_tables.py <out dir>
```

## Statistical methodology

All headline numbers report interquartile mean (IQM) with 95% stratified-
bootstrap confidence intervals (10,000 resamples), following Agarwal et
al. (2021). Pairwise probability-of-improvement (PoI) replaces single-
point superiority claims. Implementation in `hcmarl/aggregation.py`.

## Repository structure

```
hcmarl/                        # framework library (26 .py files)
  ├── three_cc_r.py            # 3CC-r ODE
  ├── ecbf_filter.py           # ECBF dual-barrier CBF-QP
  ├── nswf_allocator.py        # Nash Social Welfare allocator
  ├── mmicrl.py                # MMICRL (CFDE flows)
  ├── pipeline.py              # end-to-end orchestrator
  ├── real_data_calibration.py # Path G WSD4FEDSRM calibration
  ├── warehouse_env.py         # single-agent Gym env
  ├── envs/                    # PettingZoo wrappers, reward functions
  ├── agents/                  # MAPPO, MAPPO-Lag, HAPPO, Shielded-MAPPO, HCMARLAgent, IPPO (control)
  └── baselines/               # baseline registry

tests/                         # 39 .py files (38 test_*.py + __init__.py); 627 collected
scripts/                       # 16 .py files (15 entry-point + analysis scripts + __init__.py)
config/                        # 27 YAML/JSON configs (17 of the first release, 10 added for the revision)
bib/experimental_section.bib   # paper bibliography for the experimental section
data/README.md                 # WSD4FEDSRM Zenodo download instructions
paper_artifacts/               # 14 CSV/JSON files backing paper tables/figures
artifacts/                     # per-seed training logs, final checkpoints and run states
  └── resubmission/            # the runs added for the revision
audit/                         # replays of the trained policies, feasibility of the filter
```

## Dataset

The 1.6 GB WSD4FEDSRM dataset (CC-BY-4.0) is redistributed by the
original authors at the Zenodo DOI listed in `data/README.md`. The
calibrated profiles (`config/pathg_profiles.json`, 34 subjects) ship with
this repository, so the headline experiments reproduce without
redownloading the raw dataset.

## License

MIT (see `LICENSE`). The WSD4FEDSRM dataset has its own CC-BY-4.0
license; see `data/README.md` for attribution requirements.

The flow layers in `hcmarl/mmicrl.py` are adapted from pytorch-flows by Ilya
Kostrikov (MIT License). See `THIRD_PARTY_NOTICES.md`.
