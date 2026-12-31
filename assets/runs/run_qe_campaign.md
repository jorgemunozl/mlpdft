# Run the QE campaign

Four batches of SLURM jobs, with the same settings as the earlier LiF runs
(QE 7.4, 40 Ry).

| Batch | Jobs | Status | Send back |
|---|---|---|---|
| 1: stages 0–2 (preflight, 2 pilots, 4 cutoff checks) | 7 | **Done.** Finished 2026-12-02, received 2026-12-03 | Nothing more. Please do not send `qe_campaign_results.tar.gz` again. |
| 2: stage 3 (5 bulk replicas, 300 K) | 5 | **Done.** Received 2026-12-15 | Nothing more. |
| 3: stage 5 (6 bulk replicas, 142 K) | 6 | **Sent 2026-12-17.** Do not submit again | `qe_stage5_results.tar.gz` (about 180 MB), when they finish |
| 4: stage 6 (one defect energy, 64 atoms) | 2 | **To run now** | `qe_stage6_results.tar.gz` (a few MB) |

## Batch 3: stage 5, six bulk replicas at 142 K (sent 2026-12-17; do not submit again)

6 jobs, about 21 h each if they run in parallel (30 h limit). Same settings and
same `config.env` as stage 3; only the temperature (142 K on purpose) and the
starting positions differ. Version with more checks:
[`run_qe_stage5.md`](run_qe_stage5.md) (`RUN_STAGE5.md` in
`qe-stage5-inputs.tar.gz`). There is no stage 4 to run.

### 1. Get the stage 5 inputs

You need the folder `stage5_replicas_bulk_LiF_142K` next to
`stage3_replicas_bulk_LiF`.

- If your copy is a git clone:
  ```bash
  cd mlpdft
  git pull --ff-only
  ```
- If your copy came from an archive: extract `qe-stage5-inputs.tar.gz` in the
  folder that holds `quantum_expresso/`:
  ```bash
  tar xzf qe-stage5-inputs.tar.gz
  ```

Then:

```bash
cd assets/quantum_expresso/campaign-2026-11   # or quantum_expresso/campaign-2026-11
ls stage5_replicas_bulk_LiF_142K
```

It should list `bulk_LiF_svr_s108` … `bulk_LiF_svr_s113`.

### 2. Submit

```bash
./submit.sh stage5_replicas_bulk_LiF_142K
```

It prints 6 job ids. If a job stops early or runs out of time, send me its
`pw.out` and `slurm.e*` files.

### 3. When `squeue -u $USER` shows no jobs left

```bash
tar czf qe_stage5_results.tar.gz stage5_replicas_bulk_LiF_142K
tar tzf qe_stage5_results.tar.gz | grep -c '/pw.out$'
```

The second command must print `6`. Send me `qe_stage5_results.tar.gz`.

## Batch 4: stage 6, one defect energy (to run now)

2 short jobs with the same settings and `config.env` as stage 5: a single
point of the perfect 64-atom cell (`pristine_64`, about 10 min) and a
relaxation of the same cell with one Li and one F removed
(`schottky_bound_64`, 62 atoms, expected 1 to 3 h, 12 h limit). They come in
their own archive, `qe-stage6-inputs.tar.gz` (only `stage6_schottky_64`, so
it cannot touch stage 5), or with `git pull --ff-only` in a git clone. Version
with more checks: [`run_qe_stage6.md`](run_qe_stage6.md) (`RUN_STAGE6.md` in
the archive).

```bash
cd assets/quantum_expresso/campaign-2026-11   # or quantum_expresso/campaign-2026-11
ls stage6_schottky_64                         # pristine_64  schottky_bound_64  cells.json
./submit.sh stage6_schottky_64
```

It prints 2 job ids. When both have finished:

```bash
grep -c "bfgs converged" stage6_schottky_64/schottky_bound_64/pw.out
tar czf qe_stage6_results.tar.gz stage6_schottky_64
tar tzf qe_stage6_results.tar.gz | grep -c '/pw.out$'
```

The first command should print `1` and the last `2`. Send me
`qe_stage6_results.tar.gz`. If the relaxation runs out of time, send it
anyway with its `slurm.e*` file.

## Batch 2: stage 3, five bulk replicas (done; kept for reference)

Finished and received on 2026-12-15; there is nothing left to do for this batch.

<details>
<summary>The original steps</summary>

5 jobs, about 21 h each if they run in parallel (30 h limit). Same settings,
same `config.env` as batch 1. Version with more checks:
[`run_qe_stage3.md`](run_qe_stage3.md) (`RUN_STAGE3.md` in `qe-stage3-inputs.tar.gz`).

**1. Get the stage 3 inputs**

You need the folder `stage3_replicas_bulk_LiF` next to `stage0_preflight`,
`stage1_pilot` and `stage2_cutoff`. It is not in the November files.

- If your copy is a git clone:
  ```bash
  cd mlpdft
  git pull --ff-only
  ```
- If your copy came from `campaign-2026-11.tar.gz`: extract
  `qe-stage3-inputs.tar.gz` in the same folder where you extracted that
  archive (the one that holds `quantum_expresso/`):
  ```bash
  tar xzf qe-stage3-inputs.tar.gz
  ```

Then:

```bash
cd assets/quantum_expresso/campaign-2026-11   # or quantum_expresso/campaign-2026-11
ls stage3_replicas_bulk_LiF
```

It should list `bulk_LiF_svr_s103` … `bulk_LiF_svr_s107`.

**2. Submit**

```bash
./submit.sh stage3_replicas_bulk_LiF
```

It prints 5 job ids. These jobs do not wait for a preflight. If a job stops
early or runs out of time, send me its `pw.out` and `slurm.e*` files.

**3. When `squeue -u $USER` shows no jobs left**

```bash
tar czf qe_stage3_results.tar.gz stage3_replicas_bulk_LiF
tar tzf qe_stage3_results.tar.gz | grep -c '/pw.out$'
```

The second command must print `5`. Send me `qe_stage3_results.tar.gz`.

</details>

## Batch 1: stages 0–2 (done; kept for reference)

Finished on 2026-12-02. Its archive, `qe_campaign_results.tar.gz`, arrived on
2026-12-03 and is complete; there is nothing left to do for this batch.

<details>
<summary>The original steps</summary>

1. Get the files:
   ```bash
   git clone https://github.com/jorgemunozl/mlpdft.git
   cd mlpdft/assets/quantum_expresso/campaign-2026-11
   ```
2. Configure: `cp config.env.example config.env`, then set `SLURM_ACCOUNT` and
   `SCRATCH_BASE` (e.g. `/scratch/user/<you>/QE/campaign-2026-11`) in it.
3. Submit: `./submit.sh all`.
4. After about 15 minutes, `cat stage0_preflight/*/preflight.log` should say
   `PREFLIGHT PASS`.
5. Results (already received):
   `tar czf qe_campaign_results.tar.gz stage0_preflight stage1_pilot stage2_cutoff`.

</details>
