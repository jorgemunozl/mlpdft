# Run QE stage 5: 6 bulk LiF replicas at 142 K

6 SLURM jobs, the third batch of the QE campaign. Each job is a 3,000-step
molecular-dynamics run of 64-atom bulk LiF, with the settings of the stage 3
replicas: QE 7.4, 40 Ry, the same pseudopotentials and the SVR thermostat. Two
things differ from stage 3: the starting positions, and the temperature, which
is **142 K on purpose** (stage 3 was 300 K).

Batches 1 and 2 (stages 0–3) are finished and received. Please do not send
`qe_campaign_results.tar.gz` or `qe_stage3_results.tar.gz` again: this batch
produces a new archive, `qe_stage5_results.tar.gz`.

| | |
|---|---|
| **Jobs** | 6, independent: `bulk_LiF_svr_s108` … `bulk_LiF_svr_s113` |
| **Resources per job** | 48 tasks on 1 node, 300 GB memory, 30 h limit (as stage 3) |
| **Expected time** | about 21 h per job if they run in parallel, plus queue time |
| **Configuration** | the same `config.env`; nothing new to set |
| **Temperature to expect** | about 142 K on average, swinging by about ±15 K from step to step |

There is no stage 4 to run.

## 1. Get the stage 5 inputs

The jobs live in a new folder, `stage5_replicas_bulk_LiF_142K`, next to
`stage3_replicas_bulk_LiF`.

- **Your copy is a git clone:**
  ```bash
  cd mlpdft
  git pull --ff-only
  cd assets/quantum_expresso/campaign-2026-11
  ```
  If git says it cannot fast-forward, send me the output of `git status`.
- **Your copy came from an archive:** extract `qe-stage5-6-inputs.tar.gz` in the
  folder where you extracted the stage 3 archive (the one that holds
  `quantum_expresso/`), then go to the campaign folder:
  ```bash
  tar xzf qe-stage5-6-inputs.tar.gz
  cd quantum_expresso/campaign-2026-11
  ```

Check:

```bash
ls stage5_replicas_bulk_LiF_142K
grep -h tempw stage5_replicas_bulk_LiF_142K/*/pw.in
```

The first command should list the 6 folders `bulk_LiF_svr_s108` to
`bulk_LiF_svr_s113`. The second should print `tempw = 142.0,` 6 times.

## 2. Submit

From the campaign folder:

```bash
./submit.sh stage5_replicas_bulk_LiF_142K
```

It prints one job id per folder (6 in total). These jobs do not wait for a
preflight.

## 3. Check after about 15 minutes

```bash
grep -c "Ekin + Etot" stage5_replicas_bulk_LiF_142K/*/pw.out
cat stage5_replicas_bulk_LiF_142K/*/slurm.e*
```

- Each `pw.out` should show a count above 0 that grows by about 140 steps an
  hour.
- The `slurm.e*` files should be empty.
- If a job has stopped (for example with `pseudopotential checksum
  mismatch`), send me its `pw.out` and `slurm.e*`.

## 4. When the jobs end

When `squeue -u $USER` shows no jobs left:

```bash
grep -L "End of molecular dynamics calculation" stage5_replicas_bulk_LiF_142K/*/pw.out
```

- **Prints nothing:** all 6 runs finished. Go to step 5.
- **Prints a file:** that run stopped early. Do not resubmit it. Send me its
  `pw.out` and `slurm.e*` files, and package the rest as in step 5.

QE stops a run cleanly at 29 h and leaves restart files, so even a slow run
can be continued; I will send the restart command if one is needed.

## 5. Send me the results

```bash
tar czf qe_stage5_results.tar.gz stage5_replicas_bulk_LiF_142K
tar tzf qe_stage5_results.tar.gz | grep -c '/pw.out$'
```

The second command must print `6` (one `pw.out` per replica). Send me
`qe_stage5_results.tar.gz`, about 180 MB.
