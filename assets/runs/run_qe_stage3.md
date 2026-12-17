# Run QE stage 3: 5 bulk LiF replicas

> **Done.** All 5 runs were received on 2026-12-15. The batch to run now is
> stage 5: [`run_qe_stage5.md`](run_qe_stage5.md).

5 SLURM jobs, the second batch of the QE campaign. Each job is a 3,000-step
molecular-dynamics run of 64-atom bulk LiF at 300 K, with the settings of
the first batch: QE 7.4, 40 Ry, the same pseudopotentials and the SVR
thermostat of the `bulk_svr_s101` pilot. Only the starting positions differ.
These runs become the independent calibration and test data of the study.

The first batch (stages 0–2) is finished and its archive,
`qe_campaign_results.tar.gz`, arrived on 2026-12-03. Please do not send it
again: this batch produces a different archive, `qe_stage3_results.tar.gz`.

| | |
|---|---|
| **Jobs** | 5, independent: `bulk_LiF_svr_s103` … `bulk_LiF_svr_s107` |
| **Resources per job** | 48 tasks on 1 node, 300 GB memory, 30 h limit (as the pilots) |
| **Expected time** | about 21 h per job if they run in parallel, plus queue time |
| **Configuration** | the `config.env` from the first batch; nothing new to set |

## 1. Get the stage 3 inputs

The jobs live in a new folder, `stage3_replicas_bulk_LiF`, next to
`stage0_preflight`, `stage1_pilot` and `stage2_cutoff`. The November files do
not have it.

- **Your copy is a git clone:**
  ```bash
  cd mlpdft
  git pull --ff-only
  cd assets/quantum_expresso/campaign-2026-11
  ```
  If git says it cannot fast-forward, send me the output of `git status`.
- **Your copy came from `campaign-2026-11.tar.gz`:** extract
  `qe-stage3-inputs.tar.gz` in the folder where you extracted that archive
  (the one that holds `quantum_expresso/`), then go to the campaign folder:
  ```bash
  tar xzf qe-stage3-inputs.tar.gz
  cd quantum_expresso/campaign-2026-11
  ```

Check:

```bash
ls stage3_replicas_bulk_LiF
```

It should list the 5 folders `bulk_LiF_svr_s103` to `bulk_LiF_svr_s107`.

## 2. Submit

From the campaign folder:

```bash
./submit.sh stage3_replicas_bulk_LiF
```

It prints one job id per folder (5 in total). These jobs do not wait for a
preflight.

## 3. Check after about 15 minutes

```bash
grep -c "Ekin + Etot" stage3_replicas_bulk_LiF/*/pw.out
cat stage3_replicas_bulk_LiF/*/slurm.e*
```

- Each `pw.out` should show a count above 0 that grows by about 140 steps an
  hour.
- The `slurm.e*` files should be empty.
- If a job has stopped (for example with `pseudopotential checksum
  mismatch`), send me its `pw.out` and `slurm.e*`.

## 4. When the jobs end

When `squeue -u $USER` shows no jobs left:

```bash
grep -L "End of molecular dynamics calculation" stage3_replicas_bulk_LiF/*/pw.out
```

- **Prints nothing:** all 5 runs finished. Go to step 5.
- **Prints a folder:** that run stopped early. Do not resubmit it. Send me its
  `pw.out` and `slurm.e*` files, and package the rest as in step 5.

QE stops a run cleanly at 29 h and leaves restart files, so even a slow run
can be continued; I will send the restart command if one is needed.

## 5. Send me the results

```bash
tar czf qe_stage3_results.tar.gz stage3_replicas_bulk_LiF
tar tzf qe_stage3_results.tar.gz | grep -c '/pw.out$'
```

The second command must print `5` (one `pw.out` per replica). Send me
`qe_stage3_results.tar.gz`, about 150 MB. An archive of about 60 MB named
`qe_campaign_results.tar.gz` is the first batch, which I already have.
