# Run QE stage 6: one defect energy (2 short jobs)

2 SLURM jobs, the fourth batch of the QE campaign, with the settings of the
earlier LiF runs: QE 7.4, 40 Ry, the same pseudopotentials and the same
`config.env`. They compute the energy of one defect in the 64-atom LiF cell:

- `pristine_64`: a single calculation of the perfect cell (64 atoms);
- `schottky_bound_64`: the same cell with one Li and its neighbouring F
  removed (62 atoms), with the atoms relaxed.

**Stage 5 is not part of this batch.** The six 142 K replicas
(`stage5_replicas_bulk_LiF_142K`) were sent on 2026-12-17 and have not
changed. Please do not submit them again; send `qe_stage5_results.tar.gz`
when they finish, as planned.

| | |
|---|---|
| **Jobs** | 2, independent: `pristine_64`, `schottky_bound_64` |
| **Resources per job** | 48 tasks on 1 node, 300 GB memory (as stage 5) |
| **Time limit** | 2 h (`pristine_64`) and 12 h (`schottky_bound_64`) |
| **Expected time** | about 10 min and 1 to 3 h, plus queue time |
| **Configuration** | the same `config.env`; nothing new to set |

## 1. Get the stage 6 inputs

The jobs live in a new folder, `stage6_schottky_64`, next to
`stage5_replicas_bulk_LiF_142K`.

- **Your copy is a git clone:**
  ```bash
  cd mlpdft
  git pull --ff-only
  cd assets/quantum_expresso/campaign-2026-11
  ```
  If git says it cannot fast-forward, send me the output of `git status`.
  Pulling does not touch the stage 5 jobs or their outputs.
- **Your copy came from an archive:** extract `qe-stage6-inputs.tar.gz` in the
  folder where you extracted the stage 5 archive (the one that holds
  `quantum_expresso/`), then go to the campaign folder:
  ```bash
  tar xzf qe-stage6-inputs.tar.gz
  cd quantum_expresso/campaign-2026-11
  ```
  The archive holds only `stage6_schottky_64` and this file, so it cannot
  overwrite anything of stage 5.

Check:

```bash
ls stage6_schottky_64
```

It should list `cells.json`, `pristine_64` and `schottky_bound_64`.

## 2. Submit

From the campaign folder:

```bash
./submit.sh stage6_schottky_64
```

It prints 2 job ids. They can run at the same time as the stage 5 jobs.

## 3. When both have finished

```bash
grep -c "bfgs converged" stage6_schottky_64/schottky_bound_64/pw.out
tar czf qe_stage6_results.tar.gz stage6_schottky_64
tar tzf qe_stage6_results.tar.gz | grep -c '/pw.out$'
```

The first command should print `1` (the relaxation converged) and the last
`2`. Send me `qe_stage6_results.tar.gz`, a few MB. If the relaxation runs out
of time or stops with an error, send it anyway with the `slurm.e*` files.
