# GPU jobs: steps

This version replaces the training jobs sent before: one of their training
settings was wrong. The script below cancels those jobs by itself. The QE jobs
are not affected; please leave them running.

1. **Log in to the cluster** and update the folder of the training jobs:
   ```bash
   cd <your scratch folder>/mlpdft-gpu
   git fetch --tags --force
   git checkout cluster-run-7
   ```
   If that folder no longer exists, run this instead (the first line cancels the
   earlier training jobs; no QE job has that name):
   ```bash
   scancel -u "$USER" --name=shift-ladder
   cd <your scratch folder>
   git clone https://github.com/jorgemunozl/mlpdft.git mlpdft-gpu
   cd mlpdft-gpu
   git checkout cluster-run-7
   ```

2. **Start everything with one command:**
   ```bash
   HF_READ_TOKEN=<read token> HF_UPLOAD_TOKEN=<upload token> bash scripts/cluster_run.sh
   ```
   It cancels the earlier training jobs, submits a short check (about 15
   minutes) and 12 training jobs (one A40 each, about 5 hours), prints a table
   and ends. If it asks for your SLURM account and the GPU partition, type them
   and press Enter.

3. **Once a day, run the script again**, so it uploads the jobs that finished:
   ```bash
   cd <your scratch folder>/mlpdft-gpu
   bash scripts/cluster_run.sh
   ```
   It prints the same table, updated. Nothing else to do.

4. **Send the requester the table** when the first jobs say `done`, and again when the
   script says "Every job has ended". If a line says `failed` or the script
   says the smoke check did not pass, send the table (and the file it names)
   right away.

Please keep the `mlpdft-gpu` folder until the requester confirms they have the
results.
