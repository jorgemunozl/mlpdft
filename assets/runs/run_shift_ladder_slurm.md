# GPU jobs: steps

1. **Log in to the cluster** and go to your scratch folder:
   ```bash
   cd <your scratch folder>
   ```

2. **Download the code** into a new folder, separate from the QE jobs:
   ```bash
   git clone https://github.com/jorgemunozl/mlpdft.git mlpdft-gpu
   cd mlpdft-gpu
   git checkout cluster-run-5
   ```
   If you already have an `mlpdft-gpu` folder from before, run instead:
   `cd mlpdft-gpu && git fetch --tags --force && git checkout cluster-run-5`

3. **Start everything with one command:**
   ```bash
   HF_READ_TOKEN=<read token> HF_UPLOAD_TOKEN=<upload token> bash scripts/cluster_run.sh
   ```
   It asks for your SLURM account and the GPU partition: type them and press
   Enter. After a few minutes it prints a table and ends. The jobs are now in
   the queue and run by themselves, over a few days.

4. **Once a day, run the script again**, so it uploads the jobs that finished:
   ```bash
   cd <your scratch folder>/mlpdft-gpu
   bash scripts/cluster_run.sh
   ```
   It prints the same table, updated. Nothing else to do.

5. **Send the requester the table** when the first jobs say `done`, and again when the
   script says "Every job has ended". If a line says `failed` or the script
   says the smoke check did not pass, send the table (and the file it names)
   right away.

Please keep the `mlpdft-gpu` folder until the requester confirms they have the
results.
