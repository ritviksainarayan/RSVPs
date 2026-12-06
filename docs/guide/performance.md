# Run time and batch runs

## What takes how long

Measured on a 10-core laptop, CPU only. Your numbers will differ; the proportions should hold.

| Step | Time | Scales with |
|---|---|---|
| `rsvps.fit`, importance stage, 50 million prior draws | 2 to 6 min | `n_prior` |
| `rsvps.fit` with a period cut, 25 million prior draws | about 1 min | `n_prior` |
| `rsvps.fit` when it falls back to NUTS | 5 to 8 min | `num_warmup`, `n_draws` |
| `Fit.predict_rv`, 8000 curves on 1500 dates | seconds | draws times dates |
| `SolutionDesign` setup | 5 to 10 s | rows times components |
| `SolutionDesign.score` | about 0.1 s | components times pseudo-truths |
| `SolutionDesign.choose(10)`, about 100 candidates | about 4 min | candidates times dates |
| `rsvps.fit_joint`, reweighting only | about 1 s | |
| `rsvps.fit_joint` with NUTS | about 2 min | `num_warmup`, `n_draws` |

## Memory

The importance stage holds the `top_k` best prior draws in memory; the default 400 000 is safe
on a laptop. Raising `top_k` to 2 000 000 coincided with a laptop hanging during development
(memory is the likely cause; this was not confirmed), and it buys little, because the kept
draws already hold over 95% of the posterior mass when the fit succeeds.

Run **one fit at a time** on a machine you are also working on. JAX uses all cores; two fits in
parallel are slower than two in sequence and can make the machine unresponsive. `nice -n 19
python script.py` keeps the desktop usable.

## Making it faster

- **Cut the prior**, if you can justify it: `period_min` with a proportionally smaller `n_prior`
  ([details](astrometric-fit.md#cutting-short-periods)).
- **Thin the candidates**: `candidate_dates(..., every=2)` halves the search time.
- **Fewer components**: `SolutionDesign(..., n_comp=600, n_mc=120)` for exploration, the
  defaults for the final schedule.
- **Use the quick posterior** (`SolutionDesign.posterior`) to explore, and `fit_joint` to
  confirm.
- **Compare ceilings before searching.** A ceiling takes one score. If it is low, change the
  campaign before spending minutes on a search.

## Many systems on a cluster

Each system is independent, so a sample is an embarrassingly parallel job: one task per source.
On a Slurm cluster a job array does this. A minimal pattern:

`fit_one.py`:

```python
import sys
import pickle
import rsvps

source_id = sys.argv[1]
tab = rsvps.load_dr4_transits(f"epoch_astrometry/{source_id}.csv")
res = rsvps.fit(tab, seed=0, period_min=2.5 * 365.25, n_prior=25_000_000)
res.param_table(m1=1.0, mirror=False).to_csv(f"out/{source_id}_posterior.csv", index=False)
with open(f"out/{source_id}_info.pkl", "wb") as f:
    pickle.dump(res.info, f)
```

`fit_array.sh`:

```bash
#!/bin/bash
#SBATCH --array=1-1000%50          # 1000 sources, at most 50 at once
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=00:30:00
SOURCE_ID=$(sed -n "${SLURM_ARRAY_TASK_ID}p" source_ids.txt)
python fit_one.py "$SOURCE_ID"
```

This pattern is a sketch and has not been run on a cluster. The memory and time requests are
guesses from laptop runs; measure one task before submitting thousands.

Things to settle first:

- **Threads.** Limit JAX to the cores you request, or tasks will oversubscribe the node.
- **What to save.** The parameter table is small and enough for most purposes. The date design
  needs `Fit.param_table(m1, m1_err)` *with* mirrors; save that table if you plan to design
  later without refitting.
- **The primary mass** differs per star; read it from your catalogue in the script.

Workflow managers with dependency graphs (HTCondor's DAGMan, or `sbatch --dependency` in Slurm)
are only needed if the design and joint-fit steps should follow the fits automatically.
