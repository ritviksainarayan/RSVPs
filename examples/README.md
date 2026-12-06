# Examples

| File | What it is |
|---|---|
| `quickstart.py` | the whole pipeline on the bundled system, as a script. `--quick` runs in about two minutes. |
| `rv_followup.ipynb` | the same with figures, and a comparison of designed against evenly spaced dates. Works on the bundled system or on an epochalypse system. |

```bash
pip install -e "..[plot]"
python quickstart.py --quick
```

The notebook is stored without outputs. Set `QUICK = True` in its first code cell for a faster (about two minutes)
first pass.
