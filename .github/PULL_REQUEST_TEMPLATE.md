<!-- Thanks for the PR. Fill in what's relevant; delete what's not. -->

## What this changes

<!-- One-paragraph summary. -->

## Type of change

- [ ] New model family conversion
- [ ] Improvement to an existing conversion
- [ ] Performance / quality measurements on a chip we haven't covered
- [ ] Bug fix
- [ ] Docs only

## Test environment

- **Chip:** <!-- M1 / M2 Pro / M3 Max / ... -->
- **macOS version:**
- **Python:**

## Benchmark results

<!-- For new model conversions or perf changes: paste the bench output. -->

```
$ python convert/bench_<family>.py
...
```

| Variant | Size | CPU | GPU | ANE | Status |
|---|---|---|---|---|---|
|         |      |     |     |     |        |

## Numerical fidelity

<!-- For new conversions / weight changes. -->

```
$ python convert/validate_<family>.py
```

## Patches applied

<!-- If you had to monkey-patch the upstream model code, list each patch with
     the trace/convert failure mode it fixes. -->

## Docs updated

- [ ] `README.md` (Models table, install)
- [ ] `docs/production_note.md` (per-family section)
- [ ] `LICENSE` (Third-Party Model Licenses, if applicable)
- [ ] `convert/paths.py` (new file paths)

## Checklist

- [ ] Code follows the conventions in `CONTRIBUTING.md`
- [ ] No hard-coded `ROOT / "..."` paths; uses `paths.py` helpers
- [ ] Comments explain *why*, not *what*
- [ ] No weights checked into the repo (or, if needed, via Git LFS with `.gitattributes` updated)
