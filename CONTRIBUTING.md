# Contributing

Thanks for considering a contribution. This repository converts open-source AI
models to CoreML for use in [alicevision-for-mac](https://github.com/alicevision-for-mac)
and [meshroom-mac](https://github.com/meshroom-mac). Almost all useful
contributions fall into one of four buckets:

1. **A new model conversion** — adding a new model family with conversion +
   benchmark + validation scripts and a docs entry.
2. **A better conversion for an existing model** — improving accuracy,
   reducing size, expanding ANE coverage, supporting new shapes.
3. **Performance / quality measurements** — running the existing benchmarks
   on a chip we haven't covered (M3 Max, M4, iPhone, iPad) and contributing
   the numbers.
4. **Bug fixes and docs** — anything that makes an existing script clearer or
   more reliable.

If you're not sure whether a change fits, open an issue first and describe
what you want to do.

## Development setup

```bash
# Python 3.11 (coremltools 9 doesn't have wheels for 3.13+)
python3.11 -m venv .venv
.venv/bin/pip install --upgrade pip

# Core conversion stack — sufficient for BiRefNet out of the box.
.venv/bin/pip install -r requirements/core.txt

# Per-model extras (install only what you need)
.venv/bin/pip install -r requirements/yolo.txt          # YOLOv8
.venv/bin/pip install -r requirements/moge.txt          # MoGe-2 (from GitHub)
.venv/bin/pip install -r requirements/roma.txt          # TinyRoMa
```

You can do everything in one venv — that's how the existing scripts are
written and tested. The split into per-model requirements files only matters
if you're building a slim environment for a single model.

When you add a new model family, update `requirements.txt` (if it adds a
core dependency that other models could use) or create a new
`requirements-<family>.txt` (if it's a model-specific package). Pin to the
exact version you verified working; don't use unbounded `>=` for ML
libraries — they break in incompatible ways.

## Where things live

- `convert/` — all conversion / benchmark / validation scripts.
- `convert/paths.py` — central source of truth for file paths. Use these
  helpers instead of hard-coding `ROOT / "..."`.
- `ai-models/` — everything that is a model lives here. Per-family
  subdirectories (`birefnet/`, `moge/`, `roma/`, `yolo/`) hold the source
  weights (where applicable) and the produced `.mlpackage`.
- `requirements/` — pinned dependency lists. `core.txt` is always
  installed; per-model files (`yolo.txt`, `moge.txt`, `roma.txt`) hold
  extras for a single family.
- `docs/` — `production_note.md` (cross-family overview) and
  `roma_production.md` (RoMa-specific deep dive). Add a new doc here when
  you add a new model family.

## Adding a new model

A new model family contribution should include:

1. `ai-models/<family>/` directory with the source weights and the
   converted `<family>_<shape>.mlpackage`.
2. `convert/convert_<family>.py` — the converter. Trace at a fixed input
   shape, save to the family directory via a `paths.py` helper you add.
3. `convert/bench_<family>.py` — per-compute-unit benchmark, using
   subprocess isolation (see `bench_yolo.py` for the pattern).
4. `convert/validate_<family>.py` — PyTorch ↔ CoreML diff check.
5. `convert/paths.py` — add the helpers for the new family (point them at
   `AI_MODELS_DIR / "<family>"`).
6. `requirements/<family>.txt` — pinned extras the new family needs. Don't
   add them to `core.txt` unless they're genuinely shared.
7. `docs/production_note.md` — append a "Part N — <family>" section with
   TL;DR table, contract, perf numbers, gotchas. If the model needs a deep
   dive longer than a few hundred lines, give it its own `docs/<family>.md`
   and link from production_note.md.
8. `README.md` — add the family to the "Models" table and the Hugging Face
   install instructions (with `--local-dir ai-models/<family>`).
9. `LICENSE` — add an entry under "Third-Party Model Licenses" for the
   upstream model's license.

## What we want to know in your PR description

- Which Apple Silicon chip did you run benchmarks on (M1, M1 Pro, M2 Max…)?
- What's the file size of the produced `.mlpackage`?
- What's the predict latency on CPU / GPU / ANE?
- Does ANE work? (Compile succeeds? Faster than GPU? Slower?)
- Any patches that had to be applied to the model code? Document why each
  patch was necessary — the trace/convert failure mode they fix.

The existing scripts produce this information already; just paste the bench
output into the PR.

## Conventions

- **Path knowledge lives in `convert/paths.py`.** Scripts import from there
  instead of computing paths from `__file__`.
- **Trace at a fixed input shape.** CoreML support for flexible shapes is
  patchy and disables most ANE optimizations.
- **Convert with `compute_units=CPU_AND_GPU` at save time** if the model
  contains ops that aren't ANE-lowerable (grid_sample, deform_conv, custom
  ops). This avoids 80-minute-plus ANE compile attempts that ultimately
  fail. Document the rationale in the script.
- **Subprocess-isolate benchmarks.** ANECompile hangs are a real failure
  mode; the bench script must survive them.
- **No emojis in code or docs** unless we change this convention
  collectively. (User preference for this repo.)
- **Comments explain the WHY, not the WHAT.** Especially for the patches —
  future contributors need to know why a piece of magic exists, not just
  that it does.

## What we won't merge

- Weights checked into the repo without LFS / without a way to fetch from
  upstream. Source-of-truth for weights is Hugging Face / GitHub Releases.
- Patches that work but are undocumented. If `convert_X.py` has a 30-line
  monkey-patch, the docstring must explain which CoreML/coremltools failure
  it works around.
- Models that compile to a `.mlpackage` but produce visibly wrong outputs.
  Include a `validate_X.py` that demonstrates fidelity against PyTorch.

## Reporting issues

Use the issue templates in `.github/ISSUE_TEMPLATE/`. Include at minimum:

- Apple Silicon chip + macOS version.
- Python / torch / coremltools versions (`pip freeze | grep -E '^(torch|coremltools|ultralytics|romatch)='`).
- The exact command you ran and the full error.
- For runtime issues: the `compute_units` setting you used to load the model.

## Code of conduct

By participating, you agree to abide by [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md).
