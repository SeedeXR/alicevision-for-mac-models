---
name: Bug report
about: Report a conversion failure, wrong output, or perf regression
title: "[bug] "
labels: bug
---

## What happened

<!-- One-sentence description. -->

## Reproduction

```bash
# The exact command you ran
python convert/convert_<family>.py ...
```

## Error / wrong output

<!-- Paste the full traceback, or describe the wrong output. -->

```
<paste here>
```

## Environment

- **Chip:** <!-- M1 / M1 Pro / M1 Max / M2 / M2 Pro / M2 Max / M3 / M3 Pro / M3 Max / M4 / etc -->
- **macOS version:** <!-- e.g. 14.5 -->
- **Python version:**
- **Versions:**
  ```
  <output of: pip freeze | grep -iE '^(torch|coremltools|ultralytics|romatch|moge|transformers|safetensors)='>
  ```

## For runtime issues only

- **`MLComputeUnits` setting:** <!-- .all / .cpuAndGPU / .cpuOnly / .cpuAndNeuralEngine -->
- **mlpackage file:** <!-- which one, what size, what input shape -->

## Anything else
