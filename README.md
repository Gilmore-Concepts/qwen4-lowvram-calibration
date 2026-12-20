# Calibrating Qwen4-35B-A3B on one 24 GB card

Scripts for making a **calibrated** [Basalt](https://github.com/jesdga95/basalt) pack of Qwen4-35B-A3B, or a fine-tune
of it, when the BF16 checkpoint is far too big for your GPU.

Basalt's converter rounds the experts better if you give it activation statistics (`--expert-stats`). The stock way to
collect them runs the whole model in vLLM. This checkpoint is 106 GB on disk. These scripts run the same model one
decoder layer at a time in BF16, and read only the n-gram table rows that the text needs.

> **Status: early.** This has been run once, on one machine (RTX 3090, 46 GB RAM), with one checkpoint
> (Unbound v1.4). The calibrated pack is a measurably closer copy of the original. In the task tests it did **not**
> score measurably better than the uncalibrated one.

## Result so far

Two hc8 packs of [nokeepai/Qwen4-35B-A3B-Unbound](https://huggingface.co/nokeepai/Qwen4-35B-A3B-Unbound) v1.4, same
converter and options, with and without calibration. Compared with v1.4's own BF16 output over 201,448 assistant tokens
in 410 conversations (Basalt quality suite):

| | Uncalibrated | Calibrated |
|---|---:|---:|
| Mean KLD (lower is better) | 0.0644 | **0.0581** |
| Same top-1 token | 94.01% | **94.36%** |
| PPL ratio to BF16 | 1.0435 | **1.0372** |

Paired difference in KLD: 0.0062 ± 0.0006 (standard error), about 10% less conversion loss.

Limits:

- The BF16 reference comes from `ref_layerwise.py`, not from vLLM.
- The scored text was written by base Qwen4, not by Unbound.
- KLD measures how closely a pack follows its original. It does not measure whether the model is good.
- Don't compare these numbers with KLD from other suites or other text.

## Task tests

The same 2,434 questions, seeds, settings and engine for each pack, one attempt each. Correct answers:

| | Stock Qwen4 | Unbound v1.3 | v1.4 uncalibrated | v1.4 calibrated |
|---|---:|---:|---:|---:|
| Knowledge (MMLU-Pro, 1,001) | 833 | 820 | 818 | 813 |
| Tool calls (BFCL, 1,258) | 977 | 1,073 | 1,079 | 1,094 |
| Code (LiveCodeBench, 175) | 85 | 81 | 83 | 73 |

- All three Unbound packs beat stock at tool calls. The calibrated one is 9.3 points ahead (95% CI 7.2 to 11.4).
- Calibrated against uncalibrated: tools +1.2 points (p = 0.18), knowledge -0.5 (p = 0.64), code -5.7 (p = 0.11).
  None of those is a real difference on this evidence. The code set is too small to settle a gap that size.
- After correcting for 18 comparisons, only the three tool-call wins over stock hold up.
- The v1.3 pack was made by someone else with different settings.

## Files

| File | What it does |
|---|---|
| `calib_stats_layerwise.py` | Collects expert statistics layer by layer and writes the `.npz` that `convert.py --expert-stats` reads |
| `merge_stats.py` | Adds up statistics that were collected in parts |
| `ref_layerwise.py` | Builds a quality-suite reference from a BF16 checkpoint, the same layer-by-layer way |
| `taskbench/tb.py` | Paired task test: same questions, seeds and engine for each pack |
| `results/` | Scorer output for the fidelity and task tables |

## Use

Get the calibration sets into `data/smoltalk`, `data/aya` and `data/sc2` (the same three sets Basalt's own
`qwen4_expert_stats.py` uses), then:

```bash
pip install -r requirements.txt

# two halves keep host memory down; the statistics are sums, so they add up
python calib_stats_layerwise.py --model CHECKPOINT --data data --out part0.npz --part 0 --parts 2
python calib_stats_layerwise.py --model CHECKPOINT --data data --out part1.npz --part 1 --parts 2
python merge_stats.py stats.npz part0.npz part1.npz

# in a Basalt checkout
python tools/convert/convert.py --checkpoint CHECKPOINT --out BASE.basalt --expert-stats stats.npz \
  --expert-device cuda --expert-batch 16 --ple-q iq4_nl --workers 8
```

Finish the pack with the dense and head steps from Basalt's docs. For RTX 30 cards, leave out `--hc-fp8` and
`--one-copy`: without FP8 hardware, the `hc_fp8` path handles one token at a time.

On the 3090, with the container capped at 22 GB of RAM, each half of the statistics took about 34 minutes. Rounding the
experts took about 2 hours.

**Check it worked.** At the end the script prints perplexity and top-1 on a few real conversations. We saw PPL 4.8 and
6.5 for the two halves. If yours is in the hundreds, the layered forward is broken for your checkpoint, so don't use
the statistics.

`taskbench/tb.py` runs model-written code when it grades. Run `grade` in a container with no network.

## Known issues

- Batching changes the results slightly compared with one sequence at a time: 0.2% of expert choices differ at layer 0,
  about 0.9% at layer 39. We put that down to BF16 rounding but have not proven it.
- Our uncalibrated pack crashes Basalt-Ampere v0.7.2 on the first generated token. Both packs run on
  [amurgola/basalt](https://github.com/amurgola/basalt) v0.7.0-luma.1. Cause unknown.

## Credit

MIT licensed. The calibration sets, sampling and statistics format come from Basalt by Jesús Gulfo. The model is
Qwen4-35B-A3B by Qwen, fine-tuned by nokeep labs. Other people have published calibrated v1.4 packs for newer cards,
including [sandpies](https://huggingface.co/sandpies/Qwen4-35B-A3B-Unbound-Calib-NVFP4-Basalt). The scripts were written
with help from Claude.
