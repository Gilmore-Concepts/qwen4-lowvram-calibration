"""Sum statistics files from calib_stats_layerwise.py --part runs into one convert.py --expert-stats file.
  merge_stats.py OUT.npz PART0.npz PART1.npz ...
Every array is a sum over tokens, so the parts add exactly. Arrays are summed one at a time (low memory)."""
import sys, zipfile
import numpy as np

out, parts = sys.argv[1], sys.argv[2:]
zs = [np.load(p, mmap_mode=None) for p in parts]
keys = zs[0].files
for z in zs[1:]:
    assert sorted(z.files) == sorted(keys), "parts hold different arrays"
zf = zipfile.ZipFile(out + ".partial", "w", allowZip64=True)
for k in keys:
    acc = zs[0][k].copy()
    for z in zs[1:]:
        acc += z[k]
    with zf.open(k + ".npy", "w", force_zip64=True) as fh:
        np.lib.format.write_array(fh, acc, allow_pickle=False)
    del acc
zf.close()
import os
os.replace(out + ".partial", out)
n = np.stack([np.load(out)[f"n_{l}"] for l in range(40)])
print(f"merged {len(parts)} parts, {len(keys)} arrays -> {out}; routed tokens per expert min {n.min():.0f} median {np.median(n):.0f} max {n.max():.0f}")
