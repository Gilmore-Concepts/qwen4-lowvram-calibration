"""Layer-by-layer BF16 expert statistics for convert.py --expert-stats, for cards that cannot hold the model.

Same statistics as tools/convert/qwen4_expert_stats.py (x2, h2, n, cx, ch, hh per layer, same calibration sets and
sampling seeds, chat template with reasoning off, cut at 4096 tokens), but instead of running the model in vLLM it runs
the transformers Qwen4-MoE decoder layers one at a time on the GPU in BF16: each layer's weights are read from the
checkpoint once, every calibration sequence passes through it, and the sequences' hidden states wait in host memory
for the next layer. The n-gram table (41 GB) is never loaded whole: only the rows the calibration tokens hash to are
read, shard by shard.

  calib_stats_layerwise.py --model DIR --data DATA_DIR --out STATS.npz [--chat N --multi N --code N] [--check N]

--check N: after the last layer, the next-token PPL and top-1 of the first N sequences (a sanity check that the
layered forward is the model).
"""
import argparse, glob, json, math, os, re, sys, time, zipfile

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from safetensors import safe_open
from transformers import AutoConfig, AutoTokenizer
import transformers.models.qwen4_moe.modeling_qwen4_moe as M

MAXLEN = 4096
torch.backends.cuda.matmul.allow_tf32 = False


def conversations(data, n_chat, n_multi, n_code):          # identical to qwen4_expert_stats.py
    out = []
    df = pd.read_parquet(glob.glob(f"{data}/smoltalk/data/all/test-*.parquet")[0]).sample(frac=1, random_state=1)
    for m in df["messages"][:n_chat]:
        out.append([{"role": x["role"], "content": x["content"]} for x in m if x["role"] in ("user", "assistant", "system")])
    df = pd.read_parquet(glob.glob(f"{data}/aya/data/train-*.parquet")[0])
    df = df[(df["language_code"] != "eng") & (df["targets"].str.len() >= 200)].sample(frac=1, random_state=2)
    for r in df.head(n_multi).itertuples():
        out.append([{"role": "user", "content": r.inputs}, {"role": "assistant", "content": r.targets}])
    df = pd.read_parquet(glob.glob(f"{data}/sc2/data/train-*.parquet")[0]).sample(frac=1, random_state=3)
    for r in df.head(n_code).itertuples():
        out.append([{"role": "user", "content": r.instruction}, {"role": "assistant", "content": r.response}])
    return out


class Ckpt:
    def __init__(self, d):
        self.d = d
        self.idx = json.load(open(f"{d}/model.safetensors.index.json"))["weight_map"]
        self.files = {}

    def f(self, name):
        fn = self.idx[name]
        if fn not in self.files:
            self.files[fn] = safe_open(f"{self.d}/{fn}", "pt", device="cpu")
        return self.files[fn]

    def get(self, name, device="cuda"):
        return self.f(name).get_tensor(name).to(device)

    def prefix(self, p):
        return [k for k in self.idx if k.startswith(p)]


class StubEmbedding(torch.nn.Module):
    """Stands in for the n-gram table while the layer is built (no 41 GB allocation)."""
    def __init__(self, num, dim, *a, **k):
        super().__init__()
        self.num, self.dim = num, dim


class CompactLookup(torch.nn.Module):
    """The n-gram table rows the calibration tokens use: ids are mapped through a sorted list of the used rows."""
    def __init__(self, used, rows):
        super().__init__()
        self.register_buffer("weight", torch.empty(0, device="cuda"), persistent=False)   # the caller reads .weight.device
        self.used = used.cuda()            # sorted int64 global row ids
        self.rows = rows.cuda()            # [len(used), dim] bf16

    def forward(self, ids):
        pos = torch.searchsorted(self.used, ids.reshape(-1))
        assert torch.equal(self.used[pos], ids.reshape(-1)), "n-gram row missing from the compact table"
        return self.rows[pos].reshape(*ids.shape, -1)


class IdCollector(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("weight", torch.empty(0, device="cuda"), persistent=False)
        self.ids = []

    def forward(self, ids):
        self.ids.append(ids.reshape(-1).cpu())
        return torch.zeros(*ids.shape, 128, dtype=torch.bfloat16, device=ids.device)


def build_layer(tc, l):
    real = torch.nn.Embedding
    M.nn.Embedding = StubEmbedding
    try:
        with torch.device("cuda"):
            layer = M.Qwen4MoeTextDecoderLayer(tc, l)
    finally:
        M.nn.Embedding = real
    return layer.to(torch.bfloat16)


def load_layer(layer, ck, l):
    p = f"model.language_model.layers.{l}."
    sd = layer.state_dict()
    keys = [k for k in ck.prefix(p) if "ngram_embedding.shard_" not in k]
    got = set()
    for k in keys:
        n = k[len(p):]
        if n not in sd:
            sys.exit(f"layer {l}: checkpoint tensor {n} has no place in the layer")
        t = ck.get(k)
        if sd[n].shape != t.shape:
            sys.exit(f"layer {l}: {n} shape {tuple(t.shape)} vs {tuple(sd[n].shape)}")
        sd[n].copy_(t.to(sd[n].dtype))
        got.add(n)
    missing = [n for n in sd if n not in got]
    if missing:
        sys.exit(f"layer {l}: no checkpoint tensor for {missing}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True); ap.add_argument("--data", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--chat", type=int, default=1200); ap.add_argument("--multi", type=int, default=800)
    ap.add_argument("--code", type=int, default=600); ap.add_argument("--check", type=int, default=24)
    ap.add_argument("--flush-tokens", type=int, default=16384)
    ap.add_argument("--batch-tokens", type=int, default=32768)
    ap.add_argument("--batch-square", type=int, default=4096 * 4096,
                    help="cap on batch x length^2: the full-attention layers' masks grow with the square of the length")
    ap.add_argument("--part", type=int, default=0); ap.add_argument("--parts", type=int, default=1)
    a = ap.parse_args()
    t0 = time.time()
    cfg = AutoConfig.from_pretrained(a.model, trust_remote_code=True)
    tc = cfg.text_config
    tc._attn_implementation = "sdpa"
    E, H, FF, K, L = tc.num_experts, tc.hidden_size, tc.moe_intermediate_size, tc.num_experts_per_tok, tc.num_hidden_layers
    tok = AutoTokenizer.from_pretrained(a.model, trust_remote_code=True)
    seqs = []
    for c in conversations(a.data, a.chat, a.multi, a.code):
        ids = tok.apply_chat_template(c, tokenize=True, add_generation_prompt=False, reasoning_effort="off")
        ids = list(ids["input_ids"] if isinstance(ids, dict) else ids)[:MAXLEN]
        seqs.append(torch.tensor(ids, dtype=torch.long)[None])
    seqs = seqs[a.part::a.parts]                  # the statistics are sums: parts run separately and add up
    ntok = sum(s.shape[1] for s in seqs)
    print(f"{len(seqs)} conversations, {ntok} tokens", flush=True)
    # batches of similar length, right-padded: every part of this model is causal (attention, GDN, the convolutions,
    # the n-gram hash), so padding after a sequence's end cannot change its real positions; pads are left out of the
    # statistics and the check
    eos = tc.eos_token_id[0] if isinstance(tc.eos_token_id, list) else tc.eos_token_id
    order = sorted(range(len(seqs)), key=lambda i: seqs[i].shape[1])
    groups, cur_g = [], []
    for i in order:
        T = seqs[i].shape[1]                  # sorted ascending, so T is the batch's longest
        if cur_g and ((len(cur_g) + 1) * T > a.batch_tokens or (len(cur_g) + 1) * T * T > a.batch_square):
            groups.append(cur_g); cur_g = []
        cur_g.append(i)
    groups.append(cur_g)
    bids, bvalid = [], []
    for g in groups:
        T = max(seqs[i].shape[1] for i in g)
        x = torch.full((len(g), T), eos, dtype=torch.long); v = torch.zeros(len(g), T, dtype=torch.bool)
        for r, i in enumerate(g):
            n = seqs[i].shape[1]; x[r, :n] = seqs[i][0]; v[r, :n] = True
        bids.append(x); bvalid.append(v)
    print(f"{len(groups)} batches, {sum(x.numel() for x in bids)} padded tokens", flush=True)
    ck = Ckpt(a.model)
    pfx = "model.language_model."

    # embeddings and rotary, the model's own preamble
    emb = ck.get(pfx + "embed_tokens.weight")
    with torch.device("cuda"):
        rot = M.Qwen4MoeTextRotaryEmbedding(config=tc)
    states = []
    for s in bids:
        states.append(emb[s.cuda()].repeat(1, 1, tc.hc_count).cpu())
    del emb
    torch.cuda.empty_cache()

    def preamble(s):
        x = s.cuda()
        pos = torch.arange(x.shape[1], device="cuda").view(1, 1, -1).expand(4, x.shape[0], -1)[1:]
        dummy = torch.empty(x.shape[0], x.shape[1], H, dtype=torch.bfloat16, device="cuda")
        mk = {"config": tc, "inputs_embeds": dummy, "attention_mask": None, "cache": None}
        return x, rot(dummy, pos), M.create_compression_mask(**mk), M.create_recurrent_attention_mask(**mk)

    zf = zipfile.ZipFile(a.out + ".partial", "w", allowZip64=True)

    def save(name, arr):
        with zf.open(name + ".npy", "w", force_zip64=True) as fh:
            np.lib.format.write_array(fh, np.ascontiguousarray(arr), allow_pickle=False)

    nmin = None
    for l in range(L):
        tl = time.time()
        layer = build_layer(tc, l)
        load_layer(layer, ck, l)
        layer.eval()
        if layer.ple is not None:                 # the n-gram table: only the rows these tokens hash to
            ne = layer.ple.ple_embedding
            col = IdCollector(); ne.ngram_embedding = col
            with torch.no_grad():
                for s in bids:
                    ne(s.cuda(), None)
            used = torch.unique(torch.cat(col.ids))
            per = ck.f(pfx + f"layers.{l}.ple.ple_embedding.ngram_embedding.shard_0.weight").get_slice(
                pfx + f"layers.{l}.ple.ple_embedding.ngram_embedding.shard_0.weight").get_shape()[0]
            rows = torch.empty(len(used), 128, dtype=torch.bfloat16)
            for sh in range(tc.split_ngram_parts):
                sel = ((used >= sh * per) & (used < (sh + 1) * per)).nonzero().reshape(-1)
                if len(sel) == 0:
                    continue
                n = pfx + f"layers.{l}.ple.ple_embedding.ngram_embedding.shard_{sh}.weight"
                t = ck.f(n).get_tensor(n)
                rows[sel] = t[used[sel] - sh * per]
                del t
            ne.ngram_embedding = CompactLookup(used, rows)
            print(f"layer {l}: n-gram table, {len(used)} rows used ({len(used) * 256 / 2**20:.0f} MiB)", flush=True)

        gw = layer.mlp.gate.weight.float()
        gu = layer.mlp.experts.gate_up_proj          # [E, 2 FF, H], gate rows first
        acc = [torch.zeros(E, H, dtype=torch.float64, device="cuda"), torch.zeros(E, FF, dtype=torch.float64, device="cuda"),
               torch.zeros(E, dtype=torch.float64, device="cuda"), torch.zeros(H, H, dtype=torch.float32, device="cuda"),
               torch.zeros(FF, FF, dtype=torch.float32, device="cuda"), torch.zeros(E, FF, FF, dtype=torch.float32, device="cuda")]
        buf, cur = [], {}

        def flush():
            if not buf:
                return
            x = torch.cat(buf).float(); buf.clear()
            fid = torch.topk(x @ gw.t(), K, dim=-1).indices.reshape(-1)
            xr = x.repeat_interleave(K, 0)
            acc[0].index_add_(0, fid, (xr * xr).double())
            acc[2].index_add_(0, fid, torch.ones_like(fid, dtype=torch.float64))
            acc[3] += K * (x.t() @ x)
            order = torch.argsort(fid)
            xs, cnt, p0 = xr[order], torch.bincount(fid, minlength=E).tolist(), 0
            for e in range(E):
                if cnt[e] == 0:
                    continue
                xe = xs[p0:p0 + cnt[e]]; p0 += cnt[e]
                w = gu[e].float()
                h = F.silu(xe @ w[:FF].t()) * (xe @ w[FF:].t())
                acc[1][e] += (h * h).sum(0).double()
                hh = h.t() @ h
                acc[4] += hh
                acc[5][e] += hh

        def hook(mod, args, kwargs):
            x = args[0] if args else kwargs["hidden_states"]
            buf.append(x.reshape(cur["valid"].shape[0], cur["valid"].shape[1], H)[cur["valid"]].detach())
            if sum(b.shape[0] for b in buf) >= a.flush_tokens:
                flush()

        hd = layer.mlp.register_forward_pre_hook(hook, with_kwargs=True)
        with torch.no_grad():
            for i, s in enumerate(bids):
                cur["valid"] = bvalid[i].cuda()
                ids, pe, am, cm = preamble(s)
                states[i] = layer(states[i].cuda(), position_embeddings=pe, attention_mask=am, conv_mask=cm,
                                  cache=None, ple_input_ids=ids).cpu()
            flush()
        hd.remove()
        for k, v in zip(("x2", "h2", "n", "cx", "ch", "hh"), acc):
            save(f"{k}_{l}", v.cpu().numpy())
        n = acc[2].cpu().numpy()
        nmin = n.min() if nmin is None else min(nmin, n.min())
        bad = [i for i, s in enumerate(states[:4]) if not torch.isfinite(s).all()]
        print(f"layer {l}: {time.time() - tl:.0f}s, routed per expert min {n.min():.0f} median {np.median(n):.0f} "
              f"max {n.max():.0f}{', NON-FINITE states ' + str(bad) if bad else ''}  (total {time.time() - t0:.0f}s)", flush=True)
        del layer, acc, gu, gw
        torch.cuda.empty_cache()
    zf.close()
    os.replace(a.out + ".partial", a.out)

    # sanity check: the layered forward should predict real text like the model does
    with torch.no_grad(), torch.device("cuda"):
        mix = M.Qwen4MoeTextGatedResidual(tc, use_combine=False).to(torch.bfloat16)
    mp = pfx + "hyper_connection_mixer."
    for n, t in mix.state_dict().items():
        t.copy_(ck.get(mp + n))
    head = ck.get("lm_head.weight")
    nll, nt, top1 = 0.0, 0, 0
    with torch.no_grad():
        nchk = 0
        for i in range(len(bids)):
            hs = mix(states[i].cuda())
            for r in range(bids[i].shape[0]):
                if order.index(groups[i][r]) >= 0 and groups[i][r] >= a.check:
                    continue
                n = int(bvalid[i][r].sum())
                lg = (hs[r, :n - 1] @ head.t()).float()
                tgt = bids[i][r, 1:n].cuda()
                nll += F.cross_entropy(lg, tgt, reduction="sum").item(); nt += len(tgt)
                top1 += (lg.argmax(-1) == tgt).sum().item(); nchk += 1
    print(f"check: {nchk} sequences (the first {a.check} by input order), {nt} tokens, PPL {math.exp(nll / nt):.3f}, "
          f"top-1 {100 * top1 / nt:.2f}%", flush=True)
    print(f"STATS_DONE {a.out} in {time.time() - t0:.0f}s; routed tokens per expert min {nmin:.0f}", flush=True)


if __name__ == "__main__":
    main()
