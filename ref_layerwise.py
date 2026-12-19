"""Quality-suite reference for a Qwen4-MoE checkpoint too big for the card: same token streams, roles and row format as
an existing reference file, distributions from this checkpoint's BF16 forward run one decoder layer at a time.
  ref_layerwise.py --model DIR --like REF.safetensors --out OUT.safetensors [--max-len 5120]
Conversations longer than --max-len get no rows (basalt_score.py skips them too)."""
import argparse, json, time
import numpy as np
import torch
from safetensors import safe_open
from safetensors.numpy import save_file
from transformers import AutoConfig
import transformers.models.qwen4_moe.modeling_qwen4_moe as M
from calib_stats_layerwise import Ckpt, build_layer, load_layer, IdCollector, CompactLookup

CUM_STOP, CAP = 1 - 1e-6, 256
ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True); ap.add_argument("--like", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--max-len", type=int, default=5120); ap.add_argument("--batch-tokens", type=int, default=32768)
ap.add_argument("--batch-square", type=int, default=4096 * 4096)
ap.add_argument("--name", default="", help="model name to record in the output file")
a = ap.parse_args()
t0 = time.time()
with safe_open(a.like, "np") as f:
    like = {k: f.get_tensor(k) for k in ("tokens", "roles", "conv_off")}
    meta = dict(f.metadata())
toks, roles, off = like["tokens"], like["roles"], like["conv_off"]
tc = AutoConfig.from_pretrained(a.model, trust_remote_code=True).text_config
tc._attn_implementation = "sdpa"
H = tc.hidden_size
eos = tc.eos_token_id[0] if isinstance(tc.eos_token_id, list) else tc.eos_token_id
convs = [c for c in range(len(off) - 1) if off[c + 1] - off[c] <= a.max_len]
ln = {c: int(off[c + 1] - off[c]) for c in convs}
groups, g = [], []
for c in sorted(convs, key=lambda c: ln[c]):
    if g and ((len(g) + 1) * ln[c] > a.batch_tokens or (len(g) + 1) * ln[c] ** 2 > a.batch_square):
        groups.append(g); g = []
    g.append(c)
groups.append(g)
bids = []
for g in groups:
    x = torch.full((len(g), max(ln[c] for c in g)), eos, dtype=torch.long)
    for r, c in enumerate(g):
        x[r, :ln[c]] = torch.from_numpy(toks[off[c]:off[c + 1]].astype(np.int64))
    bids.append(x)
print(f"{len(convs)} conversations, {sum(ln.values())} tokens, {len(groups)} batches", flush=True)

ck, pfx = Ckpt(a.model), "model.language_model."
emb = ck.get(pfx + "embed_tokens.weight")
with torch.device("cuda"):
    rot = M.Qwen4MoeTextRotaryEmbedding(config=tc)
states = [emb[s.cuda()].repeat(1, 1, tc.hc_count).cpu() for s in bids]
del emb
with torch.no_grad():
    for l in range(tc.num_hidden_layers):
        layer = build_layer(tc, l); load_layer(layer, ck, l); layer.eval()
        if layer.ple is not None:
            ne = layer.ple.ple_embedding
            col = IdCollector(); ne.ngram_embedding = col
            for s in bids:
                ne(s.cuda(), None)
            used = torch.unique(torch.cat(col.ids))
            sp = pfx + f"layers.{l}.ple.ple_embedding.ngram_embedding.shard_"
            per = ck.f(sp + "0.weight").get_slice(sp + "0.weight").get_shape()[0]
            rows = torch.empty(len(used), 128, dtype=torch.bfloat16)
            for sh in range(tc.split_ngram_parts):
                sel = ((used >= sh * per) & (used < (sh + 1) * per)).nonzero().reshape(-1)
                if len(sel):
                    rows[sel] = ck.f(f"{sp}{sh}.weight").get_tensor(f"{sp}{sh}.weight")[used[sel] - sh * per]
            ne.ngram_embedding = CompactLookup(used, rows)
        for i, s in enumerate(bids):
            x = s.cuda()
            pos = torch.arange(x.shape[1], device="cuda").view(1, 1, -1).expand(4, x.shape[0], -1)[1:]
            d = torch.empty(x.shape[0], x.shape[1], H, dtype=torch.bfloat16, device="cuda")
            mk = {"config": tc, "inputs_embeds": d, "attention_mask": None, "cache": None}
            states[i] = layer(states[i].cuda(), position_embeddings=rot(d, pos), attention_mask=M.create_compression_mask(**mk),
                              conv_mask=M.create_recurrent_attention_mask(**mk), cache=None, ple_input_ids=x).cpu()
        del layer
        torch.cuda.empty_cache()
        print(f"layer {l} done, {time.time() - t0:.0f}s", flush=True)
    with torch.device("cuda"):
        mix = M.Qwen4MoeTextGatedResidual(tc, use_combine=False).to(torch.bfloat16)
    for n, t in mix.state_dict().items():
        t.copy_(ck.get(pfx + "hyper_connection_mixer." + n))
    head = ck.get("lm_head.weight")
    res = {}
    for i, g in enumerate(groups):
        hs = mix(states[i].cuda())
        for r, c in enumerate(g):
            ro = roles[off[c]:off[c + 1]]
            want = np.nonzero(ro[1:] == 1)[0]                # row i predicts token i+1; assistant targets only
            idl, lpl, lens, left = [], [], np.zeros(ln[c], np.int64), np.zeros(ln[c], np.float32)
            for p in range(0, len(want), 512):
                w = want[p:p + 512]
                lp = torch.log_softmax((hs[r, torch.from_numpy(w).cuda()] @ head.t()).float(), -1)   # bf16 logits, as vLLM
                v, ix = lp.double().topk(CAP, -1)
                cum = v.exp().cumsum(-1)
                k = ((cum < CUM_STOP).sum(-1) + 1).clamp(max=CAP).cpu().numpy()
                v, ix, cum = v.cpu().numpy(), ix.cpu().numpy(), cum.cpu().numpy()
                for j, q in enumerate(w):
                    idl.append(ix[j, :k[j]].astype(np.int32)); lpl.append(v[j, :k[j]].astype(np.float32))
                    lens[q] = k[j]; left[q] = max(0.0, 1.0 - cum[j, k[j] - 1])
            res[c] = (idl, lpl, lens, left)
ids, lps, lens, left = [], [], [], []
for c in range(len(off) - 1):
    if c in res:
        ids += res[c][0]; lps += res[c][1]; lens.append(res[c][2]); left.append(res[c][3])
    else:
        n = int(off[c + 1] - off[c]); lens.append(np.zeros(n, np.int64)); left.append(np.zeros(n, np.float32))
ro = np.concatenate([[0], np.cumsum(np.concatenate(lens))]).astype(np.int64)
meta.update(model=a.name or a.model.rstrip("/").split("/")[-1], vllm_version="none: transformers layer by layer",
            settings=json.dumps(dict(dtype="bfloat16", engine="ref_layerwise.py", cum_stop=CUM_STOP, cap=CAP, max_len=a.max_len,
                                     text="token streams of the base-model reference, teacher-forced")))
meta.pop("model_index_sha256", None); meta.pop("score_seconds", None)
save_file(dict(tokens=toks, roles=roles, conv_off=off, row_off=ro, topk_ids=np.concatenate(ids), topk_lp=np.concatenate(lps),
               leftover=np.concatenate(left)), a.out, metadata=meta)
print(f"REF_DONE rows={int((np.diff(ro) > 0).sum())} entries={ro[-1]} in {time.time() - t0:.0f}s", flush=True)
