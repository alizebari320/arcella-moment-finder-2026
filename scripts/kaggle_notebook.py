"""Kaggle starter notebook for the Arcella agent corpus.

Paste this whole file into a Kaggle notebook cell (with the dataset attached) and
run. It trains one small model with three heads, one per job the agent must do:

  1. moment retrieval   -> score every frame of a video against the query,
                           then read a [start,end] span off the matched frames
  2. translation        -> pull EN/AR/CKB/KMR embeddings into one shared space
  3. Kurdish semantics  -> map a Kurdish/Arabic/English query to concept labels

Why frame-level scoring and not "query -> timestamps": scene order inside a video
is random, so the query alone cannot predict a clock time. What a query CAN do is
discriminate which frames match it — that is the learnable task, and it is exactly
how the deployed search works (FAISS over frame/clip embeddings).

Splits are by VIDEO, never by row: the same moment appears in 4 languages x 5
kinds, so a random row split would leak the answer across languages.

No internet needed at train time: every input is a file in the attached dataset.
"""

from __future__ import annotations

# =========================================================================
# CELL 1 — environment
# =========================================================================
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

SEED = 2026
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"torch {torch.__version__} running on {DEVICE}")

# =========================================================================
# CELL 2 — locate the dataset (robust to whatever slug Kaggle gives it)
# =========================================================================
def find_data_root() -> Path:
    candidates = [Path("/kaggle/working/data"), Path("kaggle_out"), Path(".")]
    for base in list(candidates) + list(Path("/kaggle/input").glob("*")):
        if (base / "manifest.json").exists():
            return base
    # one level deeper, e.g. /kaggle/input/<slug>/<folder>/manifest.json
    for base in Path("/kaggle/input").glob("*/*"):
        if (base / "manifest.json").exists():
            return base
    raise SystemExit(
        "dataset not found: no manifest.json under /kaggle/input or /kaggle/working.\n"
        "If you uploaded the zip, run first:\n"
        "  !unzip -q /kaggle/input/<your-dataset-slug>/arcella-agent-corpus.zip -d /kaggle/working/data"
    )


DATA = find_data_root()
print(f"dataset: {DATA}")
MANIFEST = json.loads((DATA / "manifest.json").read_text(encoding="utf-8"))
print(json.dumps(MANIFEST["counts"], indent=2))

# =========================================================================
# CELL 3 — load the three training views
# =========================================================================
moments = pd.read_json(DATA / "annotations" / "moments.jsonl", lines=True)
queries = pd.read_json(DATA / "annotations" / "moment_queries.jsonl", lines=True)
frames = pd.read_csv(DATA / "frames.csv")
concepts = pd.read_json(DATA / "annotations" / "concepts.jsonl", lines=True)

Q_EMB = torch.from_numpy(np.load(DATA / "embeddings" / "queries_siglip2.npy").astype(np.float32))
F_EMB = torch.from_numpy(np.load(DATA / "embeddings" / "frames_siglip2.npy").astype(np.float32))
assert len(Q_EMB) == len(queries), "query embeddings and annotations are misaligned"
assert len(F_EMB) == len(frames), "frame embeddings and frames.csv are misaligned"
print(f"query embeddings {tuple(Q_EMB.shape)} | frame embeddings {tuple(F_EMB.shape)}")

# positional index: queries_meta.jsonl is emitted in the same order as
# moment_queries.jsonl, so the DataFrame position IS the embedding row.
queries = queries.reset_index(drop=True)
queries["emb_idx"] = np.arange(len(queries))

# concept labels live in moments.jsonl
queries = queries.merge(
    moments[["moment_id", "concepts"]], on="moment_id", how="left", validate="many_to_one"
)
assert queries["concepts"].notna().all(), "some query rows have no moment"

LANGS = ["en", "ar", "ckb", "kmr"]
T_MAX = float(max(queries["start_sec"].max(), queries["end_sec"].max()))
print(f"T_MAX = {T_MAX}s")

# video -> frame rows (frames.csv is already ordered by video, then time)
video_rows: dict[str, list[int]] = {}
video_times: dict[str, list[float]] = {}
for i, r in enumerate(frames.itertuples(index=False)):
    video_rows.setdefault(r.video_id, []).append(i)
    video_times.setdefault(r.video_id, []).append(float(r.t_sec))
for v in video_rows:
    order = np.argsort(video_times[v])
    video_rows[v] = [video_rows[v][i] for i in order]
    video_times[v] = [video_times[v][i] for i in order]
print(f"{len(video_rows)} videos, {sum(len(v) for v in video_rows.values())} frames")

# =========================================================================
# CELL 4 — the model
# =========================================================================
class ArcellaAgent(nn.Module):
    """Three heads over frozen SigLIP2 embeddings.

    ``rel_head``     (query, frame) pair -> relevance logit. Input is the
                     symmetric feature [q*f, |q-f|]; a small MLP learns which
                     dimensions matter. This is the moment-finding head.
    ``lang_head``    projects each language's embedding toward the shared space.
    ``concept_head`` query -> concept multi-hot (Kurdish scene semantics).
    """

    def __init__(self, dim: int = 768, n_concepts: int = 64, hidden: int = 256):
        super().__init__()
        self.rel_head = nn.Sequential(
            nn.Linear(4 * dim, hidden), nn.GELU(),
            nn.Linear(hidden, hidden), nn.GELU(),
            nn.Linear(hidden, 1),
        )
        self.lang_head = nn.Sequential(nn.Linear(dim, hidden), nn.GELU(), nn.Linear(hidden, dim))
        self.concept_head = nn.Sequential(nn.Linear(hidden, 128), nn.GELU(), nn.Linear(128, n_concepts))
        self.trunk = nn.Sequential(nn.Linear(dim, hidden), nn.GELU())

    def relevance(self, q: torch.Tensor, f: torch.Tensor) -> torch.Tensor:
        """q: [B,1,D] broadcast against f: [B,K,D] -> logits [B,K]."""
        prod = q * f
        diff = (q - f).abs()
        x = torch.cat([q.expand_as(f), f, prod, diff], dim=-1)
        return self.rel_head(x).squeeze(-1)

    def forward(self, emb: torch.Tensor) -> dict:
        z = self.trunk(emb)
        return {
            "text": self.lang_head(emb),
            "concepts": self.concept_head(z),
        }


concept_vocab = list(dict.fromkeys(concepts["concept_id"].tolist()))
concept_index = {c: i for i, c in enumerate(concept_vocab)}
print(f"concept vocabulary: {len(concept_vocab)} entries")

model = ArcellaAgent(n_concepts=len(concept_vocab)).to(DEVICE)
print(f"model parameters: {sum(p.numel() for p in model.parameters()):,}")

# =========================================================================
# CELL 5 — split by VIDEO (leak-free) and build training tensors
# =========================================================================
videos = sorted(video_rows)
rng = np.random.default_rng(SEED)
val_videos = set(rng.choice(videos, size=max(1, len(videos) // 10), replace=False).tolist())
is_val = queries["video_id"].isin(val_videos).to_numpy()
train_df = queries[~is_val].reset_index(drop=True)
val_df = queries[is_val].reset_index(drop=True)
print(f"videos: {len(videos)} total | {len(videos) - len(val_videos)} train | {len(val_videos)} val")
print(f"queries: {len(train_df)} train | {len(val_df)} val (rows follow their video)")

def multihot(df: pd.DataFrame) -> torch.Tensor:
    y = torch.zeros(len(df), len(concept_vocab), dtype=torch.float32)
    for i, row in enumerate(df["concepts"]):
        for c in row:
            j = concept_index.get(c)
            if j is not None:
                y[i, j] = 1.0
    return y

Y_CONCEPT = multihot(queries)
LANG_ID = torch.tensor([LANGS.index(l) for l in queries["lang"]])

# =========================================================================
# CELL 6 — train
# =========================================================================
BATCH = 32
EPOCHS = 3
LR = 3e-4
POS_WEIGHT = 5.0          # ~25 negatives per ~5 positives inside each video
TOP_K = 5                 # span readback: top-5 scoring frames (a scene is ~5s = ~5 frames)

opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)


def frame_batch(df: pd.DataFrame):
    """Stack [B,K,D] frame embeddings + [B,K] inside-GT labels for one batch."""
    B, K = len(df), len(next(iter(video_rows.values())))
    f = torch.empty(B, K, F_EMB.shape[1], dtype=torch.float32)
    y = torch.zeros(B, K, dtype=torch.float32)
    t = torch.zeros(B, K, dtype=torch.float32)
    for b, (_, r) in enumerate(df.iterrows()):
        rows = video_rows[r["video_id"]]
        f[b] = F_EMB[rows]
        ts = torch.tensor(video_times[r["video_id"]])
        t[b] = ts
        y[b] = ((ts >= r["start_sec"] - 0.3) & (ts <= r["end_sec"] + 0.3)).float()
    return f, y, t


def iou_seconds(a0, a1, b0, b1):
    left = torch.maximum(torch.minimum(a0, a1), torch.minimum(b0, b1))
    right = torch.minimum(torch.maximum(a0, a1), torch.maximum(b0, b1))
    inter = (right - left).clamp(min=0)
    union = (torch.maximum(a0, a1) - torch.minimum(a0, a1)) + \
            (torch.maximum(b0, b1) - torch.minimum(b0, b1)) - inter
    return inter / union.clamp(min=1e-6)


def run_epoch(df: pd.DataFrame, train: bool) -> dict:
    model.train(train)
    order = torch.randperm(len(df)) if train else torch.arange(len(df))
    tot = {"loss": 0.0, "n": 0, "iou": 0.0, "iou50": 0.0, "top1": 0.0}
    for s in range(0, len(df), BATCH):
        idx = order[s:s + BATCH]
        sub = df.iloc[idx.numpy()]
        q = Q_EMB[sub["emb_idx"].to_numpy()].to(DEVICE)            # [B,D]
        f, y_span, t = frame_batch(sub)
        f, y_span, t = f.to(DEVICE), y_span.to(DEVICE), t.to(DEVICE)
        b_idx = sub.index.to_numpy()
        y_con = Y_CONCEPT[b_idx].to(DEVICE)
        l_id = LANG_ID[b_idx].to(DEVICE)

        with torch.set_grad_enabled(train):
            logits = model.relevance(q.unsqueeze(1), f)             # [B,K]
            loss_rel = F.binary_cross_entropy_with_logits(
                logits, y_span, pos_weight=torch.tensor(POS_WEIGHT, device=DEVICE)
            )
            out = model(q)
            mask_en = l_id == LANGS.index("en")
            if mask_en.any() and (~mask_en).any():
                anchor = out["text"][mask_en].mean(0, keepdim=True)
                loss_align = F.mse_loss(out["text"][~mask_en], anchor.expand_as(out["text"][~mask_en]))
            else:
                loss_align = torch.zeros((), device=DEVICE)
            loss_con = F.binary_cross_entropy_with_logits(out["concepts"], y_con)
            loss = loss_rel + 0.25 * loss_con + 0.25 * loss_align

        if train:
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

        with torch.no_grad():
            # top-1 frame accuracy: does the highest-scoring frame sit inside the GT?
            top1 = logits.argmax(1) == y_span.float().argmax(1)
            # span readback: top-K scoring frames -> [min t, max t] padded by half a
            # frame. Matches how the deployed search merges top hits into spans.
            ious, good = [], []
            for b in range(len(sub)):
                k = min(TOP_K, logits.shape[1])
                sel = torch.topk(logits[b], k).indices
                lo = float(t[b][sel].min()) - 0.5
                hi = float(t[b][sel].max()) + 1.0
                lo, hi = max(lo, 0.0), min(hi, T_MAX)
                g0, g1 = float(sub.iloc[b]["start_sec"]), float(sub.iloc[b]["end_sec"])
                iou = float(iou_seconds(torch.tensor(lo), torch.tensor(hi),
                                        torch.tensor(g0), torch.tensor(g1)))
                ious.append(iou)
                good.append(iou >= 0.5)
        n = len(sub)
        tot["loss"] += float(loss) * n
        tot["iou"] += float(np.mean(ious)) * n
        tot["iou50"] += float(np.mean(good)) * n
        tot["top1"] += float(top1.float().mean()) * n
        tot["n"] += n
    if train:
        sched.step()
    return {k: v / max(tot["n"], 1) for k, v in tot.items() if k != "n"}


print("\nepoch | train loss / IoU / IoU@0.5 / top1 | val loss / IoU / IoU@0.5 / top1")
for epoch in range(EPOCHS):
    tr = run_epoch(train_df, train=True)
    va = run_epoch(val_df, train=False)
    print(f"  {epoch}  |  {tr['loss']:.4f} / {tr['iou']:.3f} / {tr['iou50']:.3f} / {tr['top1']:.3f}"
          f"  |  {va['loss']:.4f} / {va['iou']:.3f} / {va['iou50']:.3f} / {va['top1']:.3f}")

# =========================================================================
# CELL 7 — report + save
# =========================================================================
model.eval()
with torch.no_grad():
    va = run_epoch(val_df, train=False)
print(f"\nVALIDATION (held-out videos)")
print(f"  temporal IoU (mean)   : {va['iou']:.3f}")
print(f"  IoU >= 0.5            : {va['iou50']:.1%}")
print(f"  top-1 frame accuracy  : {va['top1']:.3f}")
print(f"  (baseline to beat: predicting the whole 30s video gives IoU ~0.17)")

torch.save(model.state_dict(), "arcella_agent.pt")
print("saved arcella_agent.pt -> download from the notebook Output tab")


@torch.no_grad()
def predict_moment(query_text_emb: np.ndarray, video_id: str) -> tuple[float, float]:
    """[768] query embedding + video id -> matched (start_sec, end_sec)."""
    rows = video_rows[video_id]
    q = torch.from_numpy(query_text_emb.astype(np.float32)).unsqueeze(0).to(DEVICE)
    f = F_EMB[rows].unsqueeze(0).to(DEVICE)
    logits = model.relevance(q, f)[0]
    t = torch.tensor(video_times[video_id])
    sel = torch.topk(logits, min(TOP_K, len(rows))).indices
    lo = max(float(t[sel].min()) - 0.5, 0.0)
    hi = min(float(t[sel].max()) + 1.0, T_MAX)
    return lo, hi


row = val_df.iloc[0]
p0, p1 = predict_moment(Q_EMB[int(row["emb_idx"])].cpu().numpy(), row["video_id"])
print(f"\nexample query : {row['text']}  [{row['lang']}]")
print(f"ground truth  : {row['start_sec']:.1f}s -> {row['end_sec']:.1f}s")
print(f"model predicts: {p0:.1f}s -> {p1:.1f}s   (video {row['video_id']})")
