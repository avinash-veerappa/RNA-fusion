#!/usr/bin/env python3
"""
Grouped visualizations for n=1 / n=2 / n=3 fusion-call sets within ONE cohort.
- n=1  => any1/fallback   (≥1 tool)
- n=2  => any2/primary    (≥2 tools)
- n=3  => any3 (all three tools), optional

Files are auto-detected by name:
  *_concordant_any1*_summary.tsv  -> n=1
  *_concordant_any2*_summary.tsv  -> n=2
  *_concordant_any3*_summary.tsv  -> n=3

Figures (group-aware; integer ticks; legends outside; no seaborn):
  1) counts_by_n.png  (unique pairs per n)
  2) groups_by_n.png  (bar: group contribution per n)
  3) oncoprint_samples_n{1,2,3}.png  (genes × samples; samples ordered by group; group color strip)
  4) top_genes_n{1,2,3}.png
  5) top_pairs_n{1,2,3}.png
  6) network_n{1,2,3}.png
Plus a multi-page PDF: all_pages_ncalls.pdf

Run:
  python viz_grouped_by_ncalls.py \
    --inputs-dir /path/to/GSE164677 \
    --group-map  /path/GSE164677_sample_groups.tsv \
    --outdir     /path/GSE164677_figs_ncalls \
    --top-genes 0 \
    --top-pairs 0
"""

import argparse, os, re
from collections import defaultdict
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.ticker import MaxNLocator
import networkx as nx

# ---------------- utilities ----------------

def ensure_dir(p): os.makedirs(p, exist_ok=True)

def legend_outside(ax, loc="upper left"):
    ax.legend(loc=loc, bbox_to_anchor=(1.02,1), borderaxespad=0., frameon=True)

def parse_sample_list(cell):
    if cell is None or (isinstance(cell,float) and np.isnan(cell)): return []
    s = str(cell).strip()
    if s == "": return []
    return [t for t in s.split(",") if t.strip() != ""]

# ---------------- load summary TSVs ----------------

EXPECTED_COLS = [
    "sample","geneA","geneB","pair_key",
    "samples_from_tools","tools_supporting","selection_reason",
    "arriba_breakpoints","fi_breakpoints","cs_breakpoints",
    "fusion_type"  # may or may not exist (v3/v3.1)
]

def label_from_name(fn):
    """Return n_calls from filename."""
    x = fn.lower()
    if "any3" in x: return 3
    if "any2" in x: return 2
    if "any1" in x or "fallback" in x: return 1
    # fallback: try to parse ..._n3_...
    m = re.search(r"_n([123])", x)
    return int(m.group(1)) if m else None

def coalesce_samples(df):
    """
    Collapse to per-pair rows with 'samples' = all samples containing the pair.
    Keep basic columns needed for plotting.
    """
    # ensure presence
    for c in ["sample","geneA","geneB","pair_key"]:
        if c not in df.columns: df[c] = None

    # collect samples per pair
    agg = (df.groupby(["pair_key","geneA","geneB"])
              .agg(samples=("sample", lambda s: ",".join(sorted(set([x for x in s.dropna().astype(str).tolist()])))))
              .reset_index())
    return agg

def load_one(path):
    try:
        df = pd.read_csv(path, sep="\t", dtype=str)
    except Exception:
        return None
    if df is None or df.empty:
        return None
    # normalize minimal columns
    for c in EXPECTED_COLS:
        if c not in df.columns: df[c] = None
    # collapse to one row per pair with list of samples
    collapsed = coalesce_samples(df)
    collapsed["src_path"] = os.path.basename(path)
    collapsed["n_calls"] = label_from_name(os.path.basename(path))
    return collapsed

def gather_inputs(inputs_dir=None, files=None):
    paths = []
    if files:
        for f in files:
            if os.path.exists(f): paths.append(f)
    if inputs_dir:
        for name in os.listdir(inputs_dir):
            n = name.lower()
            if n.endswith(".tsv") and "_summary" in n and (
                "concordant_any1" in n or "concordant_any2" in n or "concordant_any3" in n
            ):
                paths.append(os.path.join(inputs_dir, name))
    if not paths:
        raise SystemExit("No *_concordant_any{1,2,3}*_summary.tsv files found. Use --inputs-dir or --file.")
    dfs = []
    for p in sorted(paths):
        df = load_one(p)
        if df is not None and df["n_calls"].notna().any():
            dfs.append(df)
    if not dfs:
        raise SystemExit("Could not parse any inputs into n=1/2/3 sets.")
    return pd.concat(dfs, ignore_index=True)

# ---------------- group map ----------------

def load_group_map(path):
    df = pd.read_csv(path, sep="\t", dtype=str)
    if "sample" in df.columns and "group" in df.columns:
        kv = df[["sample","group"]].values.tolist()
    else:
        kv = df.iloc[:, :2].values.tolist()
    m = {}
    for s,g in kv:
        if pd.isna(s): continue
        m[str(s).strip()] = "Unlabeled" if pd.isna(g) else str(g).strip()
    return m

def map_samples_to_groups(samples, group_map):
    out = []
    for s in samples:
        out.append((s, group_map.get(s, "Unlabeled")))
    return out

# ---------------- plotting helpers ----------------

def save_fig(fig, png_path, pdf_pages):
    fig.tight_layout()
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    pdf_pages.savefig(fig)
    plt.close(fig)

# 1) Counts by n
def fig_counts_by_n(df_all, out_png, pdf):
    counts = (df_all.groupby("n_calls")["pair_key"].nunique()
                    .reset_index(name="pairs")
                    .sort_values("n_calls"))
    fig = plt.figure(figsize=(6,4)); ax = fig.add_subplot(111)
    x = np.arange(len(counts))
    ax.bar(x, counts["pairs"].tolist())
    ax.set_xticks(x); ax.set_xticklabels([f"n={int(v)}" for v in counts["n_calls"]])
    ax.set_ylabel("Unique fusion pairs")
    ax.set_title("Fusion pairs by n-calls")
    ax.yaxis.set_major_locator(MaxNLocator(integer=True))
    save_fig(fig, out_png, pdf)

# 2) Group contribution bars per n
def fig_groups_by_n(df_all, group_map, out_png, pdf):
    # build table groups × n with counts (pairs counted once per group if any sample in that group participates)
    table = defaultdict(lambda: defaultdict(int))
    for nval in sorted(df_all["n_calls"].dropna().unique()):
        sub = df_all[df_all["n_calls"]==nval]
        for _, r in sub.iterrows():
            samples = parse_sample_list(r["samples"])
            groups = set([g for _,g in map_samples_to_groups(samples, group_map)])
            for g in groups:
                table[g][int(nval)] += 1

    groups = sorted(table.keys())
    nlevels = sorted({int(n) for d in table.values() for n in d.keys()})
    if not groups or not nlevels:
        fig = plt.figure(figsize=(5,3)); ax=fig.add_subplot(111); ax.text(0.5,0.5,"No data", ha="center", va="center"); ax.axis("off")
        return save_fig(fig, out_png, pdf)

    # side-by-side bars
    width = 0.25
    fig = plt.figure(figsize=(max(7, 0.5*len(groups)), 4)); ax = fig.add_subplot(111)
    indices = np.arange(len(groups))
    for i, nval in enumerate(nlevels):
        vals = [table[g].get(nval, 0) for g in groups]
        ax.bar(indices + (i - (len(nlevels)-1)/2)*width, vals, width=width, label=f"n={nval}")
    ax.set_xticks(indices); ax.set_xticklabels(groups, rotation=45, ha="right")
    ax.set_ylabel("Pairs (group-wise)")
    ax.set_title("Group contributions by n-calls")
    ax.yaxis.set_major_locator(MaxNLocator(integer=True))
    legend_outside(ax)
    save_fig(fig, out_png, pdf)

# 3) Oncoprint per n (genes × samples, samples ordered by group)
def fig_oncoprint_samples_by_n(df_all, nval, group_map, out_png, pdf):
    sub = df_all[df_all["n_calls"]==nval]
    if sub.empty:
        fig = plt.figure(figsize=(5,3)); ax=fig.add_subplot(111); ax.text(0.5,0.5,f"No data for n={nval}", ha="center", va="center"); ax.axis("off")
        return save_fig(fig, out_png, pdf)

    genes = sorted(set(pd.concat([sub["geneA"], sub["geneB"]]).dropna().astype(str).tolist()))
    all_samples = set()
    for _, r in sub.iterrows():
        all_samples.update(parse_sample_list(r["samples"]))
    if not genes or not all_samples:
        fig = plt.figure(figsize=(5,3)); ax=fig.add_subplot(111); ax.text(0.5,0.5,"No data", ha="center", va="center"); ax.axis("off")
        return save_fig(fig, out_png, pdf)

    # order samples by group then name
    sg = map_samples_to_groups(sorted(all_samples), group_map)
    by_group = defaultdict(list)
    for s,g in sg:
        by_group[g].append(s)
    group_order = sorted(by_group.keys())
    ordered_samples = []
    for g in group_order:
        ordered_samples.extend(sorted(by_group[g]))

    SIDX = {s:j for j,s in enumerate(ordered_samples)}
    GIDX = {g:i for i,g in enumerate(genes)}
    mat = np.zeros((len(genes), len(ordered_samples)), dtype=int)
    for _, r in sub.iterrows():
        samples = parse_sample_list(r["samples"])
        for s in samples:
            if s not in SIDX: continue
            j = SIDX[s]
            ga, gb = r["geneA"], r["geneB"]
            if ga in GIDX: mat[GIDX[ga], j] = 1
            if gb in GIDX: mat[GIDX[gb], j] = 1

    fig = plt.figure(figsize=(max(8, 0.20*len(ordered_samples)), max(4, 0.30*len(genes))))
    ax = fig.add_subplot(111)
    im = ax.imshow(mat, aspect="auto", interpolation="nearest", vmin=0, vmax=1)
    ax.set_xticks(range(len(ordered_samples))); ax.set_xticklabels(ordered_samples, rotation=90)
    ax.set_yticks(range(len(genes))); ax.set_yticklabels(genes)
    ax.set_xlabel("Samples (grouped)"); ax.set_ylabel("Genes")
    ax.set_title(f"Oncoprint: genes × samples (n={nval})")
    cbar = fig.colorbar(im, ax=ax); cbar.set_label("Presence"); cbar.set_ticks([0,1]); cbar.set_ticklabels(["0","1"])

    # group color strip
    ax2 = ax.inset_axes([0, 1.01, 1, 0.05])
    palette = plt.cm.get_cmap('tab20').colors
    group_colors = {g: palette[i % len(palette)] for i,g in enumerate(group_order)}
    x0 = 0
    for g in group_order:
        n = len(by_group[g])
        if n == 0: continue
        ax2.bar(np.arange(x0, x0+n), [1]*n, align='edge', color=group_colors[g])
        x0 += n
    ax2.set_xlim(-0.5, len(ordered_samples)-0.5); ax2.set_ylim(0,1); ax2.set_axis_off()
    # legend outside
    handles = [plt.Rectangle((0,0),1,1, color=group_colors[g]) for g in group_order]
    ax.legend(handles, group_order, title="Groups", loc="upper left", bbox_to_anchor=(1.02,1))
    save_fig(fig, out_png, pdf)

# 4) Top genes / pairs per n
def fig_top_genes_by_n(df_all, nval, out_png, pdf, top_n=0):
    sub = df_all[df_all["n_calls"]==nval]
    if sub.empty:
        fig = plt.figure(figsize=(5,3)); ax=fig.add_subplot(111); ax.text(0.5,0.5,f"No genes for n={nval}", ha="center", va="center"); ax.axis("off")
        return save_fig(fig, out_png, pdf)
    gser = pd.Series(pd.concat([sub["geneA"], sub["geneB"]]))
    freq = gser.value_counts()
    if top_n and top_n>0: freq = freq.head(top_n)
    freq = freq.reset_index().rename(columns={"index":"gene", 0:"count", "gene":"count"}); freq.columns=["gene","count"]
    fig = plt.figure(figsize=(6, max(3, 0.3*len(freq)))); ax=fig.add_subplot(111)
    y = np.arange(len(freq)); ax.barh(y, freq["count"].tolist())
    ax.set_yticks(y); ax.set_yticklabels(freq["gene"].tolist()); ax.invert_yaxis()
    ax.set_xlabel("Occurrences"); ax.set_title(f"Top genes (n={nval})" if top_n else f"All genes (n={nval})")
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    save_fig(fig, out_png, pdf)

def fig_top_pairs_by_n(df_all, nval, out_png, pdf, top_n=0):
    sub = df_all[df_all["n_calls"]==nval]
    if sub.empty:
        fig = plt.figure(figsize=(5,3)); ax=fig.add_subplot(111); ax.text(0.5,0.5,f"No pairs for n={nval}", ha="center", va="center"); ax.axis("off")
        return save_fig(fig, out_png, pdf)
    counts = sub["pair_key"].value_counts()
    if top_n and top_n>0: counts = counts.head(top_n)
    counts = counts.reset_index().rename(columns={"index":"pair_key","pair_key":"count"})
    fig = plt.figure(figsize=(6, max(3, 0.3*len(counts)))); ax=fig.add_subplot(111)
    y = np.arange(len(counts)); ax.barh(y, counts["count"].tolist())
    ax.set_yticks(y); ax.set_yticklabels(counts["pair_key"].tolist()); ax.invert_yaxis()
    ax.set_xlabel("Occurrences"); ax.set_title(f"Top pairs (n={nval})" if top_n else f"All pairs (n={nval})")
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    save_fig(fig, out_png, pdf)

# 5) Network per n
def build_network(df_n):
    tmp = df_n[["pair_key","geneA","geneB"]].drop_duplicates()
    if tmp.empty: return nx.Graph()
    node_w = pd.Series(pd.concat([tmp["geneA"], tmp["geneB"]])).value_counts().to_dict()
    pair_to_genes = tmp.groupby("pair_key").apply(lambda x:(x.iloc[0]["geneA"], x.iloc[0]["geneB"])).to_dict()
    G = nx.Graph()
    for g,w in node_w.items(): G.add_node(g, weight=int(w))
    for pk,(a,b) in pair_to_genes.items():
        if a==b: continue
        # edge weight = number of occurrences (pairs are deduped so use 1)
        G.add_edge(a,b, weight=1)
    return G

def draw_network(G, out_png, pdf, title):
    n, m = G.number_of_nodes(), G.number_of_edges()
    if n==0 or m==0:
        fig = plt.figure(figsize=(5,3)); ax=fig.add_subplot(111); ax.text(0.5,0.5,"No edges to draw", ha="center", va="center"); ax.axis("off")
        return save_fig(fig, out_png, pdf)
    k = 1.0/np.sqrt(max(n,1)); pos = nx.spring_layout(G, k=k, iterations=300, seed=42)
    node_w = np.array([G.nodes[v].get("weight",1) for v in G.nodes()])
    node_sizes = 300 + 1200*(node_w-node_w.min())/max(1, (node_w.max()-node_w.min())) if node_w.max()>0 else np.full_like(node_w, 600, dtype=float)
    edge_w = np.array([G.edges[e].get("weight",1) for e in G.edges()])
    edge_widths = 0.5 + 5.5*(edge_w-edge_w.min())/max(1, (edge_w.max()-edge_w.min())) if edge_w.max()>0 else np.full_like(edge_w, 1.5, dtype=float)
    W = int(min(max(8, n*0.22), 24)); H = int(min(max(6, n*0.18), 20))
    fig = plt.figure(figsize=(W,H)); ax=fig.add_subplot(111)
    ax.set_title(title)
    nx.draw_networkx_edges(G, pos, ax=ax, width=edge_widths)
    nx.draw_networkx_nodes(G, pos, ax=ax, node_size=node_sizes)
    labels = {v:v for v in G.nodes()}; label_pos = pos.copy()
    coords = np.array([label_pos[v] for v in G.nodes()]); names = list(G.nodes()); thresh=0.02
    for _ in range(5):
        moved=False
        for i in range(len(names)):
            for j in range(i+1, len(names)):
                xi,yi=coords[i]; xj,yj=coords[j]; dx,dy=xj-xi,yj-yi; dist=np.hypot(dx,dy)
                if dist < thresh:
                    if dist==0: dx,dy=1e-3,0
                    ux,uy=dx/dist,dy/dist; shift=(thresh-dist)/2.0
                    coords[i]=(xi-ux*shift, yi-uy*shift); coords[j]=(xj+ux*shift, yj+uy*shift); moved=True
        if not moved: break
    for i,v in enumerate(names): label_pos[v]=tuple(coords[i])
    nx.draw_networkx_labels(G, label_pos, labels=labels, font_size=8,
                            bbox=dict(facecolor="white", alpha=0.6, edgecolor="none", pad=0.2))
    ax.set_axis_off(); plt.tight_layout()
    save_fig(fig, out_png, pdf)

# ---------------- main ----------------

def main():
    ap = argparse.ArgumentParser(description="Group-aware visuals for n=1/2/3 fusion-call sets (single cohort).")
    ap.add_argument("--inputs-dir", help="Dir with *_concordant_any{1,2,3}*_summary.tsv")
    ap.add_argument("--file", action="append", help="Explicit summary TSV (repeatable)")
    ap.add_argument("--group-map", required=True, help="TSV: sample<TAB>group for this cohort")
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--top-genes", type=int, default=0)
    ap.add_argument("--top-pairs", type=int, default=0)
    args = ap.parse_args()

    ensure_dir(args.outdir)
    df_all = gather_inputs(inputs_dir=args.inputs_dir, files=args.file)
    group_map = load_group_map(args.group_map)

    # multi-page PDF
    pdf_path = os.path.join(args.outdir, "all_pages_ncalls.pdf")
    with PdfPages(pdf_path) as pdf:
        # 1) counts by n
        fig_counts_by_n(df_all, os.path.join(args.outdir, "fig_counts_by_n.png"), pdf)

        # 2) groups by n
        fig_groups_by_n(df_all, group_map, os.path.join(args.outdir, "fig_groups_by_n.png"), pdf)

        # 3) per-n oncoprints + top genes/pairs + network
        for nval in sorted(df_all["n_calls"].dropna().unique()):
            nint = int(nval)
            fig_oncoprint_samples_by_n(df_all, nint, group_map,
                                       os.path.join(args.outdir, f"fig_oncoprint_samples_n{nint}.png"), pdf)
            fig_top_genes_by_n(df_all, nint, os.path.join(args.outdir, f"fig_top_genes_n{nint}.png"), pdf, top_n=args.top_genes)
            fig_top_pairs_by_n(df_all, nint, os.path.join(args.outdir, f"fig_top_pairs_n{nint}.png"), pdf, top_n=args.top_pairs)

            sub = df_all[df_all["n_calls"]==nint]
            G = build_network(sub)
            draw_network(G, os.path.join(args.outdir, f"fig_network_n{nint}.png"), pdf, title=f"Gene network (n={nint})")

    print(f"Wrote figures to: {args.outdir}")
    print(f"Multi-page PDF: {pdf_path}")

if __name__ == "__main__":
    main()
