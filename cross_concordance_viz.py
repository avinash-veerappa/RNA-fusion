#!/usr/bin/env python3
"""
Visualizations for outputs from cross_dataset_concordance_v1_1.py

Figures produced:
  1) Counts per comparison (bar)
  2) Top genes across comparisons (bar; 0=ALL or cap with --top-genes)
  3) Top pairs across comparisons (bar; 0=ALL or cap with --top-pairs)
  4) Oncoprint: genes × comparisons (presence; cell label shows ΔA/ΔB = median pos deltas)
  5) Position delta histograms per comparison (geneA and geneB)
  6) Gene fusion network across all comparisons
     - Node size ~ total gene occurrences across comparisons
     - Edge width ~ number of comparisons where the pair is concordant
     - Label de-overlap heuristic to reduce collisions

Inputs:
  The TSVs written by cross_dataset_concordance_v1_1.py, typically:
    - concordant_primary_vs_primary.tsv
    - concordant_fallback_vs_fallback.tsv
    - concordant_fallback148_vs_primary164.tsv
    - concordant_primary148_vs_fallback164.tsv

Run:
  python cross_concordance_viz.py \
    --inputs-dir /path/to/cross_concordance \
    --outdir /path/to/figs \
    --top-genes 0 \
    --top-pairs 0

Or pass explicit files:
  --file concordant_primary_vs_primary.tsv --file concordant_fallback_vs_fallback.tsv ...
"""

import argparse
import os
from collections import Counter, defaultdict

import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd
import networkx as nx

# --------------------------
# Utility
# --------------------------

def ensure_dir(path):
    os.makedirs(path, exist_ok=True)

def clean_label(s):
    """Shorten long comparison labels a bit for plots."""
    s = str(s)
    s = s.replace("concordant_", "").replace(".tsv", "")
    s = s.replace("primary", "P").replace("fallback", "FB")
    s = s.replace("vs", "vs")
    s = s.replace("148389", "148").replace("164677", "164")
    return s

def legend_outside(ax, loc="upper left"):
    ax.legend(loc=loc, bbox_to_anchor=(1.02, 1), borderaxespad=0., frameon=True)

# --------------------------
# Load
# --------------------------

EXPECTED_COLS = [
    "geneA","geneB","pair_key","bp_tolerance","dataset_A","dataset_B",
    "samples_in_A","samples_in_B","n_rows_A","n_rows_B",
    "coords_A_geneA","coords_A_geneB","coords_B_geneA","coords_B_geneB",
    "matched_coord_geneA","matched_coord_geneB",
    "pos_delta_geneA","pos_delta_geneB",
]

def load_one(path):
    df = pd.read_csv(path, sep="\t", dtype=str)
    # Ensure required columns exist (script v1_1 writes them, but be defensive)
    for c in EXPECTED_COLS:
        if c not in df.columns:
            df[c] = None
    # attach a 'comparison' label
    df["comparison"] = clean_label(os.path.basename(path))
    # coerce deltas to numeric for histograms
    for c in ["pos_delta_geneA","pos_delta_geneB"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df

def gather_inputs(inputs_dir=None, files=None):
    dfs = []
    if files:
        for f in files:
            if os.path.exists(f):
                df = load_one(f)
                if not df.empty:
                    dfs.append(df)
    if inputs_dir:
        for name in os.listdir(inputs_dir):
            if name.endswith(".tsv") and name.startswith("concordant_"):
                p = os.path.join(inputs_dir, name)
                df = load_one(p)
                if not df.empty:
                    dfs.append(df)
    if not dfs:
        raise SystemExit("No input TSVs found. Provide --inputs-dir or one or more --file.")
    return pd.concat(dfs, ignore_index=True)

# --------------------------
# Plots
# --------------------------

def save_fig(fig, png_path, pdf_pages):
    fig.tight_layout()
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    pdf_pages.savefig(fig)
    plt.close(fig)

def fig_counts_by_comparison(df, out_png, pdf_pages):
    counts = df.groupby("comparison")["pair_key"].nunique().reset_index(name="pairs")
    counts = counts.sort_values("pairs", ascending=False)

    fig = plt.figure(figsize=(max(6, 0.4*len(counts)), 4))
    ax = fig.add_subplot(111)
    x = np.arange(len(counts))
    ax.bar(x, counts["pairs"].tolist())
    ax.set_xticks(x)
    ax.set_xticklabels(counts["comparison"].tolist(), rotation=45, ha="right")
    ax.set_ylabel("Concordant pairs")
    ax.set_title("Concordant pair counts per comparison")
    ax.yaxis.set_major_locator(MaxNLocator(integer=True))
    save_fig(fig, out_png, pdf_pages)

def fig_top_genes(df, out_png, pdf_pages, top_n=0):
    # each row is a concordant pair; count genes across comparisons. Use pair-level uniqueness per comparison to prevent double counting within same comparison file.
    tmp = df[["comparison","pair_key","geneA","geneB"]].drop_duplicates()
    genes = []
    for _, r in tmp.iterrows():
        genes.append((r["comparison"], r["geneA"]))
        genes.append((r["comparison"], r["geneB"]))
    gdf = pd.DataFrame(genes, columns=["comparison","gene"]).drop_duplicates()

    # frequency across comparisons (total hits, not unique to sample here)
    freq = gdf["gene"].value_counts()
    if top_n and top_n > 0:
        freq = freq.head(top_n)
    freq = freq.reset_index()
    freq.columns = ["gene","count"]

    if freq.empty:
        fig = plt.figure(figsize=(5,3)); ax = fig.add_subplot(111)
        ax.text(0.5,0.5,"No genes to plot", ha="center", va="center"); ax.axis("off")
        return save_fig(fig, out_png, pdf_pages)

    fig = plt.figure(figsize=(6, max(3, 0.3*len(freq))))
    ax = fig.add_subplot(111)
    y = np.arange(len(freq))
    ax.barh(y, freq["count"].tolist())
    ax.set_yticks(y)
    ax.set_yticklabels(freq["gene"].tolist())
    ax.invert_yaxis()
    ax.set_xlabel("Occurrences across comparisons")
    ax.set_title(("Top " + str(top_n) if top_n and top_n>0 else "All") + " recurrent genes (cross-dataset)")
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    save_fig(fig, out_png, pdf_pages)

def fig_top_pairs(df, out_png, pdf_pages, top_n=0):
    tmp = df[["comparison","pair_key"]].drop_duplicates()
    counts = tmp["pair_key"].value_counts()
    if top_n and top_n > 0:
        counts = counts.head(top_n)
    counts = counts.reset_index()
    counts.columns = ["pair_key","count"]

    if counts.empty:
        fig = plt.figure(figsize=(5,3)); ax = fig.add_subplot(111)
        ax.text(0.5,0.5,"No pairs to plot", ha="center", va="center"); ax.axis("off")
        return save_fig(fig, out_png, pdf_pages)

    fig = plt.figure(figsize=(6, max(3, 0.3*len(counts))))
    ax = fig.add_subplot(111)
    y = np.arange(len(counts))
    ax.barh(y, counts["count"].tolist())
    ax.set_yticks(y)
    ax.set_yticklabels(counts["pair_key"].tolist())
    ax.invert_yaxis()
    ax.set_xlabel("Occurrences across comparisons")
    ax.set_title(("Top " + str(top_n) if top_n and top_n>0 else "All") + " recurrent fusion pairs (cross-dataset)")
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    save_fig(fig, out_png, pdf_pages)

def fig_oncoprint_genes_vs_comparisons(df, out_png, pdf_pages, top_k=0):
    # Choose genes by global prevalence across comparisons
    tmp = df[["comparison","pair_key","geneA","geneB"]].drop_duplicates()
    genes = []
    for _, r in tmp.iterrows():
        genes.append((r["comparison"], r["geneA"]))
        genes.append((r["comparison"], r["geneB"]))
    gdf = pd.DataFrame(genes, columns=["comparison","gene"]).drop_duplicates()

    gene_order = gdf["gene"].value_counts().index.tolist()
    if top_k and top_k > 0:
        gene_order = gene_order[:top_k]

    comps = sorted(df["comparison"].unique().tolist())
    if not gene_order or not comps:
        fig = plt.figure(figsize=(5,3)); ax = fig.add_subplot(111)
        ax.text(0.5,0.5,"No data for oncoprint", ha="center", va="center"); ax.axis("off")
        return save_fig(fig, out_png, pdf_pages)

    # presence + median delta labels per (gene, comparison)
    present = {(g,c): 0 for g in gene_order for c in comps}
    label = {(g,c): "" for g in gene_order for c in comps}

    # For each comparison + gene, compute median pos deltas across matched rows where the gene appears
    for c in comps:
        sub = df[df["comparison"] == c]
        # gather deltas by gene
        dA = defaultdict(list)
        dB = defaultdict(list)
        for _, r in sub.iterrows():
            gA, gB = r["geneA"], r["geneB"]
            da = r["pos_delta_geneA"]
            db = r["pos_delta_geneB"]
            # count presence for both genes for this comparison
            present[(gA, c)] = 1
            present[(gB, c)] = 1
            if not np.isnan(da):
                dA[gA].append(float(da))
            if not np.isnan(db):
                dB[gB].append(float(db))
        # build labels ΔA/ΔB (median, if available)
        for g in gene_order:
            if present[(g,c)] == 0:
                continue
            medA = int(np.median(dA[g])) if dA[g] else None
            medB = int(np.median(dB[g])) if dB[g] else None
            if medA is not None and medB is not None:
                label[(g,c)] = f"{medA}/{medB}"
            elif medA is not None:
                label[(g,c)] = f"{medA}/-"
            elif medB is not None:
                label[(g,c)] = f"-/{medB}"
            else:
                label[(g,c)] = ""

    # matrix 0/1
    mat = np.zeros((len(gene_order), len(comps)), dtype=int)
    for i,g in enumerate(gene_order):
        for j,c in enumerate(comps):
            mat[i,j] = present[(g,c)]

    # plot
    fig = plt.figure(figsize=(max(6, 0.5*len(comps)), max(4, 0.35*len(gene_order))))
    ax = fig.add_subplot(111)
    im = ax.imshow(mat, aspect="auto", interpolation="nearest", vmin=0, vmax=1)
    ax.set_xticks(range(len(comps))); ax.set_xticklabels(comps, rotation=45, ha="right")
    ax.set_yticks(range(len(gene_order))); ax.set_yticklabels(gene_order)
    ax.set_xlabel("Comparisons"); ax.set_ylabel("Genes")
    ax.set_title("Oncoprint: genes × comparisons (label = median ΔA/ΔB in bp)")

    # annotate labels
    for i,g in enumerate(gene_order):
        for j,c in enumerate(comps):
            if mat[i,j] == 1 and label[(g,c)]:
                ax.text(j, i, label[(g,c)], ha="center", va="center", fontsize=7)

    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label("Presence")
    cbar.set_ticks([0,1])
    cbar.set_ticklabels(["0","1"])
    save_fig(fig, out_png, pdf_pages)

def fig_pos_delta_hists(df, outdir, pdf_pages):
    # For each comparison, draw two histograms: pos_delta_geneA and pos_delta_geneB
    comps = sorted(df["comparison"].unique().tolist())
    for c in comps:
        sub = df[df["comparison"] == c]
        # geneA
        a_vals = sub["pos_delta_geneA"].dropna().astype(float).values
        fig = plt.figure(figsize=(5.5, 3.5))
        ax = fig.add_subplot(111)
        if len(a_vals) > 0:
            ax.hist(a_vals, bins=min(30, max(5, int(np.sqrt(len(a_vals))))))
        else:
            ax.text(0.5,0.5,"No deltas", ha="center", va="center")
        ax.set_title(f"Δ position (geneA) — {c}")
        ax.set_xlabel("Absolute delta (bp)"); ax.set_ylabel("Pairs")
        ax.yaxis.set_major_locator(MaxNLocator(integer=True))
        save_fig(fig, os.path.join(outdir, f"fig5a_pos_delta_hist_{c}.png"), pdf_pages)

        # geneB
        b_vals = sub["pos_delta_geneB"].dropna().astype(float).values
        fig = plt.figure(figsize=(5.5, 3.5))
        ax = fig.add_subplot(111)
        if len(b_vals) > 0:
            ax.hist(b_vals, bins=min(30, max(5, int(np.sqrt(len(b_vals))))))
        else:
            ax.text(0.5,0.5,"No deltas", ha="center", va="center")
        ax.set_title(f"Δ position (geneB) — {c}")
        ax.set_xlabel("Absolute delta (bp)"); ax.set_ylabel("Pairs")
        ax.yaxis.set_major_locator(MaxNLocator(integer=True))
        save_fig(fig, os.path.join(outdir, f"fig5b_pos_delta_hist_{c}.png"), pdf_pages)

def build_gene_network(df):
    """
    Build a network from all comparisons:
      - Nodes: genes; node weight = total occurrences across comparisons
      - Edges: pairs; edge weight = #comparisons where the pair is concordant
    """
    # node weights
    tmp = df[["comparison","pair_key","geneA","geneB"]].drop_duplicates()
    genes = []
    for _, r in tmp.iterrows():
        genes.append((r["comparison"], r["geneA"]))
        genes.append((r["comparison"], r["geneB"]))
    gdf = pd.DataFrame(genes, columns=["comparison","gene"]).drop_duplicates()
    node_weights = gdf["gene"].value_counts().to_dict()

    # edge weights = number of distinct comparisons per pair_key
    pair_comp = tmp.groupby("pair_key")["comparison"].nunique().to_dict()
    pair_to_genes = tmp.groupby("pair_key").apply(lambda x: (x.iloc[0]["geneA"], x.iloc[0]["geneB"])).to_dict()

    G = nx.Graph()
    for gene, w in node_weights.items():
        G.add_node(gene, weight=int(w))
    for pk, w in pair_comp.items():
        a, b = pair_to_genes[pk]
        if a == b:
            continue
        G.add_edge(a, b, weight=int(w))
    return G

def draw_gene_network(G, out_png, pdf_pages):
    n = G.number_of_nodes()
    m = G.number_of_edges()
    if n == 0 or m == 0:
        fig = plt.figure(figsize=(5,3)); ax = fig.add_subplot(111)
        ax.text(0.5,0.5,"No edges to draw", ha="center", va="center"); ax.axis("off")
        return save_fig(fig, out_png, pdf_pages)

    # Layout
    k = 1.0 / np.sqrt(max(n,1))
    pos = nx.spring_layout(G, k=k, iterations=300, seed=42)

    node_w = np.array([G.nodes[v].get("weight",1) for v in G.nodes()])
    if node_w.max() > 0:
        node_sizes = 300 + 1200 * (node_w - node_w.min()) / max(1, (node_w.max() - node_w.min()))
    else:
        node_sizes = np.full_like(node_w, 600, dtype=float)

    edge_w = np.array([G.edges[e].get("weight",1) for e in G.edges()])
    if edge_w.max() > 0:
        edge_widths = 0.5 + 5.5 * (edge_w - edge_w.min()) / max(1, (edge_w.max() - edge_w.min()))
    else:
        edge_widths = np.full_like(edge_w, 1.5, dtype=float)

    W = int(min(max(8, n * 0.22), 24))
    H = int(min(max(6, n * 0.18), 20))
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_subplot(111)
    ax.set_title("Cross-dataset gene fusion network\n(node size = gene occurrences; edge width = #comparisons)")

    nx.draw_networkx_edges(G, pos, ax=ax, width=edge_widths)
    nx.draw_networkx_nodes(G, pos, ax=ax, node_size=node_sizes)

    # label de-overlap
    labels = {v: v for v in G.nodes()}
    label_pos = pos.copy()
    coords = np.array([label_pos[v] for v in G.nodes()])
    names = list(G.nodes())
    thresh = 0.02
    for _ in range(5):
        moved = False
        for i in range(len(names)):
            for j in range(i+1, len(names)):
                xi, yi = coords[i]; xj, yj = coords[j]
                dx, dy = xj - xi, yj - yi
                dist = np.hypot(dx, dy)
                if dist < thresh:
                    if dist == 0:
                        dx, dy = 1e-3, 0
                    ux, uy = dx/dist, dy/dist
                    shift = (thresh - dist)/2.0
                    coords[i] = (xi - ux*shift, yi - uy*shift)
                    coords[j] = (xj + ux*shift, yj + uy*shift)
                    moved = True
        if not moved:
            break
    for i, v in enumerate(names):
        label_pos[v] = tuple(coords[i])

    nx.draw_networkx_labels(G, label_pos, labels=labels, font_size=8,
                            bbox=dict(facecolor="white", alpha=0.6, edgecolor="none", pad=0.2))
    ax.set_axis_off()
    plt.tight_layout()
    save_fig(fig, out_png, pdf_pages)

# --------------------------
# Main
# --------------------------

def main():
    ap = argparse.ArgumentParser(description="Visualizations for cross-dataset concordance outputs")
    ap.add_argument("--inputs-dir", help="Directory containing concordant_*.tsv files")
    ap.add_argument("--file", action="append", help="Explicit TSV path (can pass multiple)")
    ap.add_argument("--outdir", required=True, help="Where to write figures")
    ap.add_argument("--top-genes", type=int, default=0, help="Top N genes (0=ALL)")
    ap.add_argument("--top-pairs", type=int, default=0, help="Top N pairs (0=ALL)")
    args = ap.parse_args()

    ensure_dir(args.outdir)
    df = gather_inputs(inputs_dir=args.inputs_dir, files=args.file)

    pdf_path = os.path.join(args.outdir, "cross_concordance_all_pages.pdf")
    with PdfPages(pdf_path) as pdf:
        fig_counts_by_comparison(
            df, os.path.join(args.outdir, "fig1_counts_by_comparison.png"), pdf
        )
        fig_top_genes(
            df, os.path.join(args.outdir, "fig2_top_genes.png"), pdf, top_n=args.top_genes
        )
        fig_top_pairs(
            df, os.path.join(args.outdir, "fig3_top_pairs.png"), pdf, top_n=args.top_pairs
        )
        fig_oncoprint_genes_vs_comparisons(
            df, os.path.join(args.outdir, "fig4_oncoprint_genes_vs_comparisons.png"), pdf,
            top_k=args.top_genes
        )
        fig_pos_delta_hists(
            df, args.outdir, pdf
        )
        G = build_gene_network(df)
        draw_gene_network(
            G, os.path.join(args.outdir, "fig6_gene_network.png"), pdf
        )

    print(f"Wrote figures to: {args.outdir}")
    print(f"Multi-page PDF: {pdf_path}")

if __name__ == "__main__":
    main()
