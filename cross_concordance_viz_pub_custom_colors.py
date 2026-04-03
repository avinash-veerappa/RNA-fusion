#!/usr/bin/env python3
import argparse, os, re
from collections import defaultdict
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.ticker import MaxNLocator
import networkx as nx
from matplotlib.colors import ListedColormap
import matplotlib.gridspec as gridspec

# -------- Global style for publication --------
matplotlib.rcParams.update({
    "pdf.fonttype": 42,          # editable text in Illustrator
    "ps.fonttype": 42,
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 9,
    "figure.dpi": 150,
})

PNG_DPI = 600

# -------- Fixed group order + colors (consistent across all figures) --------
GROUP_ORDER = [
    "WNT", "SHH", "Group3", "Group4",
    "Normal pediatric", "Normal adult",
    "UNKNOWN", "Unlabeled"
]
GROUP_COLORS = {
    "WNT":             "blue",
    "SHH":             "red",
    "Group3":          "orange",
    "Group4":          "limegreen",      # or "green" or "#00CD00"
    "Normal pediatric":"lightgray",
    "Normal adult":    "#4D4D4D",        # gray30 equivalent (30% gray)
    "UNKNOWN":         "#7f7f7f",
    "Unlabeled":       "#c7c7c7",
}

# -------- Hard-coded cohort maps (you can edit these below as needed) --------
HARDCODE_164 = {
    "HX-3":"Group4","HX-2":"Group3","HX5":"SHH","HX9":"Group4","HX25":"SHH",
    "BT18":"Group4","BT19":"Group4","BT20":"SHH","BT21":"Group4","BT21N":"Normal pediatric",
    "BT24":"Group3","BT25N":"Normal pediatric","BT25":"SHH","BT41N":"Normal pediatric",
    "BT48":"Group4","BT52":"Group4","HX59":"Group3","HX60":"SHH","BT64":"Group4",
    "HX65":"Group4","HX69":"Group3","HX71":"SHH","BT81":"Group3","BT82":"WNT",
    "BT83":"SHH","BT84":"SHH","BT85":"SHH","BT86":"SHH","BT87":"Group3","BT88":"SHH",
    "BT89N":"Normal pediatric","BT90":"WNT","BT201":"Group4","BT202":"Group3",
    "BT204":"SHH","BT205":"Group3","BT206":"Group3","BT207":"Group4","BT250":"Group4",
    "BT253":"SHH","BT254":"SHH","BT255":"Group4","BT256":"Group3","BT257":"Group4",
    "BT265":"Group4","BT277":"SHH","BT280":"Group4","BT282":"WNT","BT283":"SHH",
    "BT284":"Group4","BT285":"Group4","BT287":"Group3","BT289":"SHH","BT290":"Group3",
    "BT292":"Group4","BT293":"SHH","BT294":"Group3","BT295":"Group3","BT296":"WNT",
    "BT298":"Group3","BT299":"SHH","BT300":"WNT","BT303":"WNT"
}
HARDCODE_148 = {
    "NC1":"Normal pediatric","NC13":"Normal pediatric","NC14":"Normal adult","NC15":"Normal pediatric",
    "NC16":"Normal pediatric","NC18":"Normal pediatric","NC20":"Normal pediatric","NC21":"Normal pediatric",
    "NC23":"Normal pediatric","NC24":"Normal pediatric","NC25":"Normal pediatric","NC4":"Normal adult",
    "NC5":"Normal adult","NC6":"Normal adult","Q11":"Group3","Q15":"Group3","Q18":"Group3","Q2":"Group4",
    "Q21":"SHH","Q22":"SHH","Q23":"Group4","Q24":"Group3","Q25":"Group4","Q26":"Group4","Q27":"SHH",
    "Q29":"Group3","Q3":"Group4","Q30":"Group4","Q31":"Group4","Q32":"Group3","Q33":"Group4","Q34":"Group3",
    "Q4":"Group4","Q5":"SHH","Q6":"Group4","Q7":"SHH","Q8":"Group4","Q37":"SHH","Q38":"Group4","Q49":"UNKNOWN"
}

# -------- Utilities --------
def ensure_dir(p): os.makedirs(p, exist_ok=True)

def sample_norm(s: str) -> str:
    """Normalize sample IDs so mapping is robust."""
    if s is None: return ""
    s = str(s).strip()
    s = re.sub(r"\.bam$", "", s, flags=re.IGNORECASE)
    s = re.sub(r"\s+", "", s)    # remove interior spaces
    return s

def map_samples_to_groups(samples, cohort_map):
    out = []
    for s in samples:
        sc = sample_norm(s)
        if not sc: continue
        out.append((sc, cohort_map.get(sc, "Unlabeled")))
    return out

def legend_outside(ax, title=None, loc="center left", anchor=(1.02, 0.5), ncol=1):
    leg = ax.legend(loc=loc, bbox_to_anchor=anchor, frameon=True, title=title, ncol=ncol)
    if leg and leg.get_title():
        leg.get_title().set_fontsize(9)
    return leg

def save_fig_both(fig, png_path, pdf_pages):
    # no tight_layout here; we rely on constrained_layout at figure creation
    fig.savefig(png_path, dpi=PNG_DPI)
    pdf_pages.savefig(fig)
    plt.close(fig)

def clean_label(s):
    s = str(s).replace(".tsv","")
    s = s.replace("concordant_","").replace("enriched_","")
    s = s.replace("primary","P").replace("fallback","FB")
    s = s.replace("148389","148").replace("164677","164")
    return s

EXPECTED_COLS = [
    "geneA","geneB","pair_key","bp_tolerance","dataset_A","dataset_B",
    "samples_in_A","samples_in_B","n_rows_A","n_rows_B",
    "coords_A_geneA","coords_A_geneB","coords_B_geneA","coords_B_geneB",
    "matched_coord_geneA","matched_coord_geneB",
    "pos_delta_geneA","pos_delta_geneB",
]

def load_one(path):
    df = pd.read_csv(path, sep="\t", dtype=str)
    for c in EXPECTED_COLS:
        if c not in df.columns: df[c] = None
    for c in ["pos_delta_geneA","pos_delta_geneB"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["comparison"] = clean_label(os.path.basename(path))
    return df

def gather_inputs(inputs_dir=None, files=None):
    paths = []
    if files:
        for f in files:
            if os.path.exists(f): paths.append(f)
    if inputs_dir:
        for name in os.listdir(inputs_dir):
            if name.endswith(".tsv") and (name.startswith("concordant_") or name.startswith("enriched_")):
                paths.append(os.path.join(inputs_dir, name))
    if not paths:
        raise SystemExit("No input TSVs found. Provide --inputs-dir or one or more --file.")

    # prefer enriched_* if both exist for same label
    chosen = {}
    for p in sorted(paths):
        lbl = clean_label(os.path.basename(p))
        pref = 1 if os.path.basename(p).startswith("enriched_") else 0
        if lbl not in chosen or pref > chosen[lbl][0]:
            chosen[lbl] = (pref, p)
    print("[info] Using these inputs:")
    for _, p in sorted(chosen.values()): print("  -", p)
    dfs = [load_one(p) for _,p in chosen.values()]
    return pd.concat(dfs, ignore_index=True)

def parse_sample_list(cell):
    if cell is None or (isinstance(cell,float) and np.isnan(cell)): return []
    s = str(cell).strip()
    if s == "": return []
    return [sample_norm(tok) for tok in s.split(",") if tok.strip() != ""]

# -------- Decide cohort map per side from dataset labels in TSV --------
def pick_map_for_label(ds_label: str):
    # If label contains 148 -> GSE148389 map; if 164 -> GSE164677 map.
    # Fallback: if ambiguous, default to 164 for side B and 148 for side A is NOT safe,
    # so we simply return both and let caller choose. For here we pick by substring.
    if ds_label and "148" in ds_label:
        return HARDCODE_148
    if ds_label and "164" in ds_label:
        return HARDCODE_164
    # Unknown: return union with 148 taking precedence for duplicates
    mixed = dict(HARDCODE_164)
    mixed.update(HARDCODE_148)
    return mixed

# -------- Figures --------
def fig_counts_by_comparison(df, out_png, pdf):
    counts = (df.groupby("comparison")["pair_key"]
                .nunique().reset_index(name="pairs")
                .sort_values("pairs", ascending=False))
    W = max(6, 0.35*len(counts))
    fig = plt.figure(figsize=(W, 4)); ax = fig.add_subplot(111)
    x = np.arange(len(counts))
    ax.bar(x, counts["pairs"].to_list())
    ax.set_xticks(x); ax.set_xticklabels(counts["comparison"].to_list(), rotation=45, ha="right")
    ax.set_ylabel("Concordant pairs"); ax.set_title("Concordant pair counts per comparison")
    ax.yaxis.set_major_locator(MaxNLocator(integer=True))
    save_fig_both(fig, out_png, pdf)

def fig_top_genes(df, out_png, pdf, top_n=0):
    tmp = df[["comparison","pair_key","geneA","geneB"]].drop_duplicates()
    gser = pd.Series(pd.concat([tmp["geneA"], tmp["geneB"]]), dtype="string")
    freq = gser.value_counts(dropna=False)
    if top_n and top_n>0: freq = freq.head(top_n)
    counts = freq.reset_index(); counts.columns = ["gene","freq"]
    if counts.empty:
        fig = plt.figure(figsize=(5,3)); ax=fig.add_subplot(111)
        ax.text(0.5,0.5,"No genes to plot", ha="center", va="center"); ax.axis("off")
        return save_fig_both(fig, out_png, pdf)
    W = 6; H = max(3, 0.28*len(counts))
    fig = plt.figure(figsize=(W, H)); ax = fig.add_subplot(111)
    y = np.arange(len(counts))
    ax.barh(y, counts["freq"].to_list())
    ax.set_yticks(y); ax.set_yticklabels(counts["gene"].astype(str).to_list()); ax.invert_yaxis()
    ax.set_xlabel("Occurrences across comparisons")
    ax.set_title(("Top "+str(top_n) if top_n and top_n>0 else "All")+" recurrent genes (cross-dataset)")
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    save_fig_both(fig, out_png, pdf)

def fig_top_pairs(df, out_png, pdf, top_n=0):
    tmp = df[["comparison","pair_key"]].drop_duplicates()
    freq = tmp["pair_key"].value_counts(dropna=False)
    if top_n and top_n>0: freq = freq.head(top_n)
    counts = freq.reset_index(); counts.columns = ["pair_key","freq"]
    if counts.empty:
        fig = plt.figure(figsize=(5,3)); ax=fig.add_subplot(111)
        ax.text(0.5,0.5,"No pairs to plot", ha="center", va="center"); ax.axis("off")
        return save_fig_both(fig, out_png, pdf)
    W = 6; H = max(3, 0.28*len(counts))
    fig = plt.figure(figsize=(W, H)); ax = fig.add_subplot(111)
    y = np.arange(len(counts))
    ax.barh(y, counts["freq"].to_list())
    ax.set_yticks(y); ax.set_yticklabels(counts["pair_key"].astype(str).to_list()); ax.invert_yaxis()
    ax.set_xlabel("Occurrences across comparisons")
    ax.set_title(("Top "+str(top_n) if top_n and top_n>0 else "All")+" recurrent fusion pairs (cross-dataset)")
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    save_fig_both(fig, out_png, pdf)

def fig_oncoprint_genes_vs_comparisons(df, out_png, pdf, top_k=0):
    tmp = df[["comparison","pair_key","geneA","geneB"]].drop_duplicates()
    genes = pd.Series(pd.concat([tmp["geneA"], tmp["geneB"]])).value_counts().index.tolist()
    if top_k and top_k>0: genes = genes[:top_k]
    comps = sorted(df["comparison"].unique().tolist())
    if not genes or not comps:
        fig = plt.figure(figsize=(5,3)); ax=fig.add_subplot(111)
        ax.text(0.5,0.5,"No data for oncoprint",ha="center",va="center"); ax.axis("off")
        return save_fig_both(fig, out_png, pdf)
    present = {(g,c):0 for g in genes for c in comps}
    for c in comps:
        sub = df[df["comparison"]==c]
        for _,r in sub.iterrows():
            present[(r["geneA"],c)] = 1
            present[(r["geneB"],c)] = 1
    mat = np.zeros((len(genes), len(comps)), dtype=int)
    for i,g in enumerate(genes):
        for j,c in enumerate(comps): mat[i,j]=present[(g,c)]
    W = max(6, 0.45*len(comps)); H = max(4, 0.32*len(genes))
    fig = plt.figure(figsize=(W,H)); ax = fig.add_subplot(111)
    im = ax.imshow(mat, aspect="auto", interpolation="nearest", vmin=0, vmax=1)
    ax.set_xticks(range(len(comps))); ax.set_xticklabels(comps, rotation=45, ha="right")
    ax.set_yticks(range(len(genes))); ax.set_yticklabels(genes)
    ax.set_xlabel("Comparisons"); ax.set_ylabel("Genes")
    ax.set_title("Oncoprint: genes × comparisons (presence)")
    cbar = fig.colorbar(im, ax=ax); cbar.set_label("Presence"); cbar.set_ticks([0,1]); cbar.set_ticklabels(["0","1"])
    save_fig_both(fig, out_png, pdf)

def fig_pos_delta_hists(df, outdir, pdf):
    comps = sorted(df["comparison"].unique().tolist())
    for c in comps:
        sub = df[df["comparison"]==c]
        for col, tag in [("pos_delta_geneA","a"), ("pos_delta_geneB","b")]:
            vals = sub[col].dropna().astype(float).values
            fig = plt.figure(figsize=(5.8,3.6)); ax=fig.add_subplot(111)
            if len(vals)>0:
                bins = min(30, max(5, int(np.sqrt(len(vals)))))
                ax.hist(vals, bins=bins)
            else:
                ax.text(0.5,0.5,"No deltas", ha="center", va="center")
            ax.set_title(f"Δ position ({'geneA' if tag=='a' else 'geneB'}) — {c}")
            ax.set_xlabel("Absolute delta (bp)"); ax.set_ylabel("Pairs")
            ax.yaxis.set_major_locator(MaxNLocator(integer=True))
            save_fig_both(fig, os.path.join(outdir, f"fig5{tag}_pos_delta_hist_{c}.png"), pdf)

# --- Network helpers with non-overlapping labels (simple repel) ---
def build_gene_network(df):
    tmp = df[["comparison","pair_key","geneA","geneB"]].drop_duplicates()
    if tmp.empty: return nx.Graph()
    # node weight: occurrences across comparisons
    node_weights = pd.Series(pd.concat([tmp["geneA"], tmp["geneB"]])).value_counts().to_dict()
    # first (geneA, geneB) per pair_key (no deprecated groupby.apply)
    first_rows = (tmp.sort_values(["pair_key"])
                    .drop_duplicates(subset=["pair_key"], keep="first"))
    pair_to_genes = dict(zip(first_rows["pair_key"], zip(first_rows["geneA"], first_rows["geneB"])))
    pair_comp = tmp.groupby("pair_key")["comparison"].nunique().to_dict()
    G = nx.Graph()
    for gene,w in node_weights.items(): G.add_node(gene, weight=int(w))
    for pk,w in pair_comp.items():
        a,b = pair_to_genes[pk]
        if a==b: continue
        G.add_edge(a,b, weight=int(w))
    return G

def draw_gene_network(G, out_png, pdf):
    n,m = G.number_of_nodes(), G.number_of_edges()
    if n==0 or m==0:
        fig = plt.figure(figsize=(5,3)); ax=fig.add_subplot(111)
        ax.text(0.5,0.5,"No edges to draw",ha="center",va="center"); ax.axis("off")
        return save_fig_both(fig, out_png, pdf)

    k = 1.0/np.sqrt(max(n,1))
    pos = nx.spring_layout(G, k=k, iterations=400, seed=42)
    node_w = np.array([G.nodes[v].get("weight",1) for v in G.nodes()])
    node_sizes = 300 + 1200*(node_w-node_w.min())/max(1,(node_w.max()-node_w.min())) if node_w.max()>0 else np.full_like(node_w,600,dtype=float)
    edge_w = np.array([G.edges[e].get("weight",1) for e in G.edges()])
    edge_widths = 0.6 + 5.0*(edge_w-edge_w.min())/max(1,(edge_w.max()-edge_w.min())) if edge_w.max()>0 else np.full_like(edge_w,1.5,dtype=float)
    W = int(min(max(8, n*0.22), 24)); H = int(min(max(6, n*0.18), 20))
    fig = plt.figure(figsize=(W,H)); ax=fig.add_subplot(111)
    ax.set_title("Cross-dataset gene fusion network\n(node size = gene occurrences; edge width = #comparisons)")

    nx.draw_networkx_edges(G, pos, ax=ax, width=edge_widths)
    nx.draw_networkx_nodes(G, pos, ax=ax, node_size=node_sizes)

    # simple repel for labels
    labels = {v:v for v in G.nodes()}
    label_pos = pos.copy()
    coords = np.array([label_pos[v] for v in G.nodes()]); names = list(G.nodes()); thresh=0.02
    for _ in range(6):
        moved=False
        for i in range(len(names)):
            for j in range(i+1,len(names)):
                xi,yi = coords[i]; xj,yj = coords[j]
                dx,dy = xj-xi, yj-yi; dist=np.hypot(dx,dy)
                if dist < thresh:
                    if dist==0: dx,dy=1e-3,0
                    ux,uy = dx/dist, dy/dist; shift=(thresh-dist)/2.0
                    coords[i]=(xi-ux*shift, yi-uy*shift); coords[j]=(xj+ux*shift, yj+uy*shift); moved=True
        if not moved: break
    for i,v in enumerate(names): label_pos[v]=tuple(coords[i])

    nx.draw_networkx_labels(
        G, label_pos, labels=labels, font_size=8,
        bbox=dict(facecolor="white", alpha=0.7, edgecolor="none", pad=0.2)
    )
    ax.set_axis_off()
    save_fig_both(fig, out_png, pdf)

# -------- Group-aware per-side figures --------
def fig_groups_bar_per_side(df_sub, out_png, pdf, side_tag, cohort_map, title_prefix):
    counts = defaultdict(int)
    for _,r in df_sub.iterrows():
        samples = parse_sample_list(r[f"samples_in_{side_tag}"])
        for s, g in map_samples_to_groups(samples, cohort_map):
            counts[g] += 1
    # order bars by fixed GROUP_ORDER, keep only present groups
    labels = [g for g in GROUP_ORDER if g in counts]
    vals = [counts[g] for g in labels]
    if not labels:
        fig = plt.figure(figsize=(5,3)); ax=fig.add_subplot(111)
        ax.text(0.5,0.5,"No samples/groups", ha="center", va="center"); ax.axis("off")
        return save_fig_both(fig, out_png, pdf)

    W = max(7, 0.45*len(labels))
    fig = plt.figure(figsize=(W, 4)); ax = fig.add_subplot(111)
    x = np.arange(len(labels))
    bars = ax.bar(x, vals, color=[GROUP_COLORS[g] for g in labels])
    ax.set_xticks(x); ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_ylabel("Concordant pairs (sum over samples)")
    ax.set_title(f"{title_prefix}: group contribution ({'dataset_A' if side_tag=='A' else 'dataset_B'})")
    ax.yaxis.set_major_locator(MaxNLocator(integer=True))
    # add values on top (optional; comment out if you prefer)
    for bx, v in zip(bars, vals):
        ax.text(bx.get_x()+bx.get_width()/2, v, str(v), ha="center", va="bottom", fontsize=8)
    save_fig_both(fig, out_png, pdf)

def fig_oncoprint_samples_per_side(df_sub, out_png, pdf, side_tag, cohort_map, title_prefix):
    # ----- gather samples ordered by fixed group order -----
    all_samples = set()
    for _, r in df_sub.iterrows():
        all_samples.update(parse_sample_list(r[f"samples_in_{side_tag}"]))
    if not all_samples:
        fig = plt.figure(figsize=(5, 3), constrained_layout=True)
        ax = fig.add_subplot(111); ax.text(0.5, 0.5, "No data", ha="center", va="center"); ax.axis("off")
        return save_fig_both(fig, out_png, pdf)

    by_group = {g: [] for g in GROUP_ORDER}
    for s, g in map_samples_to_groups(sorted(all_samples), cohort_map):
        by_group.setdefault(g, []).append(s)

    ordered_samples, ordered_groups_for_samples = [], []
    for g in GROUP_ORDER:
        block = sorted(by_group.get(g, []))
        ordered_samples.extend(block)
        ordered_groups_for_samples.extend([g]*len(block))
    if not ordered_samples:
        fig = plt.figure(figsize=(5, 3), constrained_layout=True)
        ax = fig.add_subplot(111); ax.text(0.5, 0.5, "No samples after grouping", ha="center", va="center"); ax.axis("off")
        return save_fig_both(fig, out_png, pdf)
    SIDX = {s:j for j,s in enumerate(ordered_samples)}

    # ----- rows = fusion pairs; presence matrix P x S -----
    first_rows = (df_sub.sort_values(["pair_key"]).drop_duplicates("pair_key", keep="first"))
    pairs = first_rows["pair_key"].tolist()
    pair_labels = [f"{(r['geneA'] if pd.notna(r['geneA']) else '')}–{(r['geneB'] if pd.notna(r['geneB']) else '')}"
                   for _, r in first_rows.iterrows()]
    if not pairs:
        fig = plt.figure(figsize=(5, 3), constrained_layout=True)
        ax = fig.add_subplot(111); ax.text(0.5, 0.5, "No fusion pairs", ha="center", va="center"); ax.axis("off")
        return save_fig_both(fig, out_png, pdf)

    P, S = len(pairs), len(ordered_samples)
    mat = np.zeros((P, S), dtype=int)
    row_index = {pk:i for i,pk in enumerate(pairs)}
    for _, r in df_sub[["pair_key", f"samples_in_{side_tag}"]].drop_duplicates().iterrows():
        i = row_index.get(r["pair_key"]); 
        if i is None: continue
        for s in parse_sample_list(r[f"samples_in_{side_tag}"]):
            j = SIDX.get(s); 
            if j is not None: mat[i,j] = 1

    # ----- layout: heatmap + bottom legend -----
    W = max(9, 0.22*S); H = max(5.2, 0.34*P)
    fig = plt.figure(figsize=(W, H), constrained_layout=True)
    gs  = gridspec.GridSpec(nrows=2, ncols=1, height_ratios=[1.0, 0.18], figure=fig)

    ax     = fig.add_subplot(gs[0, 0])   # main heatmap
    ax_leg = fig.add_subplot(gs[1, 0])   # legend row

    # Heatmap
    cmap_binary = ListedColormap(['white', 'black'])  # 0=white, 1=black
    im = ax.imshow(mat, aspect="auto", interpolation="nearest", vmin=0, vmax=1, cmap=cmap_binary)
    ax.set_xlim(-0.5, S-0.5)  # explicit, so columns are centered on 0..S-1
    ax.margins(x=0)           # no extra padding
    ax.set_xticks(range(S)); ax.set_xticklabels(ordered_samples, rotation=90)
    ax.set_yticks(range(P)); ax.set_yticklabels(pair_labels)
    ax.set_xlabel("Samples (grouped)"); ax.set_ylabel("Fusion pairs")
    ax.set_title(f"{title_prefix}: oncoprint by samples "
                 f"({'dataset_A' if side_tag=='A' else 'dataset_B'})")

    # Colorbar on the right
    cbar = fig.colorbar(im, ax=ax, pad=0.02, ticks=[0, 1])
    cbar.set_label("Presence")
    cbar.set_ticklabels(["Absent", "Present"])

    # ----- TOP GROUP STRIP (aligned with columns) -----
    # Draw as an inset of *the heatmap axis*, so left/right edges match exactly.
    group_idx = np.array([GROUP_ORDER.index(g) if g in GROUP_ORDER else GROUP_ORDER.index("Unlabeled")
                          for g in ordered_groups_for_samples])[None, :]
    cmap = ListedColormap([GROUP_COLORS[g] for g in GROUP_ORDER])

    strip = ax.inset_axes([0, 1.02, 1, 0.07], zorder=3)  # outside the top of ax, same width as heatmap
    strip.imshow(group_idx, aspect="auto", cmap=cmap, interpolation="nearest",
                 vmin=0, vmax=len(GROUP_ORDER)-1,
                 extent=(-0.5, S-0.5, 0, 1))
    strip.set_xlim(-0.5, S-0.5); strip.set_ylim(0,1)
    strip.axis("off")
    # thin separator line
    ax.axhline(y=P-0.5, color="black", linewidth=0.6, clip_on=False)

    # ----- Legend in its own bottom row -----
    handles = [plt.Rectangle((0,0),1,1, color=GROUP_COLORS[g]) for g in GROUP_ORDER
               if g in set(ordered_groups_for_samples)]
    labels  = [g for g in GROUP_ORDER if g in set(ordered_groups_for_samples)]
    ax_leg.axis("off")
    if handles:
        ax_leg.legend(handles, labels, title="Groups",
                      loc="center", ncol=min(6, len(handles)), frameon=True)

    return save_fig_both(fig, out_png, pdf)

# -------- Main --------
def main():
    ap = argparse.ArgumentParser(description="Publication-quality cross-dataset concordance visualizations with hard-coded cohort mappings.")
    ap.add_argument("--inputs-dir", help="Dir with enriched_*.tsv and/or concordant_*.tsv")
    ap.add_argument("--file", action="append", help="Explicit TSV path (repeatable)")
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--top-genes", type=int, default=0)
    ap.add_argument("--top-pairs", type=int, default=0)
    # Optional overrides for maps (TSV/CSV/Excel). If omitted, hard-coded maps are used.
    ap.add_argument("--map148", help="Optional: sample<tab>group for GSE148389 (TSV/CSV/XLSX)")
    ap.add_argument("--map164", help="Optional: sample<tab>group for GSE164677 (TSV/CSV/XLSX)")
    args = ap.parse_args()

    ensure_dir(args.outdir)
    df = gather_inputs(inputs_dir=args.inputs_dir, files=args.file)

    # Optionally load external maps (TSV/CSV/Excel) to override hard-coded ones
    def read_group_map_optional(path, hardcoded):
        if not path: return dict(hardcoded)
        # detect excel by signature or extension
        is_xlsx = str(path).lower().endswith((".xlsx",".xls"))
        is_zip = False
        try:
            with open(path, "rb") as fh:
                is_zip = fh.read(4).startswith(b"PK")
        except Exception:
            pass
        try:
            if is_xlsx or is_zip:
                import openpyxl  # ensure available
                mdf = pd.read_excel(path, engine="openpyxl")
            else:
                mdf = None
                tried = []
                for enc in ("utf-8", "utf-8-sig", "latin-1", "cp1252"):
                    try:
                        mdf = pd.read_csv(path, sep=None, engine="python", encoding=enc, dtype=str)
                        break
                    except Exception as e:
                        tried.append(f"{enc}: {e}")
                if mdf is None:
                    raise RuntimeError("Delimited read failed. Tried: " + "; ".join(tried))
            mdf.columns = [str(c).strip().lower().replace("\ufeff","") for c in mdf.columns]
            if {"sample","group"}.issubset(mdf.columns):
                pairs = mdf[["sample","group"]].values.tolist()
            else:
                pairs = mdf.iloc[:, :2].values.tolist()
            out = {}
            for s,g in pairs:
                sc = sample_norm(s)
                if not sc: continue
                gc = "Unlabeled" if pd.isna(g) else str(g).strip()
                out[sc] = gc
            return out if out else dict(hardcoded)
        except Exception as e:
            print(f"[warn] Could not load {path}: {e}. Using hard-coded mapping.")
            return dict(hardcoded)

    map148 = read_group_map_optional(args.map148, HARDCODE_148)
    map164 = read_group_map_optional(args.map164, HARDCODE_164)

    pdf_path = os.path.join(args.outdir, "cross_concordance_all_pages.pdf")
    with PdfPages(pdf_path) as pdf:
        # global figures
        fig_counts_by_comparison(df, os.path.join(args.outdir,"fig1_counts_by_comparison.png"), pdf)
        fig_top_genes(df, os.path.join(args.outdir,"fig2_top_genes.png"), pdf, top_n=args.top_genes)
        fig_top_pairs(df, os.path.join(args.outdir,"fig3_top_pairs.png"), pdf, top_n=args.top_pairs)
        fig_oncoprint_genes_vs_comparisons(df, os.path.join(args.outdir,"fig4_oncoprint_genes_vs_comparisons.png"), pdf)
        fig_pos_delta_hists(df, args.outdir, pdf)

        G = build_gene_network(df)
        draw_gene_network(G, os.path.join(args.outdir,"fig6_gene_network.png"), pdf)

        # per-comparison group bars + per-side sample oncoprints
        comps = sorted(df["comparison"].unique().tolist())
        for c in comps:
            sub = df[df["comparison"]==c]
            dsA = sub["dataset_A"].dropna().iloc[0] if not sub["dataset_A"].dropna().empty else ""
            dsB = sub["dataset_B"].dropna().iloc[0] if not sub["dataset_B"].dropna().empty else ""
            gmapA = map148 if "148" in dsA else (map164 if "164" in dsA else map164)
            gmapB = map148 if "148" in dsB else (map164 if "164" in dsB else map164)

            fig_groups_bar_per_side(sub, os.path.join(args.outdir, f"fig7_groups_A_{c}.png"), pdf, "A", gmapA, f"{c}")
            fig_groups_bar_per_side(sub, os.path.join(args.outdir, f"fig8_groups_B_{c}.png"), pdf, "B", gmapB, f"{c}")

            fig_oncoprint_samples_per_side(sub, os.path.join(args.outdir, f"fig9_oncoprint_samples_A_{c}.png"), pdf, "A", gmapA, f"{c}")
            fig_oncoprint_samples_per_side(sub, os.path.join(args.outdir, f"fig10_oncoprint_samples_B_{c}.png"), pdf, "B", gmapB, f"{c}")

    print(f"Wrote figures to: {args.outdir}")
    print(f"Multi-page PDF: {pdf_path}")
    print("Done.")

if __name__ == "__main__":
    main()



#python cross_concordance_viz_pub_custom_colors.py \
#  --inputs-dir /work/avinash/aveerappa/fusion/reference_genome/Fusion_Gene_Analysis/cross_enriched \
#  --outdir      /work/avinash/aveerappa/fusion/reference_genome/Fusion_Gene_Analysis/cross_concordance_figs_pub \
#  --top-genes 0 --top-pairs 0

