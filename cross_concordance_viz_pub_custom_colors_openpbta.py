#!/usr/bin/env python3
import argparse, os, re, sys, csv
from collections import defaultdict, Counter
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.ticker import MaxNLocator
import networkx as nx
from matplotlib.colors import ListedColormap
import matplotlib.gridspec as gridspec
from typing import Optional

# -------- Global style for publication --------
matplotlib.rcParams.update({
    "pdf.fonttype": 42,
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

# -------- Fixed group order + colors (MB-specific used in original figs) --------
GROUP_ORDER = [
    "WNT", "SHH", "Group3", "Group4",
    "Normal pediatric", "Normal adult",
    "UNKNOWN", "Unlabeled"
]
GROUP_COLORS = {
    "WNT":             "blue",
    "SHH":             "red",
    "Group3":          "orange",
    "Group4":          "limegreen",
    "Normal pediatric":"lightgray",
    "Normal adult":    "#4D4D4D",
    "UNKNOWN":         "#7f7f7f",
    "Unlabeled":       "#c7c7c7",
}

# -------- Hard-coded cohort maps for GSE cohorts (unchanged) --------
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

# -------- OpenPBTA fusion gene table (hard-coded, labels kept intact) --------
# Columns: cancer_group, gene, fusion_count
OPENPBTA_ROWS = [
    ("Diffuse Fibrillary Astrocytoma","NTRK2",1),
    ("Diffuse Midline Glioma","ATRX",1),
    ("Diffuse Midline Glioma","MET",1),
    ("Diffuse Midline Glioma","NF1",1),
    ("Diffuse Midline Glioma","PDGFRA",1),
    ("Diffuse Midline Glioma","BRAF",1),
    ("Diffuse Midline Glioma","DDR2",2),
    ("Diffuse Midline Glioma","EGFR",1),
    ("Diffuse Midline Glioma","FYN",1),
    ("Diffuse Midline Glioma","IGF1R",1),
    ("Diffuse Midline Glioma","PDGFC",2),
    ("Diffuse Midline Glioma","CIC",1),
    ("Diffuse Midline Glioma","KIT",1),
    ("Diffuse Midline Glioma","NTRK2",1),
    ("Dysembryoplastic Neuroepithelial Tumor","FGFR1",2),
    ("Dysembryoplastic Neuroepithelial Tumor","TACC1",2),
    ("Embryonal Tumor With Multilayer Rosettes","TTYH1",1),
    ("Ependymoma","C11orf95",14),
    ("Ependymoma","RELA",14),
    ("Ependymoma","ERBB4",3),
    ("Ependymoma","QKI",1),
    ("Ependymoma","MAMLD1",1),
    ("Ependymoma","YAP1",2),
    ("Ependymoma","CCDC47",1),
    ("Ependymoma","KRAS",1),
    ("Ependymoma","MYB",1),
    ("Ependymoma","PBRM1",1),
    ("Ewing Sarcoma","EWSR1",5),
    ("Ganglioglioma","BRAF",4),
    ("Ganglioglioma","KIAA1549",5),
    ("Ganglioglioma","FGFR2",2),
    ("Ganglioglioma","MYB",1),
    ("Ganglioglioma","NTRK2",1),
    ("Ganglioglioma","RAF1",1),
    ("Germinoma","ARHGAP26",1),
    ("Glial Neuronal Tumor NOS","BRAF",3),
    ("High Grade Glioma Astrocytoma","ATRX",1),
    ("High Grade Glioma Astrocytoma","PTEN",1),
    ("High Grade Glioma Astrocytoma","KMT2C",1),
    ("High Grade Glioma Astrocytoma","CDKN2A",1),
    ("High Grade Glioma Astrocytoma","ROS1",1),
    ("High Grade Glioma Astrocytoma","CDK6",1),
    ("High Grade Glioma Astrocytoma","MET",2),
    ("High Grade Glioma Astrocytoma","NTRK3",1),
    ("High Grade Glioma Astrocytoma","KIT",1),
    ("High Grade Glioma Astrocytoma","NTRK1",1),
    ("High Grade Glioma Astrocytoma","RB1",1),
    ("Low Grade Glioma Astrocytoma","BRAF",19),
    ("Low Grade Glioma Astrocytoma","KIAA1549",18),
    ("Low Grade Glioma Astrocytoma","QKI",1),
    ("Low Grade Glioma Astrocytoma","MYB",1),
    ("Low Grade Glioma Astrocytoma","ROS1",2),
    ("Low Grade Glioma Astrocytoma","RAF1",1),
    ("Medulloblastoma","CTNNB1",1),
    ("Medulloblastoma","GSE1",1),
    ("Medulloblastoma","MYCN",1),
    ("Medulloblastoma","SNCAIP",1),
    ("Meningioma","NF2",2),
    ("Meningioma","YAP1",2),
    ("Meningioma","FAM118B",1),
    ("Meningioma","MAML2",1),
    ("Metastatic Secondary Tumors","TP53",1),
    ("Neurocytoma","FGFR1",1),
    ("Neurocytoma","TACC1",1),
    ("Neurofibroma Plexiform","SETD2",1),
    ("Other","BRAF",3),
    ("Other","FGFR1",1),
    ("Other","TP53",1),
    ("Other","TACC1",1),
    ("Other","ARHGAP26",1),
    ("Other","ERBB4",1),
    ("Other Embryonal Tumor","TTYH1",1),
    ("Other High Grade Glioma","ATRX",1),
    ("Other High Grade Glioma","PTEN",1),
    ("Other High Grade Glioma","KMT2C",1),
    ("Other High Grade Glioma","CDKN2A",1),
    ("Other High Grade Glioma","ROS1",1),
    ("Other High Grade Glioma","CDK6",1),
    ("Other High Grade Glioma","MET",2),
    ("Other High Grade Glioma","NTRK3",1),
    ("Other High Grade Glioma","KIT",1),
    ("Other High Grade Glioma","NTRK1",1),
    ("Other High Grade Glioma","RB1",1),
    ("Other Low Grade Glioma","BRAF",19),
    ("Other Low Grade Glioma","KIAA1549",18),
    ("Other Low Grade Glioma","QKI",1),
    ("Other Low Grade Glioma","MYB",1),
    ("Other Low Grade Glioma","ROS1",2),
    ("Other Low Grade Glioma","NTRK2",1),
    ("Other Low Grade Glioma","RAF1",1),
    ("Pilocytic Astrocytoma","BRAF",76),
    ("Pilocytic Astrocytoma","KIAA1549",75),
    ("Pilocytic Astrocytoma","RAF1",1),
    ("Pilocytic Astrocytoma","ALK",1),
    ("Pilocytic Astrocytoma","NTRK2",1),
    ("Pilocytic Astrocytoma","PRKCA",1),
    ("Pilocytic Astrocytoma","TSC1",1),
    ("Pineoblastoma","ERBB4",1),
    ("Pleomorphic Xanthoastrocytoma","NTRK2",1),
    ("Subependymal Giant Cell Astrocytoma","ROS1",1),
]
OPENPBTA_DF = pd.DataFrame(OPENPBTA_ROWS, columns=["cancer_group","gene","fusion_count"])

# -------- Utilities --------
def ensure_dir(p): os.makedirs(p, exist_ok=True)

def sample_norm(s: str) -> str:
    if s is None: return ""
    s = str(s).strip()
    s = re.sub(r"\.bam$", "", s, flags=re.IGNORECASE)
    s = re.sub(r"\s+", "", s)
    return s

def map_samples_to_groups(samples, cohort_map):
    out = []
    for s in samples:
        sc = sample_norm(s)
        if not sc: continue
        out.append((sc, cohort_map.get(sc, "Unlabeled")))
    return out

def save_fig_both(fig, png_path, pdf_pages):
    # Do NOT toggle constrained_layout after axes/colorbars exist (can crash).
    try:
        fig.tight_layout()
    except Exception:
        pass
    fig.savefig(png_path, dpi=PNG_DPI, bbox_inches="tight", pad_inches=0.02)
    pdf_pages.savefig(fig, bbox_inches="tight", pad_inches=0.02)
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
        for name in sorted(os.listdir(inputs_dir)):
            if name.endswith(".tsv") and (name.startswith("concordant_") or name.startswith("enriched_")):
                paths.append(os.path.join(inputs_dir, name))
    if not paths:
        raise SystemExit("No input TSVs found. Provide --inputs-dir or one or more --file.")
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

def pick_map_for_label(ds_label: str):
    if ds_label and "148" in ds_label: return HARDCODE_148
    if ds_label and "164" in ds_label: return HARDCODE_164
    mixed = dict(HARDCODE_164)
    mixed.update(HARDCODE_148)
    return mixed

# -------- Original figure functions (unchanged logic except small robustness) --------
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
    comps = sorted(tmp["comparison"].unique().tolist())
    if not genes or not comps:
        fig = plt.figure(figsize=(5,3)); ax=fig.add_subplot(111)
        ax.text(0.5,0.5,"No data for oncoprint",ha="center",va="center"); ax.axis("off")
        return save_fig_both(fig, out_png, pdf)
    present = {(g,c):0 for g in genes for c in comps}
    for _, r in tmp.iterrows():
        c = r["comparison"]
        present[(r["geneA"], c)] = 1
        present[(r["geneB"], c)] = 1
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
            vals = np.abs(vals)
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

def build_gene_network(df):
    tmp = df[["comparison","pair_key","geneA","geneB"]].drop_duplicates()
    if tmp.empty: return nx.Graph()
    node_weights = pd.Series(pd.concat([tmp["geneA"], tmp["geneB"]])).value_counts().to_dict()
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
    if node_w.size == 0 or node_w.max() == node_w.min():
        node_sizes = np.full(len(G.nodes()), 600.0)
    else:
        node_sizes = 300 + 1200*(node_w-node_w.min())/(node_w.max()-node_w.min())
    edge_w = np.array([G.edges[e].get("weight",1) for e in G.edges()])
    if edge_w.size == 0 or edge_w.max() == edge_w.min():
        edge_widths = np.full(len(G.edges()), 1.5)
    else:
        edge_widths = 0.6 + 5.0*(edge_w-edge_w.min())/(edge_w.max()-edge_w.min())
    W = int(min(max(8, n*0.22), 24)); H = int(min(max(6, n*0.18), 20))
    fig = plt.figure(figsize=(W,H)); ax=fig.add_subplot(111)
    ax.set_title("Cross-dataset gene fusion network\n(node size = gene occurrences; edge width = #comparisons)")
    nx.draw_networkx_edges(G, pos, ax=ax, width=edge_widths)
    nx.draw_networkx_nodes(G, pos, ax=ax, node_size=node_sizes)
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

def fig_groups_bar_per_side(df_sub, out_png, pdf, side_tag, cohort_map, title_prefix):
    counts = defaultdict(int)
    for _,r in df_sub.iterrows():
        samples = parse_sample_list(r[f"samples_in_{side_tag}"])
        for s, g in map_samples_to_groups(samples, cohort_map):
            counts[g] += 1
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
    for bx, v in zip(bars, vals):
        ax.text(bx.get_x()+bx.get_width()/2, v, str(v), ha="center", va="bottom", fontsize=8)
    save_fig_both(fig, out_png, pdf)

def fig_oncoprint_samples_per_side(df_sub, out_png, pdf, side_tag, cohort_map, title_prefix):
    all_samples = set()
    for _, r in df_sub.iterrows():
        all_samples.update(parse_sample_list(r[f"samples_in_{side_tag}"]))
    if not all_samples:
        fig = plt.figure(figsize=(5, 3))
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
        fig = plt.figure(figsize=(5, 3))
        ax = fig.add_subplot(111); ax.text(0.5, 0.5, "No samples after grouping", ha="center", va="center"); ax.axis("off")
        return save_fig_both(fig, out_png, pdf)
    SIDX = {s:j for j,s in enumerate(ordered_samples)}
    first_rows = (df_sub.sort_values(["pair_key"]).drop_duplicates("pair_key", keep="first"))
    pairs = first_rows["pair_key"].tolist()
    pair_labels = [f"{(r['geneA'] if pd.notna(r['geneA']) else '')}–{(r['geneB'] if pd.notna(r['geneB']) else '')}"
                   for _, r in first_rows.iterrows()]
    if not pairs:
        fig = plt.figure(figsize=(5, 3))
        ax = fig.add_subplot(111); ax.text(0.5, 0.5, "No fusion pairs", ha="center", va="center"); ax.axis("off")
        return save_fig_both(fig, out_png, pdf)
    P, S = len(pairs), len(ordered_samples)
    mat = np.zeros((P, S), dtype=int)
    row_index = {pk:i for i,pk in enumerate(pairs)}
    for _, r in df_sub[["pair_key", f"samples_in_{side_tag}"]].drop_duplicates().iterrows():
        i = row_index.get(r["pair_key"])
        if i is None: continue
        for s in parse_sample_list(r[f"samples_in_{side_tag}"]):
            j = SIDX.get(s)
            if j is not None: mat[i,j] = 1
    W = max(9, 0.22*S); H = max(5.2, 0.34*P)
    fig = plt.figure(figsize=(W, H))
    gs  = gridspec.GridSpec(nrows=2, ncols=1, height_ratios=[1.0, 0.18], figure=fig)
    ax     = fig.add_subplot(gs[0, 0])
    ax_leg = fig.add_subplot(gs[1, 0])
    cmap_binary = ListedColormap(['white', 'black'])
    im = ax.imshow(mat, aspect="auto", interpolation="nearest", vmin=0, vmax=1, cmap=cmap_binary)
    ax.set_xlim(-0.5, S-0.5); ax.margins(x=0)
    ax.set_xticks(range(S)); ax.set_xticklabels(ordered_samples, rotation=90)
    ax.set_yticks(range(P)); ax.set_yticklabels(pair_labels)
    ax.set_xlabel("Samples (grouped)"); ax.set_ylabel("Fusion pairs")
    ax.set_title(f"{title_prefix}: oncoprint by samples "
                 f"({'dataset_A' if side_tag=='A' else 'dataset_B'})")
    cbar = fig.colorbar(im, ax=ax, pad=0.02, ticks=[0, 1])
    cbar.set_label("Presence")
    cbar.set_ticklabels(["Absent", "Present"])
    group_idx = np.array([GROUP_ORDER.index(g) if g in GROUP_ORDER else GROUP_ORDER.index("Unlabeled")
                          for g in ordered_groups_for_samples])[None, :]
    cmap = ListedColormap([GROUP_COLORS[g] for g in GROUP_ORDER])
    strip = ax.inset_axes([0, 1.02, 1, 0.07], zorder=3)
    strip.imshow(group_idx, aspect="auto", cmap=cmap, interpolation="nearest",
                 vmin=0, vmax=len(GROUP_ORDER)-1, extent=(-0.5, S-0.5, 0, 1))
    strip.set_xlim(-0.5, S-0.5); strip.set_ylim(0,1); strip.axis("off")
    ax.axhline(y=P-0.5, color="black", linewidth=0.6, clip_on=False)
    handles = [plt.Rectangle((0,0),1,1, color=GROUP_COLORS[g]) for g in GROUP_ORDER
               if g in set(ordered_groups_for_samples)]
    labels  = [g for g in GROUP_ORDER if g in set(ordered_groups_for_samples)]
    ax_leg.axis("off")
    if handles:
        ax_leg.legend(handles, labels, title="Groups", loc="center",
                      ncol=min(6, len(handles)), frameon=True)
    return save_fig_both(fig, out_png, pdf)

# =========================
# NEW: Gene-level comparison helpers
# =========================

def genes_from_df_by_cohort(df: pd.DataFrame, cohort_tag: str) -> set:
    """
    Return a set of genes that appear in any row where dataset_A or dataset_B contains
    the cohort tag (e.g., '148' or '164'). We include both geneA and geneB from those rows.
    """
    mask = df["dataset_A"].fillna("").str.contains(cohort_tag) | df["dataset_B"].fillna("").str.contains(cohort_tag)
    sub  = df.loc[mask, ["geneA","geneB"]].dropna(how="all")
    genes = set(pd.unique(pd.concat([sub["geneA"], sub["geneB"]], ignore_index=True).dropna()))
    return {str(g) for g in genes}

def genes_from_openpbta() -> set:
    return set(OPENPBTA_DF["gene"].astype(str).unique())

def save_overlap_table_two(out_csv, cohortA_name, genesA, cohortB_name, genesB):
    both = sorted(genesA & genesB)
    onlyA = sorted(genesA - genesB)
    onlyB = sorted(genesB - genesA)
    with open(out_csv, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["gene", f"in_{cohortA_name}", f"in_{cohortB_name}"])
        for g in sorted(both + onlyA + onlyB):
            w.writerow([g, 1 if g in genesA else 0, 1 if g in genesB else 0])

def save_overlap_table_three(out_csv, cohortA_name, genesA, cohortB_name, genesB, cohortC_name, genesC):
    universe = sorted(genesA | genesB | genesC)
    with open(out_csv, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["gene", f"in_{cohortA_name}", f"in_{cohortB_name}", f"in_{cohortC_name}"])
        for g in universe:
            w.writerow([g, int(g in genesA), int(g in genesB), int(g in genesC)])

from matplotlib.colors import ListedColormap, BoundaryNorm

def fig_gene_presence_heatmap(genesets: dict, out_png, pdf,
                              title="Gene presence across cohorts", limit_top=None):
    """
    genesets: dict name -> set(gene)
    Build matrix genes x cohorts with 0/1 presence.
    Colorbar is strictly 2-color (Absent/Present).
    """
    cohorts = list(genesets.keys())
    all_genes = sorted(set().union(*genesets.values()))
    if limit_top is not None and limit_top > 0 and len(all_genes) > limit_top:
        counts = [(g, sum(g in genesets[c] for c in cohorts)) for g in all_genes]
        counts.sort(key=lambda x: (-x[1], x[0]))
        all_genes = [g for g,_ in counts[:limit_top]]

    M = np.zeros((len(all_genes), len(cohorts)), dtype=int)
    for i, g in enumerate(all_genes):
        for j, c in enumerate(cohorts):
            M[i,j] = 1 if g in genesets[c] else 0

    W = max(6, 0.55*len(cohorts))
    H = max(4, 0.25*len(all_genes))
    fig = plt.figure(figsize=(W, H)); ax = fig.add_subplot(111)

    cmap = ListedColormap(["white", "black"])
    norm = BoundaryNorm([ -0.5, 0.5, 1.5 ], cmap.N)
    im = ax.imshow(M, aspect="auto", interpolation="nearest", cmap=cmap, norm=norm)

    ax.set_xticks(range(len(cohorts))); ax.set_xticklabels(cohorts, rotation=45, ha="right")
    ax.set_yticks(range(len(all_genes))); ax.set_yticklabels(all_genes)
    ax.set_xlabel("Cohorts"); ax.set_ylabel("Genes"); ax.set_title(title)

    cbar = fig.colorbar(im, ax=ax, ticks=[0,1])
    cbar.set_ticklabels(["Absent","Present"])
    cbar.set_label("Presence")
    save_fig_both(fig, out_png, pdf)

def _geneset_from_list(df: pd.DataFrame) -> set:
    return set(df["gene"].astype(str).unique())

def _group_counts_from_list(df: pd.DataFrame, cohort_name: str) -> pd.DataFrame:
    """
    Return tidy counts: cohort, group, gene, count.
    If group is missing, mark as 'Unlabeled'.
    If sample is present, count per (sample,gene); else count occurrences.
    """
    if df.empty:
        return pd.DataFrame(columns=["cohort","group","gene","count"])
    tmp = df.copy()
    tmp["group"]  = tmp["group"].fillna("Unlabeled").astype(str)
    tmp["gene"]   = tmp["gene"].astype(str)
    if tmp["sample"].notna().any():
        # count unique sample*gene events
        tmp["sample"] = tmp["sample"].astype(str)
        tmp = (tmp.drop_duplicates(subset=["sample","gene","group"])
                  .groupby(["group","gene"], as_index=False).size()
                  .rename(columns={"size":"count"}))
    else:
        tmp = (tmp.groupby(["group","gene"], as_index=False)
                  .size().rename(columns={"size":"count"}))
    tmp.insert(0, "cohort", cohort_name)
    return tmp[["cohort","group","gene","count"]]


def openpbta_group_gene_counts() -> pd.DataFrame:
    """
    Return a tidy DF with columns: cohort, group, gene, count
    """
    df = OPENPBTA_DF.copy()
    df.rename(columns={"cancer_group":"group"}, inplace=True)
    df["cohort"] = "OpenPBTA"
    df["count"] = df["fusion_count"].astype(int)
    return df[["cohort","group","gene","count"]]

def gse_group_gene_counts(df: pd.DataFrame, cohort_tag: str, map148: dict, map164: dict) -> pd.DataFrame:
    """
    Approximate per-group gene counts from pair-level TSVs, for a given GSE cohort tag ('148' or '164').
    We look at rows where dataset_A or dataset_B contains the tag. For each such row, for each side that matches,
    we attribute geneA and geneB to the samples on that side, map samples to groups via the cohort maps,
    and increment (group,gene) by the number of involved samples.
    NOTE: This counts events, not unique patients.
    """
    rows = []
    # side A
    maskA = df["dataset_A"].fillna("").str.contains(cohort_tag)
    subA  = df.loc[maskA, ["geneA","geneB","samples_in_A"]]
    for _, r in subA.iterrows():
        samples = parse_sample_list(r["samples_in_A"])
        for s,g in map_samples_to_groups(samples, map148 if cohort_tag=="148" else map164):
            rows.append(("GSE"+cohort_tag, g, str(r["geneA"]), 1))
            rows.append(("GSE"+cohort_tag, g, str(r["geneB"]), 1))
    # side B
    maskB = df["dataset_B"].fillna("").str.contains(cohort_tag)
    subB  = df.loc[maskB, ["geneA","geneB","samples_in_B"]]
    for _, r in subB.iterrows():
        samples = parse_sample_list(r["samples_in_B"])
        for s,g in map_samples_to_groups(samples, map148 if cohort_tag=="148" else map164):
            rows.append(("GSE"+cohort_tag, g, str(r["geneA"]), 1))
            rows.append(("GSE"+cohort_tag, g, str(r["geneB"]), 1))
    if not rows:
        return pd.DataFrame(columns=["cohort","group","gene","count"])
    out = pd.DataFrame(rows, columns=["cohort","group","gene","count"])
    out["count"] = out["count"].astype(int)
    return out.groupby(["cohort","group","gene"], as_index=False)["count"].sum()

def fig_group_top_genes(counts_df: pd.DataFrame, cohort_name: str, out_png: str, pdf: PdfPages, top_n=15):
    """
    For one cohort's tidy counts (cohort, group, gene, count), plot a faceted bar panel of top N genes per group.
    Groups are kept exactly as they are (no remapping).
    """
    if counts_df.empty:
        fig = plt.figure(figsize=(5,3)); ax=fig.add_subplot(111)
        ax.text(0.5,0.5,f"No data for {cohort_name}", ha="center", va="center"); ax.axis("off")
        return save_fig_both(fig, out_png, pdf)

    groups = counts_df["group"].dropna().astype(str).unique().tolist()
    groups.sort()
    # Build per-group topN
    panels = []
    for g in groups:
        sub = counts_df[counts_df["group"]==g].sort_values("count", ascending=False).head(top_n)
        panels.append((g, sub))

    # Simple stacked panels
    H = max(3, 1.2*len(panels))
    fig = plt.figure(figsize=(10, H)); axes = []
    for idx, (g, sub) in enumerate(panels, start=1):
        ax = fig.add_subplot(len(panels), 1, idx)
        y = np.arange(len(sub))
        ax.barh(y, sub["count"].to_list())
        ax.set_yticks(y); ax.set_yticklabels(sub["gene"].astype(str).to_list())
        ax.invert_yaxis()
        ax.set_xlabel("Fusion count (events)"); ax.set_title(f"{cohort_name} — {g} (top {min(top_n, len(sub))})")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        axes.append(ax)
    fig.suptitle(f"Top genes per group — {cohort_name}", y=1.01, fontsize=12)
    save_fig_both(fig, out_png, pdf)

def _normalize_pair(a: str, b: str) -> tuple:
    """Orientation-invariant pair key."""
    a = "" if pd.isna(a) else str(a)
    b = "" if pd.isna(b) else str(b)
    return tuple(sorted([a, b]))

def _is_fallback_row(row) -> bool:
    """Detect fallback rows using dataset labels (safer than comparison label)."""
    da = str(row.get("dataset_A", "") or "").lower()
    db = str(row.get("dataset_B", "") or "").lower()
    return ("fallback" in da) or ("fallback" in db)

def get_fallback_pairs_for_cohort(df: pd.DataFrame, cohort_tag: str,
                                  map148: dict, map164: dict):
    """
    From pair-level TSVs, restrict to *fallback* rows that belong to the given cohort ('148' or '164').
    Returns:
      - pair_set: set of (gene1,gene2) tuples (sorted)
      - pair_df: tidy table with per-pair, per-cohort, per-group counts and rich columns
    Counting rule: each sample carrying a pair contributes +1 for both genes on that side.
    """
    assert cohort_tag in ("148", "164")
    side_map = {"148": map148, "164": map164}
    rows = []

    for _, r in df.iterrows():
        if not _is_fallback_row(r):  # fallback-only
            continue

        # Which sides in this row belong to the cohort?
        sides = []
        if str(r.get("dataset_A", "") or "").find(cohort_tag) != -1:
            sides.append("A")
        if str(r.get("dataset_B", "") or "").find(cohort_tag) != -1:
            sides.append("B")
        if not sides:
            continue

        # Normalized pair
        gA = r.get("geneA"); gB = r.get("geneB")
        pnorm = _normalize_pair(gA, gB)
        comparison_label = r.get("comparison", "")

        for side in sides:
            samples = parse_sample_list(r.get(f"samples_in_{side}", ""))
            for s, grp in map_samples_to_groups(samples, side_map[cohort_tag]):
                rows.append({
                    "cohort": "GSE"+cohort_tag,
                    "pair": pnorm,
                    "geneA": pnorm[0],
                    "geneB": pnorm[1],
                    "group": grp,
                    "sample": s,
                    "comparison": comparison_label,
                    "dataset_side": side
                })

    if not rows:
        return set(), pd.DataFrame(columns=[
            "cohort","pair","geneA","geneB","group","sample","comparison","dataset_side"
        ])

    tall = pd.DataFrame(rows)

    # per-pair summaries (rich)
    per_pair = (tall.groupby(["cohort","pair","geneA","geneB"], as_index=False)
                     .agg(
                         n_events=("sample","size"),
                         n_unique_samples=("sample", lambda x: len(set(x))),
                         comparisons=("comparison", lambda x: ";".join(sorted(set(map(str, x)))))
                     ))

    # per-pair per-group counts (for "group notations")
    per_pair_group = (tall.groupby(["cohort","pair","geneA","geneB","group"], as_index=False)
                           .agg(count=("sample","size")))

    # Join group distribution into a compact string column
    grp_str = (per_pair_group
               .assign(kv=lambda d: d["group"] + ":" + d["count"].astype(str))
               .groupby(["cohort","pair","geneA","geneB"], as_index=False)["kv"]
               .apply(lambda s: ",".join(sorted(s))))
    grp_str.rename(columns={"kv":"group_counts"}, inplace=True)

    rich = per_pair.merge(grp_str, on=["cohort","pair","geneA","geneB"], how="left")

    pair_set = set(per_pair["pair"].tolist())
    return pair_set, rich

def genes_from_openpbta_fallback() -> set:
    # For OpenPBTA we simply use the unique gene list (no notion of fallback there).
    return set(OPENPBTA_DF["gene"].astype(str).unique())

def fig_common_pairs_panel(common_pairs: list,
                           rich148: Optional[pd.DataFrame],
                           rich164: Optional[pd.DataFrame],
                           title: str, out_png: str, pdf: PdfPages,
                           top_n: int = 40):

    """
    Visual panel to show top common fallback pairs and their cohort/group contributions.
    If only one of rich148/rich164 is provided, we plot a single panel.
    """
    if not common_pairs:
        fig = plt.figure(figsize=(6,3)); ax=fig.add_subplot(111)
        ax.text(0.5,0.5,"No common fallback pairs", ha="center", va="center"); ax.axis("off")
        return save_fig_both(fig, out_png, pdf)

    # Build a summary for the pairs we keep
    def _sum_for(rich):
        if rich is None or rich.empty: 
            return pd.DataFrame(columns=["pair","n_events"])
        return (rich[rich["pair"].isin(common_pairs)]
                    .groupby("pair", as_index=False)["n_events"].sum())

    s148 = _sum_for(rich148); s148.rename(columns={"n_events":"n_events_148"}, inplace=True)
    s164 = _sum_for(rich164); s164.rename(columns={"n_events":"n_events_164"}, inplace=True)

    merged = pd.DataFrame({"pair": list(common_pairs)})
    merged = merged.merge(s148, on="pair", how="left").merge(s164, on="pair", how="left")
    merged[["n_events_148","n_events_164"]] = merged[["n_events_148","n_events_164"]].fillna(0).astype(int)
    merged["label"] = merged["pair"].apply(lambda p: f"{p[0]}–{p[1]}")
    merged["total"] = merged.get("n_events_148",0) + merged.get("n_events_164",0)

    # Pick top N by total
    merged = merged.sort_values(["total","label"], ascending=[False,True]).head(top_n)

    # Plot stacked bars if both cohorts present, else single bars
    fig = plt.figure(figsize=(12, max(4, 0.35*len(merged))))
    ax = fig.add_subplot(111)
    y = np.arange(len(merged))
    if "n_events_148" in merged.columns and "n_events_164" in merged.columns:
        ax.barh(y, merged["n_events_148"], label="GSE148389")
        ax.barh(y, merged["n_events_164"], left=merged["n_events_148"], label="GSE164677")
        ax.legend()
    else:
        # single cohort
        valcol = [c for c in ["n_events_148","n_events_164"] if c in merged.columns][0]
        ax.barh(y, merged[valcol])
    ax.set_yticks(y); ax.set_yticklabels(merged["label"])
    ax.invert_yaxis()
    ax.set_xlabel("Fallback fusion events (sum of sample-level contributions)")
    ax.set_title(title)
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    save_fig_both(fig, out_png, pdf)

def fig_common_genes_panel(common_genes: list,
                           counts_df: pd.DataFrame,
                           cohort_name: str, title: str,
                           out_png: str, pdf: PdfPages, top_n: int = 40):
    """
    When comparing a pair-cohort vs OpenPBTA (gene-only),
    plot top common genes (by cohort-side group counts).
    counts_df columns: cohort, group, gene, count
    """
    if not common_genes:
        fig = plt.figure(figsize=(6,3)); ax=fig.add_subplot(111)
        ax.text(0.5,0.5,"No common genes", ha="center", va="center"); ax.axis("off")
        return save_fig_both(fig, out_png, pdf)

    sub = (counts_df[counts_df["gene"].isin(common_genes)]
                     .groupby("gene", as_index=False)["count"].sum()
                     .sort_values("count", ascending=False).head(top_n))
    fig = plt.figure(figsize=(10, max(4, 0.35*len(sub))))
    ax = fig.add_subplot(111)
    y = np.arange(len(sub))
    ax.barh(y, sub["count"])
    ax.set_yticks(y); ax.set_yticklabels(sub["gene"])
    ax.invert_yaxis()
    ax.set_xlabel("Fallback fusion events (cohort-side total)")
    ax.set_title(title + f" — {cohort_name}")
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    save_fig_both(fig, out_png, pdf)

# =========================
# Main
# =========================

# --- helpers to categorize rows as primary / fallback
def _side_has_tag(val: str, tag: str) -> bool:
    return tag in (val or "")

def _row_matches_mode(row, mode: str) -> bool:
    """mode in {'primary','fallback','any'} based on dataset_A/B labels."""
    da = str(row.get("dataset_A", "") or "").lower()
    db = str(row.get("dataset_B", "") or "").lower()
    if mode == "primary":
        return ("primary" in da) or ("primary" in db)
    if mode == "fallback":
        return ("fallback" in da) or ("fallback" in db)
    return True  # any

def genes_from_df_by_cohort_mode(df: pd.DataFrame, cohort_tag: str, mode: str = "any") -> set:
    """
    All gene symbols (geneA and geneB) from rows that include the cohort tag ('148' or '164')
    on either side, optionally restricted to primary/fallback.
    """
    mask = (df["dataset_A"].fillna("").str.contains(cohort_tag) |
            df["dataset_B"].fillna("").str.contains(cohort_tag))
    sub = df.loc[mask]
    if mode in ("primary", "fallback"):
        sub = sub[sub.apply(_row_matches_mode, axis=1, mode=mode)]
    genes = set(pd.unique(pd.concat([sub["geneA"], sub["geneB"]], ignore_index=True).dropna()))
    return {str(g) for g in genes}

def gse_group_gene_counts_mode(df: pd.DataFrame, cohort_tag: str, map148: dict, map164: dict,
                               mode: str = "any") -> pd.DataFrame:
    """
    Like gse_group_gene_counts but with a 'mode' filter ('primary'/'fallback'/'any').
    Counts events (sample-level contributions) by cohort-group-gene.
    """
    rows = []
    # filter by cohort and mode
    for _, r in df.iterrows():
        da = str(r.get("dataset_A","") or "")
        db = str(r.get("dataset_B","") or "")
        if (cohort_tag not in da) and (cohort_tag not in db):
            continue
        if mode != "any" and not _row_matches_mode(r, mode):
            continue

        # which sides count for this cohort?
        for side, side_label in (("A", da), ("B", db)):
            if cohort_tag not in side_label:
                continue
            samples = parse_sample_list(r.get(f"samples_in_{side}", ""))
            cmap = map148 if cohort_tag=="148" else map164
            for s, g in map_samples_to_groups(samples, cmap):
                rows.append(("GSE"+cohort_tag, g, str(r.get("geneA","")), 1))
                rows.append(("GSE"+cohort_tag, g, str(r.get("geneB","")), 1))

    if not rows:
        return pd.DataFrame(columns=["cohort","group","gene","count"])
    out = pd.DataFrame(rows, columns=["cohort","group","gene","count"])
    out["count"] = out["count"].astype(int)
    return out.groupby(["cohort","group","gene"], as_index=False)["count"].sum()

# --- build a group-labeled presence matrix and draw a binary heatmap
def _presence_sets_by_group(counts_df: pd.DataFrame) -> dict:
    """
    counts_df columns: cohort, group, gene, count
    returns dict: "{cohort}|{group}" -> set(genes present)
    """
    if counts_df.empty:
        return {}
    d = {}
    for (cohort, group), sub in counts_df.groupby(["cohort","group"]):
        key = f"{cohort}|{group}"
        d[key] = set(sub.loc[sub["count"]>0, "gene"].astype(str).unique())
    return d

def fig_gene_presence_by_group_heatmap(genesets_by_group: dict, out_png, pdf,
                                       title="Gene presence by cohort/group", limit_top=None):
    """
    genesets_by_group: dict "Cohort|Group" -> set(gene)
    """
    if not genesets_by_group:
        fig = plt.figure(figsize=(6,3)); ax=fig.add_subplot(111)
        ax.text(0.5,0.5,"No data", ha="center", va="center"); ax.axis("off")
        return save_fig_both(fig, out_png, pdf)

    columns = list(genesets_by_group.keys())
    all_genes = sorted(set().union(*genesets_by_group.values())) if columns else []
    if limit_top and limit_top>0 and len(all_genes)>limit_top:
        counts = [(g, sum(g in genesets_by_group[c] for c in columns)) for g in all_genes]
        counts.sort(key=lambda x: (-x[1], x[0]))
        all_genes = [g for g,_ in counts[:limit_top]]

    M = np.zeros((len(all_genes), len(columns)), dtype=int)
    for i,g in enumerate(all_genes):
        for j,c in enumerate(columns):
            M[i,j] = 1 if g in genesets_by_group[c] else 0

    W = max(8, 0.45*len(columns)); H = max(4, 0.25*len(all_genes))
    fig = plt.figure(figsize=(W, H)); ax = fig.add_subplot(111)
    cmap = ListedColormap(["white","black"])
    im = ax.imshow(M, aspect="auto", interpolation="nearest", cmap=cmap, vmin=0, vmax=1)
    ax.set_xticks(range(len(columns))); ax.set_xticklabels(columns, rotation=60, ha="right")
    ax.set_yticks(range(len(all_genes))); ax.set_yticklabels(all_genes)
    ax.set_xlabel("Cohort | Group"); ax.set_ylabel("Genes"); ax.set_title(title)
    cbar = fig.colorbar(im, ax=ax, ticks=[0,1]); cbar.set_ticklabels(["Absent","Present"]); cbar.set_label("Presence")
    save_fig_both(fig, out_png, pdf)

def _read_flexible_table(path: str) -> pd.DataFrame:
    """
    Reads TSV/CSV/XLSX with *at least* a 'gene' column OR a 'Hugo_Symbol' column.
    Optional columns: 'group' or 'cancer_group', 'sample'.
    Returns columns standardized to: gene, group (may be NaN), sample (may be NaN).
    """
    if path is None:
        return pd.DataFrame(columns=["gene","group","sample"])

    is_xlsx = str(path).lower().endswith((".xlsx",".xls"))
    if is_xlsx:
        import openpyxl  # noqa
        df = pd.read_excel(path, engine="openpyxl")
    else:
        # try CSV/TSV with autodetect
        tried, df = [], None
        for enc in ("utf-8","utf-8-sig","latin-1","cp1252"):
            try:
                df = pd.read_csv(path, sep=None, engine="python", encoding=enc, dtype=str)
                break
            except Exception as e:
                tried.append(f"{enc}:{e}")
        if df is None:
            raise RuntimeError(f"Could not read {path}. Tried encodings: {'; '.join(tried)}")

    # normalize columns
    df.columns = [str(c).strip().lower().replace("\ufeff","") for c in df.columns]
    # map common names
    if "gene" not in df.columns:
        if "hugo_symbol" in df.columns:
            df["gene"] = df["hugo_symbol"]
        else:
            # if first two columns look like a pair table, collapse to one list of genes
            # but our target here is fallback gene list => require a gene column
            raise RuntimeError(f"{path}: must contain a 'gene' or 'Hugo_Symbol' column")

    if "group" not in df.columns:
        if "cancer_group" in df.columns:
            df["group"] = df["cancer_group"]
        else:
            df["group"] = np.nan

    if "sample" not in df.columns:
        df["sample"] = np.nan

    df = df[["gene","group","sample"]]
    df["gene"] = df["gene"].astype(str)
    return df.dropna(subset=["gene"]).drop_duplicates()


def main():
    ap = argparse.ArgumentParser(description="Publication-quality cross-dataset concordance visualizations + OpenPBTA gene-level comparisons.")
    ap.add_argument("--inputs-dir", help="Dir with enriched_*.tsv and/or concordant_*.tsv")
    ap.add_argument("--file", action="append", help="Explicit TSV path (repeatable)")
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--top-genes", type=int, default=0)
    ap.add_argument("--top-pairs", type=int, default=0)
    ap.add_argument("--map148", help="Optional: sample<tab>group for GSE148389 (TSV/CSV/XLSX)")
    ap.add_argument("--map164", help="Optional: sample<tab>group for GSE164677 (TSV/CSV/XLSX)")
    ap.add_argument("--limit-genes-heatmap", type=int, default=0, help="Optional: limit rows in gene presence heatmaps")
    ap.add_argument("--fallback148-list", help="TSV/CSV/XLSX listing fallback genes for GSE148389; flexible columns (gene[,group] or sample,gene[,group])")
    ap.add_argument("--fallback164-list", help="TSV/CSV/XLSX listing fallback genes for GSE164677; flexible columns (gene[,group] or sample,gene[,group])")
    args = ap.parse_args()

    ensure_dir(args.outdir)
    df = gather_inputs(inputs_dir=args.inputs_dir, files=args.file)

    # Optional external map loaders (unchanged logic, lightly tightened)
    def read_group_map_optional(path, hardcoded):
        if not path: return dict(hardcoded)
        is_xlsx = str(path).lower().endswith((".xlsx",".xls"))
        is_zip = False
        try:
            with open(path, "rb") as fh:
                is_zip = fh.read(4).startswith(b"PK")
        except Exception:
            pass
        try:
            if is_xlsx or is_zip:
                import openpyxl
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
        # ------- Original global figures
        fig_counts_by_comparison(df, os.path.join(args.outdir,"fig1_counts_by_comparison.png"), pdf)
        fig_top_genes(df, os.path.join(args.outdir,"fig2_top_genes.png"), pdf, top_n=args.top_genes)
        fig_top_pairs(df, os.path.join(args.outdir,"fig3_top_pairs.png"), pdf, top_n=args.top_pairs)
        fig_oncoprint_genes_vs_comparisons(df, os.path.join(args.outdir,"fig4_oncoprint_genes_vs_comparisons.png"), pdf)
        fig_pos_delta_hists(df, args.outdir, pdf)
        G = build_gene_network(df)
        draw_gene_network(G, os.path.join(args.outdir,"fig6_gene_network.png"), pdf)

        # ------- Original per-comparison group bars + per-side sample oncoprints
        comps = sorted(df["comparison"].unique().tolist())
        for c in comps:
            sub = df[df["comparison"]==c]
            dsA = sub["dataset_A"].dropna().iloc[0] if not sub["dataset_A"].dropna().empty else ""
            dsB = sub["dataset_B"].dropna().iloc[0] if not sub["dataset_B"].dropna().empty else ""
            gmapA = pick_map_for_label(dsA)
            gmapB = pick_map_for_label(dsB)
            fig_groups_bar_per_side(sub, os.path.join(args.outdir, f"fig7_groups_A_{c}.png"), pdf, "A", gmapA, f"{c}")
            fig_groups_bar_per_side(sub, os.path.join(args.outdir, f"fig8_groups_B_{c}.png"), pdf, "B", gmapB, f"{c}")
            fig_oncoprint_samples_per_side(sub, os.path.join(args.outdir, f"fig9_oncoprint_samples_A_{c}.png"), pdf, "A", gmapA, f"{c}")
            fig_oncoprint_samples_per_side(sub, os.path.join(args.outdir, f"fig10_oncoprint_samples_B_{c}.png"), pdf, "B", gmapB, f"{c}")

        # ============================================================
        # NEW SECTION: Gene-level cohort comparisons incl. OpenPBTA
        # ============================================================
        print("[info] Building gene-level comparisons: GSE148 vs OpenPBTA, and 148 vs 164 vs OpenPBTA")

        # Overall gene presence sets
        genes_148 = genes_from_df_by_cohort(df, "148")
        genes_164 = genes_from_df_by_cohort(df, "164")
        genes_pbta = genes_from_openpbta()

        # (1) Two-way: GSE148389 vs OpenPBTA
        two_dir = os.path.join(args.outdir, "geneset_overlap_148_vs_OpenPBTA")
        ensure_dir(two_dir)
        save_overlap_table_two(
            os.path.join(two_dir, "gene_overlap_148_vs_OpenPBTA.csv"),
            "GSE148389", genes_148,
            "OpenPBTA", genes_pbta
        )
        fig_gene_presence_heatmap(
            {"GSE148389": genes_148, "OpenPBTA": genes_pbta},
            os.path.join(two_dir, "heatmap_presence_148_vs_OpenPBTA.png"),
            pdf, title="Gene presence: GSE148389 vs OpenPBTA",
            limit_top=args.limit_genes_heatmap if args.limit_genes_heatmap>0 else None
        )

        # Per-group tallies (keeps labels intact for each cohort)
        g148 = gse_group_gene_counts(df, "148", map148, map164)
        gpbta = openpbta_group_gene_counts()
        g148.to_csv(os.path.join(two_dir, "per_group_gene_counts_GSE148389.csv"), index=False)
        gpbta.to_csv(os.path.join(two_dir, "per_group_gene_counts_OpenPBTA.csv"), index=False)
        fig_group_top_genes(g148, "GSE148389", os.path.join(two_dir,"top_genes_per_group_GSE148389.png"), pdf, top_n=15)
        fig_group_top_genes(gpbta, "OpenPBTA", os.path.join(two_dir,"top_genes_per_group_OpenPBTA.png"), pdf, top_n=15)

        # (2) Three-way: GSE148389 vs GSE164677 vs OpenPBTA
        three_dir = os.path.join(args.outdir, "geneset_overlap_148_vs_164_vs_OpenPBTA")
        ensure_dir(three_dir)
        save_overlap_table_three(
            os.path.join(three_dir, "gene_overlap_148_164_OpenPBTA.csv"),
            "GSE148389", genes_148,
            "GSE164677", genes_164,
            "OpenPBTA", genes_pbta
        )
        fig_gene_presence_heatmap(
            {"GSE148389": genes_148, "GSE164677": genes_164, "OpenPBTA": genes_pbta},
            os.path.join(three_dir, "heatmap_presence_148_164_OpenPBTA.png"),
            pdf, title="Gene presence: 148 vs 164 vs OpenPBTA",
            limit_top=args.limit_genes_heatmap if args.limit_genes_heatmap>0 else None
        )

        g164 = gse_group_gene_counts(df, "164", map148, map164)
        g164.to_csv(os.path.join(three_dir, "per_group_gene_counts_GSE164677.csv"), index=False)
        fig_group_top_genes(g164, "GSE164677", os.path.join(three_dir,"top_genes_per_group_GSE164677.png"), pdf, top_n=15)

        # ============================================================
        # NEW 3-way comparisons split by PRIMARY and FALLBACK
        # (each also has a group-labeled heatmap)
        # ============================================================

        # ---------- PRIMARY: 148 vs 164 vs OpenPBTA ----------
        prim_dir = os.path.join(args.outdir, "geneset_overlap_PRIMARY_148_vs_164_vs_OpenPBTA")
        ensure_dir(prim_dir)

        genes_148_primary = genes_from_df_by_cohort_mode(df, "148", mode="primary")
        genes_164_primary = genes_from_df_by_cohort_mode(df, "164", mode="primary")
        save_overlap_table_three(
            os.path.join(prim_dir, "gene_overlap_PRIMARY_148_164_OpenPBTA.csv"),
            "GSE148389_primary", genes_148_primary,
            "GSE164677_primary", genes_164_primary,
            "OpenPBTA", genes_pbta
        )
        # plain heatmap
        fig_gene_presence_heatmap(
            {"GSE148389_primary": genes_148_primary,
             "GSE164677_primary": genes_164_primary,
             "OpenPBTA": genes_pbta},
            os.path.join(prim_dir, "heatmap_presence_PRIMARY_148_164_OpenPBTA.png"),
            pdf, title="Gene presence (PRIMARY): 148 vs 164 vs OpenPBTA",
            limit_top=args.limit_genes_heatmap if args.limit_genes_heatmap>0 else None
        )
        # group-labeled heatmap
        g148_primary = gse_group_gene_counts_mode(df, "148", map148, map164, mode="primary")
        g164_primary = gse_group_gene_counts_mode(df, "164", map148, map164, mode="primary")
        gp_primary  = openpbta_group_gene_counts()
        genesets_by_group_primary = {}
        genesets_by_group_primary.update(_presence_sets_by_group(g148_primary))
        genesets_by_group_primary.update(_presence_sets_by_group(g164_primary))
        genesets_by_group_primary.update(_presence_sets_by_group(gp_primary))
        fig_gene_presence_by_group_heatmap(
            genesets_by_group_primary,
            os.path.join(prim_dir, "heatmap_presence_by_group_PRIMARY_148_164_OpenPBTA.png"),
            pdf, title="Gene presence by cohort/group (PRIMARY)"
        )
        # also write per-group tables for traceability
        g148_primary.to_csv(os.path.join(prim_dir, "per_group_gene_counts_GSE148389_PRIMARY.csv"), index=False)
        g164_primary.to_csv(os.path.join(prim_dir, "per_group_gene_counts_GSE164677_PRIMARY.csv"), index=False)
        gp_primary.to_csv(os.path.join(prim_dir, "per_group_gene_counts_OpenPBTA.csv"), index=False)

                # ---------- FALLBACK: 148 vs 164 vs OpenPBTA ----------
        fb_dir = os.path.join(args.outdir, "geneset_overlap_FALLBACK_148_vs_164_vs_OpenPBTA")
        ensure_dir(fb_dir)

        # Initialize safely to avoid UnboundLocalError
        g148_fallback = pd.DataFrame(columns=["cohort","group","gene","count"])
        g164_fallback = pd.DataFrame(columns=["cohort","group","gene","count"])
        genes_148_fallback, genes_164_fallback = set(), set()

        def _load_helper_list(path, cohort_label):
            if not path:
                print(f"[info] No helper list provided for {cohort_label}")
                return pd.DataFrame(columns=["gene","group","sample"])
            if not os.path.exists(path):
                print(f"[warn] Helper list path does not exist for {cohort_label}: {path}")
                return pd.DataFrame(columns=["gene","group","sample"])
            try:
                dfh = _read_flexible_table(path)
                print(f"[info] Loaded helper list for {cohort_label}: {path}  (rows={len(dfh)})")
                return dfh
            except Exception as e:
                print(f"[warn] Could not read helper list for {cohort_label}: {path} -> {e}")
                return pd.DataFrame(columns=["gene","group","sample"])

        # Prefer explicit per-cohort fallback lists if supplied; otherwise derive from pair TSVs
        fb148_df = _load_helper_list(args.fallback148_list, "GSE148389_fallback")
        if not fb148_df.empty:
            genes_148_fallback = _geneset_from_list(fb148_df)
            g148_fallback = _group_counts_from_list(fb148_df, "GSE148389_fallback")
        else:
            genes_148_fallback = genes_from_df_by_cohort_mode(df, "148", mode="fallback")
            g148_fallback = gse_group_gene_counts_mode(df, "148", map148, map164, mode="fallback")

        fb164_df = _load_helper_list(args.fallback164_list, "GSE164677_fallback")
        if not fb164_df.empty:
            genes_164_fallback = _geneset_from_list(fb164_df)
            g164_fallback = _group_counts_from_list(fb164_df, "GSE164677_fallback")
        else:
            genes_164_fallback = genes_from_df_by_cohort_mode(df, "164", mode="fallback")
            g164_fallback = gse_group_gene_counts_mode(df, "164", map148, map164, mode="fallback")

        # Diagnostics (so you can confirm 'ALL' fallback is being used)
        print(f"[info] FALLBACK genes: 148 = {len(genes_148_fallback)}, 164 = {len(genes_164_fallback)}, OpenPBTA = {OPENPBTA_DF['gene'].nunique()}")

        # Save overlap table
        save_overlap_table_three(
            os.path.join(fb_dir, "gene_overlap_FALLBACK_148_164_OpenPBTA.csv"),
            "GSE148389_fallback", genes_148_fallback,
            "GSE164677_fallback", genes_164_fallback,
            "OpenPBTA", genes_pbta
        )

        # Plain presence heatmap (binary)
        fig_gene_presence_heatmap(
            {"GSE148389_fallback": genes_148_fallback,
             "GSE164677_fallback": genes_164_fallback,
             "OpenPBTA": genes_pbta},
            os.path.join(fb_dir, "heatmap_presence_FALLBACK_148_164_OpenPBTA.png"),
            pdf, title="Gene presence (FALLBACK): 148 vs 164 vs OpenPBTA",
            limit_top=args.limit_genes_heatmap if args.limit_genes_heatmap>0 else None
        )

        # Group-labeled presence heatmap
        genesets_by_group_fallback = {}
        genesets_by_group_fallback.update(_presence_sets_by_group(g148_fallback))
        genesets_by_group_fallback.update(_presence_sets_by_group(g164_fallback))
        genesets_by_group_fallback.update(_presence_sets_by_group(openpbta_group_gene_counts()))
        fig_gene_presence_by_group_heatmap(
            genesets_by_group_fallback,
            os.path.join(fb_dir, "heatmap_presence_by_group_FALLBACK_148_164_OpenPBTA.png"),
            pdf, title="Gene presence by cohort/group (FALLBACK)"
        )

        # Persist per-group tables
        g148_fallback.to_csv(os.path.join(fb_dir, "per_group_gene_counts_GSE148389_FALLBACK.csv"), index=False)
        g164_fallback.to_csv(os.path.join(fb_dir, "per_group_gene_counts_GSE164677_FALLBACK.csv"), index=False)
        openpbta_group_gene_counts().to_csv(os.path.join(fb_dir, "per_group_gene_counts_OpenPBTA.csv"), index=False)

        # plain heatmap
        fig_gene_presence_heatmap(
            {"GSE148389_fallback": genes_148_fallback,
             "GSE164677_fallback": genes_164_fallback,
             "OpenPBTA": genes_pbta},
            os.path.join(fb_dir, "heatmap_presence_FALLBACK_148_164_OpenPBTA.png"),
            pdf, title="Gene presence (FALLBACK): 148 vs 164 vs OpenPBTA",
            limit_top=args.limit_genes_heatmap if args.limit_genes_heatmap>0 else None
        )
        # group-labeled heatmap
        g148_fallback = gse_group_gene_counts_mode(df, "148", map148, map164, mode="fallback")
        g164_fallback = gse_group_gene_counts_mode(df, "164", map148, map164, mode="fallback")
        gp_fb        = openpbta_group_gene_counts()
        genesets_by_group_fallback = {}
        genesets_by_group_fallback.update(_presence_sets_by_group(g148_fallback))
        genesets_by_group_fallback.update(_presence_sets_by_group(g164_fallback))
        genesets_by_group_fallback.update(_presence_sets_by_group(gp_fb))
        fig_gene_presence_by_group_heatmap(
            genesets_by_group_fallback,
            os.path.join(fb_dir, "heatmap_presence_by_group_FALLBACK_148_164_OpenPBTA.png"),
            pdf, title="Gene presence by cohort/group (FALLBACK)"
        )
        g148_fallback.to_csv(os.path.join(fb_dir, "per_group_gene_counts_GSE148389_FALLBACK.csv"), index=False)
        g164_fallback.to_csv(os.path.join(fb_dir, "per_group_gene_counts_GSE164677_FALLBACK.csv"), index=False)
        gp_fb.to_csv(os.path.join(fb_dir, "per_group_gene_counts_OpenPBTA.csv"), index=False)

        # ============================================
        # NEW: "Fallback" common outputs (pairs where we have pairs; genes for OpenPBTA)
        # ============================================
        print("[info] Building fallback-only common outputs ...")

        # Extract fallback pairs + rich tables for each cohort
        fb_pairs_148, fb_rich_148 = get_fallback_pairs_for_cohort(df, "148", map148, map164)
        fb_pairs_164, fb_rich_164 = get_fallback_pairs_for_cohort(df, "164", map148, map164)
        fb_genes_pbta = genes_from_openpbta_fallback()

        # ---------- (1) 148 vs 164 (pairs) ----------
        out1_dir = os.path.join(args.outdir, "fallback_common_pairs_148_vs_164")
        ensure_dir(out1_dir)

        common_148_164 = sorted(fb_pairs_148 & fb_pairs_164)
        # Figure
        fig_common_pairs_panel(common_148_164, fb_rich_148, fb_rich_164,
                               title="Fallback fusion pairs: common between GSE148389 and GSE164677",
                               out_png=os.path.join(out1_dir, "fallback_common_pairs_148_vs_164.png"), pdf=pdf)

        # Table (rich)
        if common_148_164:
            t148 = fb_rich_148[fb_rich_148["pair"].isin(common_148_164)].copy()
            t164 = fb_rich_164[fb_rich_164["pair"].isin(common_148_164)].copy()
            t148["pair_key"] = t148["geneA"] + "--" + t148["geneB"]
            t164["pair_key"] = t164["geneA"] + "--" + t164["geneB"]
            # merge on pair (geneA/B are sorted)
            # Aggregate cohort-wise to one row per pair per cohort
            a = (t148.groupby(["pair","geneA","geneB"], as_index=False)
                      .agg(n_events_148=("n_events","sum"),
                           n_unique_samples_148=("n_unique_samples","sum"),
                           groups_148=("group_counts","first"),
                           comparisons_148=("comparisons","first")))
            b = (t164.groupby(["pair","geneA","geneB"], as_index=False)
                      .agg(n_events_164=("n_events","sum"),
                           n_unique_samples_164=("n_unique_samples","sum"),
                           groups_164=("group_counts","first"),
                           comparisons_164=("comparisons","first")))
            out_tbl = a.merge(b, on=["pair","geneA","geneB"], how="outer")
            out_tbl["pair_key"] = out_tbl["geneA"] + "--" + out_tbl["geneB"]
            out_tbl = out_tbl[["pair_key","geneA","geneB",
                               "n_events_148","n_unique_samples_148","groups_148","comparisons_148",
                               "n_events_164","n_unique_samples_164","groups_164","comparisons_164"]]
            out_tbl.to_csv(os.path.join(out1_dir, "fallback_common_pairs_148_vs_164.csv"), index=False)
        else:
            pd.DataFrame(columns=["pair_key","geneA","geneB"]).to_csv(
                os.path.join(out1_dir, "fallback_common_pairs_148_vs_164.csv"), index=False
            )

        # ---------- (2) 148 vs 164 vs OpenPBTA (one image) ----------
        out2_dir = os.path.join(args.outdir, "fallback_common_pairs_148_vs_164_vs_OpenPBTA")
        ensure_dir(out2_dir)

        # Rule: keep pairs common to 148&164, then *flag* if geneA and/or geneB appear in PBTA (gene-level)
        pairs_3way = list(common_148_164)
        if pairs_3way:
            df3 = []
            for pa in pairs_3way:
                geneA, geneB = pa
                df3.append({
                    "pair_key": f"{geneA}--{geneB}",
                    "geneA": geneA,
                    "geneB": geneB,
                    "geneA_in_OpenPBTA": int(geneA in fb_genes_pbta),
                    "geneB_in_OpenPBTA": int(geneB in fb_genes_pbta)
                })
            three_tbl = pd.DataFrame(df3)
            three_tbl["any_gene_in_OpenPBTA"] = (three_tbl["geneA_in_OpenPBTA"] | three_tbl["geneB_in_OpenPBTA"]).astype(int)
            three_tbl.to_csv(os.path.join(out2_dir, "fallback_common_pairs_148_164_with_OpenPBTA_flags.csv"), index=False)

            # Image: show only pairs where any gene is present in PBTA, stacked 148/164 bars
            keep = set(three_tbl.loc[three_tbl["any_gene_in_OpenPBTA"]==1, "pair_key"]
                               .str.split("--").apply(tuple))
            keep = {tuple(sorted(k)) for k in keep}
            fig_common_pairs_panel(sorted(keep), fb_rich_148, fb_rich_164,
                                   title="Fallback pairs common to 148&164, with any gene present in OpenPBTA",
                                   out_png=os.path.join(out2_dir, "fallback_common_pairs_148_164_vs_OpenPBTA.png"), pdf=pdf)
        else:
            pd.DataFrame(columns=["pair_key","geneA","geneB","geneA_in_OpenPBTA","geneB_in_OpenPBTA","any_gene_in_OpenPBTA"]).to_csv(
                os.path.join(out2_dir, "fallback_common_pairs_148_164_with_OpenPBTA_flags.csv"), index=False
            )
            fig_common_pairs_panel([], None, None,
                                   title="Fallback pairs common to 148&164, with any gene present in OpenPBTA",
                                   out_png=os.path.join(out2_dir, "fallback_common_pairs_148_164_vs_OpenPBTA.png"), pdf=pdf)

        # ---------- (3) 148 vs OpenPBTA (genes) ----------
        out3_dir = os.path.join(args.outdir, "fallback_common_genes_148_vs_OpenPBTA")
        ensure_dir(out3_dir)
        # Genes from fallback pairs in 148
        genes_148_fb = set([g for p in fb_pairs_148 for g in p])
        common_genes_148_pbta = sorted(genes_148_fb & fb_genes_pbta)
        # figure
        g148_fb_counts = gse_group_gene_counts(df[df.apply(_is_fallback_row, axis=1)], "148", map148, map164)
        fig_common_genes_panel(common_genes_148_pbta, g148_fb_counts, "GSE148389",
                               title="Fallback genes common between GSE148389 and OpenPBTA",
                               out_png=os.path.join(out3_dir, "fallback_common_genes_148_vs_OpenPBTA.png"), pdf=pdf)
        # table (rich): cohort-side counts + OpenPBTA counts
        if common_genes_148_pbta:
            tb = g148_fb_counts[g148_fb_counts["gene"].isin(common_genes_148_pbta)].copy()
            tb_sum = tb.groupby("gene", as_index=False)["count"].sum().rename(columns={"count":"n_events_148"})
            pb = (OPENPBTA_DF[OPENPBTA_DF["gene"].isin(common_genes_148_pbta)]
                            .groupby("gene", as_index=False)["fusion_count"].sum()
                            .rename(columns={"fusion_count":"fusion_count_OpenPBTA"}))
            out_tbl = tb_sum.merge(pb, on="gene", how="left")
            out_tbl.to_csv(os.path.join(out3_dir, "fallback_common_genes_148_vs_OpenPBTA.csv"), index=False)
        else:
            pd.DataFrame(columns=["gene","n_events_148","fusion_count_OpenPBTA"]).to_csv(
                os.path.join(out3_dir, "fallback_common_genes_148_vs_OpenPBTA.csv"), index=False
            )

        # ---------- (4) 164 vs OpenPBTA (genes) ----------
        out4_dir = os.path.join(args.outdir, "fallback_common_genes_164_vs_OpenPBTA")
        ensure_dir(out4_dir)
        genes_164_fb = set([g for p in fb_pairs_164 for g in p])
        common_genes_164_pbta = sorted(genes_164_fb & fb_genes_pbta)

        g164_fb_counts = gse_group_gene_counts(df[df.apply(_is_fallback_row, axis=1)], "164", map148, map164)
        fig_common_genes_panel(common_genes_164_pbta, g164_fb_counts, "GSE164677",
                               title="Fallback genes common between GSE164677 and OpenPBTA",
                               out_png=os.path.join(out4_dir, "fallback_common_genes_164_vs_OpenPBTA.png"), pdf=pdf)

        if common_genes_164_pbta:
            tb = g164_fb_counts[g164_fb_counts["gene"].isin(common_genes_164_pbta)].copy()
            tb_sum = tb.groupby("gene", as_index=False)["count"].sum().rename(columns={"count":"n_events_164"})
            pb = (OPENPBTA_DF[OPENPBTA_DF["gene"].isin(common_genes_164_pbta)]
                            .groupby("gene", as_index=False)["fusion_count"].sum()
                            .rename(columns={"fusion_count":"fusion_count_OpenPBTA"}))
            out_tbl = tb_sum.merge(pb, on="gene", how="left")
            out_tbl.to_csv(os.path.join(out4_dir, "fallback_common_genes_164_vs_OpenPBTA.csv"), index=False)
        else:
            pd.DataFrame(columns=["gene","n_events_164","fusion_count_OpenPBTA"]).to_csv(
                os.path.join(out4_dir, "fallback_common_genes_164_vs_OpenPBTA.csv"), index=False
            )

        # group-labeled presence for genes that belong to the kept common pairs
        if pairs_3way:
            # genes that appear in the kept pairs
            genes_in_kept_pairs = set([g for p in keep for g in p]) if keep else set()
            # build counts restricted to FALLBACK rows
            g148_fb_counts_all = gse_group_gene_counts_mode(df, "148", map148, map164, mode="fallback")
            g164_fb_counts_all = gse_group_gene_counts_mode(df, "164", map148, map164, mode="fallback")
            gp_counts = openpbta_group_gene_counts()
            # filter to our gene universe for clearer plot
            def _filter(df_in):
                if df_in.empty: return df_in
                return df_in[df_in["gene"].isin(genes_in_kept_pairs)]
            genesets_by_group_common = {}
            genesets_by_group_common.update(_presence_sets_by_group(_filter(g148_fb_counts_all)))
            genesets_by_group_common.update(_presence_sets_by_group(_filter(g164_fb_counts_all)))
            genesets_by_group_common.update(_presence_sets_by_group(_filter(gp_counts)))
            fig_gene_presence_by_group_heatmap(
                genesets_by_group_common,
                os.path.join(out2_dir, "heatmap_presence_by_group_FALLBACK_commonpairs_148_164_vs_OpenPBTA.png"),
                pdf, title="Genes from fallback common pairs (148∩164) by cohort/group"
            )

    print(f"Wrote figures to: {args.outdir}")
    print(f"Multi-page PDF: {pdf_path}")
    print("Done.")

if __name__ == "__main__":
    main()
