#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os, sys, argparse, re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import ListedColormap, BoundaryNorm
import matplotlib.gridspec as gridspec

# Optional extras (handled gracefully if missing)
HAS_VENN = True
try:
    from matplotlib_venn import venn3
except Exception:
    HAS_VENN = False

HAS_UPSET = True
try:
    from upsetplot import from_contents, UpSet
except Exception:
    HAS_UPSET = False

# ------------------------------
# Visual defaults
# ------------------------------
PNG_DPI = 300
GROUP_ORDER = ["WNT", "SHH", "Group3", "Group4", "Normal pediatric", "Normal adult", "UNKNOWN", "Unlabeled"]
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

# Binary heatmap: 0 -> white (absent), 1 -> black (present)
BIN_CMAP = ListedColormap(["white", "black"])
BIN_NORM = BoundaryNorm([0, 0.5, 1], ncolors=BIN_CMAP.N)

# ------------------------------
# Hardcoded cohort sample → group mapping
# (Complete lists provided earlier)
# ------------------------------
GROUP_MAPS = {
    "GSE164677": {
        "HX-3": "Group4", "HX-2": "Group3", "HX5": "SHH", "HX9": "Group4", "HX25": "SHH",
        "BT18": "Group4", "BT19": "Group4", "BT20": "SHH", "BT21": "Group4", "BT21N": "Normal pediatric",
        "BT24": "Group3", "BT25N": "Normal pediatric", "BT25": "SHH", "BT41N": "Normal pediatric",
        "BT48": "Group4", "BT52": "Group4", "HX59": "Group3", "HX60": "SHH", "BT64": "Group4", "HX65": "Group4",
        "HX69": "Group3", "HX71": "SHH", "BT81": "Group3", "BT82": "WNT", "BT83": "SHH", "BT84": "SHH",
        "BT85": "SHH", "BT86": "SHH", "BT87": "Group3", "BT88": "SHH", "BT89N": "Normal pediatric",
        "BT90": "WNT", "BT201": "Group4", "BT202": "Group3", "BT204": "SHH", "BT205": "Group3", "BT206": "Group3",
        "BT207": "Group4", "BT250": "Group4", "BT253": "SHH", "BT254": "SHH", "BT255": "Group4", "BT256": "Group3",
        "BT257": "Group4", "BT265": "Group4", "BT277": "SHH", "BT280": "Group4", "BT282": "WNT", "BT283": "SHH",
        "BT284": "Group4", "BT285": "Group4", "BT287": "Group3", "BT289": "SHH", "BT290": "Group3", "BT292": "Group4",
        "BT293": "SHH", "BT294": "Group3", "BT295": "Group3", "BT296": "WNT", "BT298": "Group3", "BT299": "SHH",
        "BT300": "WNT", "BT303": "WNT"
    },
    "GSE148389": {
        "NC1": "Normal pediatric", "NC13": "Normal pediatric", "NC14": "Normal adult", "NC15": "Normal pediatric",
        "NC16": "Normal pediatric", "NC18": "Normal pediatric", "NC20": "Normal pediatric", "NC21": "Normal pediatric",
        "NC23": "Normal pediatric", "NC24": "Normal pediatric", "NC25": "Normal pediatric", "NC4": "Normal adult",
        "NC5": "Normal adult", "NC6": "Normal adult",
        "Q11": "Group3", "Q15": "Group3", "Q18": "Group3",
        "Q2": "Group4", "Q21": "SHH", "Q22": "SHH", "Q23": "Group4", "Q24": "Group3", "Q25": "Group4",
        "Q26": "Group4", "Q27": "SHH", "Q29": "Group3", "Q3": "Group4", "Q30": "Group4", "Q31": "Group4",
        "Q32": "Group3", "Q33": "Group4", "Q34": "Group3", "Q4": "Group4", "Q5": "SHH", "Q6": "Group4",
        "Q7": "SHH", "Q8": "Group4", "Q37": "SHH", "Q38": "Group4", "Q49": "UNKNOWN"
    }
}

# ------------------------------
# Robust table loader (TSV/CSV/Excel; wrong extensions OK)
# ------------------------------
def _looks_like_excel(path: str) -> bool:
    try:
        with open(path, "rb") as fh:
            return fh.read(4) == b"PK\x03\x04"  # XLSX/ZIP magic
    except Exception:
        return False

def load_table(path: str) -> pd.DataFrame:
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    lower = path.lower()
    # Excel by extension or magic
    if lower.endswith((".xlsx", ".xls")) or _looks_like_excel(path):
        return pd.read_excel(path, engine="openpyxl", dtype=str)
    # Sniffed CSV with multiple encodings
    encodings = ["utf-8", "utf-8-sig", "cp1252", "latin-1"]
    for enc in encodings:
        try:
            return pd.read_csv(path, sep=None, engine="python", dtype=str,
                               encoding=enc, comment="#", skipinitialspace=True)
        except Exception:
            pass
    # Explicit TSV or CSV
    for enc in encodings:
        for sep in ["\t", ","]:
            try:
                return pd.read_csv(path, sep=sep, dtype=str, encoding=enc,
                                   comment="#", skipinitialspace=True)
            except Exception:
                continue
    raise RuntimeError(f"Could not parse table: {path}. Try saving as a clean TSV/CSV/XLSX.")

# ------------------------------
# Caller tagging from filename, unless caller column exists
# ------------------------------
def tag_with_caller(path: str, df: pd.DataFrame) -> pd.DataFrame:
    if "caller" in [c.lower() for c in df.columns]:
        # Keep existing caller column (normalize capitalization)
        cols = {c.lower(): c for c in df.columns}
        if cols.get("caller") != "caller":
            df = df.rename(columns={cols["caller"]: "caller"})
        return df
    base = os.path.basename(path).lower()
    if "arriba" in base:
        df["caller"] = "Arriba"
    elif "fusion" in base or "inspector" in base:
        df["caller"] = "FusionInspector"
    elif "chimer" in base or "scope" in base:
        df["caller"] = "ChimeRScope"
    else:
        df["caller"] = "Unknown"
    return df

# ------------------------------
# Utilities
# ------------------------------
def parse_samples_value(val):
    if pd.isna(val) or val is None:
        return []
    s = str(val).strip()
    if not s:
        return []
    # split on common separators
    parts = re.split(r"[;,| ]+", s)
    return [p for p in (x.strip() for x in parts) if p]

def best_int(val, default=None):
    try:
        return int(val)
    except Exception:
        try:
            return int(float(val))
        except Exception:
            return default

def save_fig_both(fig, png_path, pdf_pages):
    fig.savefig(png_path, dpi=PNG_DPI)
    if pdf_pages is not None:
        pdf_pages.savefig(fig)
    plt.close(fig)

# ------------------------------
# Normalize cohort tables -> long rows
# Output columns: pair_key, geneA, geneB, sample, n_tools, caller
# Accepts per-sample or aggregated "samples"/"samples_in_A/B" shapes
# ------------------------------
def normalize_cohort_rows(dfs_with_paths, cohort_side=None) -> pd.DataFrame:
    records = []
    for path, df in dfs_with_paths:
        df = tag_with_caller(path, df.copy())
        lower = {c.lower(): c for c in df.columns}
        c_pair   = lower.get("pair_key")
        c_a      = lower.get("genea")
        c_b      = lower.get("geneb")
        c_sample = lower.get("sample")
        c_ntools = lower.get("n_tools") or lower.get("support_n") or lower.get("support")

        # aggregated sample list columns
        c_samples_any = (
            lower.get("samples") or
            (lower.get(f"samples_in_{cohort_side.lower()}") if cohort_side else None) or
            lower.get("samples_in_a") or lower.get("samples_in_b")
        )

        # Build pair_key if missing but geneA/geneB present
        if c_pair is None and (c_a is not None and c_b is not None):
            df["pair_key"] = df[c_a].astype(str).fillna("") + "::" + df[c_b].astype(str).fillna("")
            c_pair = "pair_key"

        # CASE 1: per-sample rows
        if c_sample is not None and c_pair is not None:
            for _, r in df.iterrows():
                records.append({
                    "pair_key": str(r[c_pair]),
                    "geneA": (str(r[c_a]) if c_a else str(r[c_pair]).split("::")[0]) if pd.notna(r.get(c_a, "")) else "",
                    "geneB": (str(r[c_b]) if c_b else str(r[c_pair]).split("::")[-1]) if pd.notna(r.get(c_b, "")) else "",
                    "sample": str(r[c_sample]),
                    "n_tools": best_int(r.get(c_ntools), 1) or 1,
                    "caller": str(r.get("caller", "Unknown"))
                })
            continue

        # CASE 2: aggregated rows with sample list
        if c_samples_any is not None and c_pair is not None:
            for _, r in df.iterrows():
                n_sup = best_int(r.get(c_ntools, None), None)
                samps = parse_samples_value(r[c_samples_any])
                for s in samps:
                    records.append({
                        "pair_key": str(r[c_pair]),
                        "geneA": (str(r[c_a]) if c_a else str(r[c_pair]).split("::")[0]) if pd.notna(r.get(c_a, "")) else "",
                        "geneB": (str(r[c_b]) if c_b else str(r[c_pair]).split("::")[-1]) if pd.notna(r.get(c_b, "")) else "",
                        "sample": s,
                        "n_tools": n_sup if n_sup is not None else 1,
                        "caller": str(r.get("caller", "Unknown"))
                    })
            continue
        # else: silently skip shapes we truly can't parse

    if not records:
        return pd.DataFrame(columns=["pair_key","geneA","geneB","sample","n_tools","caller"])
    out = pd.DataFrame.from_records(records)
    # coalesce duplicates by taking max support
    out = (out.groupby(["pair_key","geneA","geneB","sample","caller"], as_index=False)["n_tools"]
             .max())
    return out

# ------------------------------
# Group mapping & sample ordering
# ------------------------------
def load_group_map_from_file(path=None) -> dict:
    if not path:
        return {}
    df = load_table(path)
    cols = {c.lower(): c for c in df.columns}
    sample_col = cols.get("sample") or list(df.columns)[0]
    group_col  = cols.get("group")  or list(df.columns)[1]
    df = df[[sample_col, group_col]].dropna()
    out = {}
    for _, r in df.iterrows():
        s = str(r[sample_col]).strip()
        g = str(r[group_col]).strip()
        if s:
            out[s] = g if g else "Unlabeled"
    return out

def map_samples_to_groups(samples, group_map):
    for s in samples:
        yield s, group_map.get(s, "Unlabeled")

def order_samples_by_groups(samples, group_map):
    buckets = {g: [] for g in GROUP_ORDER}
    for s, g in map_samples_to_groups(sorted(set(samples)), group_map):
        buckets.setdefault(g, []).append(s)
    ordered, groups_for_samples = [], []
    for g in GROUP_ORDER:
        block = sorted(buckets.get(g, []))
        ordered.extend(block)
        groups_for_samples.extend([g]*len(block))
    return ordered, groups_for_samples

# ------------------------------
# Oncoprint (aligned strip; legend bottom row)
# ------------------------------
def fig_oncoprint(df_long, group_map, title, out_png, pdf_pages):
    if df_long.empty:
        fig = plt.figure(figsize=(6, 3), constrained_layout=True)
        ax = fig.add_subplot(111)
        ax.text(0.5, 0.5, "No data after filter", ha="center", va="center"); ax.axis("off")
        return save_fig_both(fig, out_png, pdf_pages)

    samples = df_long["sample"].unique().tolist()
    ordered_samples, ordered_groups = order_samples_by_groups(samples, group_map)
    if not ordered_samples:
        fig = plt.figure(figsize=(6, 3), constrained_layout=True)
        ax = fig.add_subplot(111)
        ax.text(0.5, 0.5, "No samples found", ha="center", va="center"); ax.axis("off")
        return save_fig_both(fig, out_png, pdf_pages)

    S = len(ordered_samples); SIDX = {s:i for i,s in enumerate(ordered_samples)}

    first_rows = (df_long.sort_values(["pair_key"])
                          .drop_duplicates("pair_key", keep="first"))
    pairs = first_rows["pair_key"].tolist()
    pair_labels = [f"{a}–{b}" for a,b in zip(first_rows["geneA"], first_rows["geneB"])]
    P = len(pairs); RIDX = {pk:i for i,pk in enumerate(pairs)}

    mat = np.zeros((P, S), dtype=int)
    for _, r in df_long.iterrows():
        i = RIDX.get(r["pair_key"]); j = SIDX.get(r["sample"])
        if i is not None and j is not None:
            mat[i, j] = 1

    # Layout: heatmap + bottom legend
    W = max(9, 0.22*S); H = max(5.2, 0.34*P)
    fig = plt.figure(figsize=(W, H), constrained_layout=True)
    gs  = gridspec.GridSpec(nrows=2, ncols=1, height_ratios=[1.0, 0.18], figure=fig)

    ax     = fig.add_subplot(gs[0, 0])   # main heatmap
    ax_leg = fig.add_subplot(gs[1, 0])   # legend row

    im = ax.imshow(
    mat,
    aspect="auto",
    interpolation="nearest",
    cmap=BIN_CMAP,
    norm=BIN_NORM,
    )
    ax.set_xlim(-0.5, S-0.5); ax.margins(x=0)
    ax.set_xticks(range(S)); ax.set_xticklabels(ordered_samples, rotation=90)
    ax.set_yticks(range(P)); ax.set_yticklabels(pair_labels)
    ax.set_xlabel("Samples (grouped)"); ax.set_ylabel("Fusion pairs")
    ax.set_title(title)

    cbar = fig.colorbar(im, ax=ax, pad=0.02, ticks=[0, 1])
    cbar.set_label("Presence")
    cbar.ax.set_yticklabels(["0", "1"])   # or ["Absent", "Present"]


    # Top group strip aligned with columns (inset of the heatmap axis)
    idx = np.array([GROUP_ORDER.index(g) if g in GROUP_ORDER else GROUP_ORDER.index("Unlabeled")
                    for g in ordered_groups])[None, :]
    cmap = ListedColormap([GROUP_COLORS[g] for g in GROUP_ORDER])
    strip = ax.inset_axes([0, 1.02, 1, 0.07], zorder=3)
    strip.imshow(idx, aspect="auto", cmap=cmap, interpolation="nearest",
                 vmin=0, vmax=len(GROUP_ORDER)-1, extent=(-0.5, S-0.5, 0, 1))
    strip.set_xlim(-0.5, S-0.5); strip.set_ylim(0,1); strip.axis("off")
    ax.axhline(y=P-0.5, color="black", linewidth=0.6, clip_on=False)

    # Legend (bottom)
    present_groups = [g for g in GROUP_ORDER if g in set(ordered_groups)]
    handles = [plt.Rectangle((0,0),1,1, color=GROUP_COLORS[g]) for g in present_groups]
    ax_leg.axis("off")
    if handles:
        ax_leg.legend(handles, present_groups, title="Groups",
                      loc="center", ncol=min(6, len(handles)), frameon=True)

    return save_fig_both(fig, out_png, pdf_pages)

# ------------------------------
# Per-caller tables
# ------------------------------
def write_caller_tables(df_long: pd.DataFrame, cohort_tag: str, outdir: str):
    for caller in ["Arriba", "FusionInspector", "ChimeRScope", "Unknown"]:
        sub = df_long[df_long["caller"] == caller].copy()
        if sub.empty:
            continue
        out = os.path.join(outdir, f"{cohort_tag}_{caller}_calls.tsv")
        sub.to_csv(out, sep="\t", index=False)
        print(f"[ok] caller table -> {out}")

# ------------------------------
# Venn & Upset utilities
# ------------------------------
def build_calls_by_caller(df_long: pd.DataFrame) -> dict:
    d = {}
    for caller in ["Arriba","FusionInspector","ChimeRScope"]:
        d[caller] = set(df_long[df_long["caller"]==caller]["pair_key"].unique().tolist())
    return d

def write_overlap_tables(calls_dict: dict, cohort_tag: str, n_desc: str, outdir: str):
    # simple sizes
    sizes_path = os.path.join(outdir, f"{cohort_tag}_overlap_sizes_{n_desc}.tsv")
    with open(sizes_path, "w") as fh:
        fh.write("set\tcount\n")
        for k, v in calls_dict.items():
            fh.write(f"{k}\t{len(v)}\n")
    # membership table (pair_key -> membership)
    all_pairs = sorted(set().union(*calls_dict.values()))
    mem_out = os.path.join(outdir, f"{cohort_tag}_overlap_membership_{n_desc}.tsv")
    with open(mem_out, "w") as fh:
        fh.write("pair_key\tArriba\tFusionInspector\tChimeRScope\n")
        for pk in all_pairs:
            fh.write(f"{pk}\t{int(pk in calls_dict['Arriba'])}\t{int(pk in calls_dict['FusionInspector'])}\t{int(pk in calls_dict['ChimeRScope'])}\n")
    print(f"[ok] overlap sizes -> {sizes_path}")
    print(f"[ok] overlap membership -> {mem_out}")

def draw_venn(calls_dict, cohort_tag, n_desc, outdir):
    # Skip if all sets are empty
    if all(len(v) == 0 for v in calls_dict.values()):
        print(f"[warn] Skipping Venn for {cohort_tag} (n={n_desc}) - no calls.")
        return
    fig, ax = plt.subplots(figsize=(5, 5))
    venn3([calls_dict["Arriba"], calls_dict["FusionInspector"], calls_dict["ChimeRScope"]],
          set_labels=("Arriba", "FI", "CS"), ax=ax)
    fig.suptitle(f"{cohort_tag}: Venn (n={n_desc})")
    fig.savefig(os.path.join(outdir, f"{cohort_tag}_venn_{n_desc}.png"), dpi=300)
    plt.close(fig)


def draw_upset(calls_dict, cohort_tag, n_desc, outdir):
    # Skip if all sets are empty
    if all(len(v) == 0 for v in calls_dict.values()):
        print(f"[warn] Skipping Upset for {cohort_tag} (n={n_desc}) - no calls.")
        return
    from upsetplot import from_contents, UpSet
    contents = {k: v for k, v in calls_dict.items() if len(v) > 0}
    upset_data = from_contents(contents)
    upset = UpSet(upset_data, show_counts=True, sort_categories_by=None)
    fig = plt.figure(figsize=(6, 4))
    upset.plot(fig=fig)
    fig.suptitle(f"{cohort_tag}: Upset (n={n_desc})")
    fig.savefig(os.path.join(outdir, f"{cohort_tag}_upset_{n_desc}.png"), dpi=300)
    plt.close(fig)

# ------------------------------
# Main
# ------------------------------
def main():
    ap = argparse.ArgumentParser(
        description="Group-wise oncoprints per cohort for n=1,2,3; plus per-caller tables, Venn, and UpSet."
    )
    ap.add_argument("--tsv", nargs="+", required=True,
                    help="One or more cohort summary TSV/CSV/XLSX files (e.g., primary + fallback) for a SINGLE cohort.")
    ap.add_argument("--group-map", required=False,
                    help="Optional sample→group mapping file (TSV/CSV/XLSX with columns: sample, group).")
    ap.add_argument("--cohort-tag", required=True, help="Short label for titles/filenames (e.g., GSE148389 or GSE164677).")
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--atleast", action="store_true",
                    help="Use 'at least N tools' instead of 'exactly N tools'.")
    args = ap.parse_args()

    os.makedirs(args.outdir, exist_ok=True)

    # Load TSVs and normalize to long format (with caller tagging)
    dfs_with_paths = [(p, load_table(p)) for p in args.tsv]
    df_long = normalize_cohort_rows(dfs_with_paths)  # pair_key,geneA,geneB,sample,n_tools,caller
    if df_long.empty:
        print("[warn] No rows parsed from inputs.", file=sys.stderr)
        return

    # Merge group maps: file map overrides hardcoded; hardcoded used if no file provided.
    gmap_hard = GROUP_MAPS.get(args.cohort_tag, {})
    gmap_file = load_group_map_from_file(args.group_map) if args.group_map else {}
    gmap = {**gmap_hard, **gmap_file}  # file overrides hardcoded

    # Write per-caller tables
    write_caller_tables(df_long, args.cohort_tag, args.outdir)

    # Oncoprints + Venn/UpSet per N
    pdf_path = os.path.join(args.outdir, f"{args.cohort_tag}_oncoprints_by_n.pdf")
    with PdfPages(pdf_path) as pdf:
        for N in (1, 2, 3):
            if args.atleast:
                sub = df_long[df_long["n_tools"].astype(int) >= N].copy()
                n_desc = f"ge_{N}"  # "≥N"
                title = f"{args.cohort_tag}: oncoprint (≥{N} tools)"
                stem  = f"{args.cohort_tag}_oncoprint_atleast{N}.png"
            else:
                sub = df_long[df_long["n_tools"].astype(int) == N].copy()
                n_desc = f"eq_{N}"  # "=N"
                title = f"{args.cohort_tag}: oncoprint (n={N} tools)"
                stem  = f"{args.cohort_tag}_oncoprint_n{N}.png"

            # Oncoprint
            out_png = os.path.join(args.outdir, stem)
            fig_oncoprint(sub, gmap, title, out_png, pdf)

            # Venn / UpSet + overlap TSVs (based on unique pair_keys per caller)
            calls_dict = build_calls_by_caller(sub)
            write_overlap_tables(calls_dict, args.cohort_tag, n_desc, args.outdir)
            draw_venn(calls_dict, args.cohort_tag, n_desc, args.outdir)
            draw_upset(calls_dict, args.cohort_tag, n_desc, args.outdir)

    print(f"[ok] wrote: {pdf_path}")
    print(f"[ok] PNGs and TSVs in: {args.outdir}")

if __name__ == "__main__":
    main()
