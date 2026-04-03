#!/usr/bin/env python3
import argparse
from pathlib import Path
import sys
import json
import math
from collections import Counter, defaultdict
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")  # headless plotting
import matplotlib.pyplot as plt
from itertools import combinations, product

# ----------------------------
# Helpers
# ----------------------------

ARRIBA_REQUIRED_COLS = [
    "#gene1", "gene2", "strand1(gene/fusion)", "strand2(gene/fusion)",
    "breakpoint1", "breakpoint2", "site1", "site2", "type",
    "split_reads1", "split_reads2", "discordant_mates", "coverage1",
    "coverage2", "confidence", "reading_frame", "tags",
    "retained_protein_domains", "closest_genomic_breakpoint1",
    "closest_genomic_breakpoint2", "gene_id1", "gene_id2",
    "transcript_id1", "transcript_id2", "direction1", "direction2",
    "filters", "fusion_transcript", "peptide_sequence", "read_identifiers"
]

DEFAULT_GROUPS = ["Group3", "Group4", "normal_adult", "normal_pediatric", "SHH", "Unknown"]

def read_arriba_tsv(fp: Path) -> pd.DataFrame:
    # Support .tsv and .tsv.gz transparently
    compression = "gzip" if fp.suffix == ".gz" else None
    df = pd.read_csv(fp, sep="\t", dtype=str, compression=compression)

    # Normalize header variants across Arriba versions
    if "#gene1" not in df.columns and "gene1" in df.columns:
        df.rename(columns={"gene1": "#gene1"}, inplace=True)
    if "gene2" not in df.columns and "#gene2" in df.columns:
        df.rename(columns={"#gene2": "gene2"}, inplace=True)

    # Coerce numeric columns if present
    for col in ["split_reads1", "split_reads2", "discordant_mates", "coverage1", "coverage2"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    # Ensure all expected columns exist (fill if missing)
    for col in ARRIBA_REQUIRED_COLS:
        if col not in df.columns:
            df[col] = np.nan
    return df

def build_keys(df: pd.DataFrame) -> pd.DataFrame:
    df["fusion_key"] = df["#gene1"].astype(str) + "--" + df["gene2"].astype(str)
    df["fusion_key_breakpointed"] = (
        df["#gene1"].astype(str) + "--" + df["gene2"].astype(str) +
        "|" + df["breakpoint1"].astype(str) + "--" + df["breakpoint2"].astype(str)
    )
    df["split_reads_sum"] = df["split_reads1"].fillna(0).astype(float) + df["split_reads2"].fillna(0).astype(float)
    return df

def safe_group_dirs(root: Path, groups: list[str]) -> list[Path]:
    dirs = []
    for g in groups:
        d = root / g
        if d.exists() and d.is_dir():
            dirs.append(d)
    return dirs

def collect_all(root: Path, groups: list[str]) -> pd.DataFrame:
    rows = []
    print(f"[INFO] Scanning root: {root}", file=sys.stderr)
    for gdir in safe_group_dirs(root, groups):
        group = gdir.name
        tsvs = sorted(gdir.glob("*.tsv")) + sorted(gdir.glob("*.tsv.gz"))
        print(f"[INFO] Group '{group}': {len(tsvs)} files", file=sys.stderr)

        if not tsvs:
            print(f"[WARN] Group '{group}' has no .tsv/.tsv.gz files", file=sys.stderr)

        for fp in tsvs:
            try:
                df = read_arriba_tsv(fp)
                n_rows = len(df)
                if n_rows == 0:
                    print(f"[WARN] Empty TSV (header only?) -> {fp}", file=sys.stderr)
                    continue

                df = build_keys(df)

                # Clean sample_id
                name = fp.name
                for suf in (".tsv.gz", ".tsv"):
                    if name.endswith(suf):
                        name = name[: -len(suf)]
                        break

                df["sample_id"] = name
                df["group"] = group
                rows.append(df)
                print(f"[INFO]   + {fp.name}: {n_rows} rows", file=sys.stderr)

            except Exception as e:
                print(f"[WARN] Failed to read {fp}: {e}", file=sys.stderr)

    if not rows:
        print("[ERROR] No readable TSV rows found under supplied groups.", file=sys.stderr)
        return pd.DataFrame(columns=ARRIBA_REQUIRED_COLS + ["fusion_key","fusion_key_breakpointed","split_reads_sum","sample_id","group"])

    out = pd.concat(rows, ignore_index=True)
    for g, gdf in out.groupby("group"):
        print(f"[INFO] Group '{g}': {gdf['sample_id'].nunique()} samples, {len(gdf)} rows", file=sys.stderr)
    return out

def dedup_by_sample_fusion(master: pd.DataFrame, key_col="fusion_key") -> pd.DataFrame:
    sort_cols = ["split_reads_sum","discordant_mates","coverage1","coverage2"]
    for c in sort_cols:
        if c not in master.columns:
            master[c] = np.nan
    return (master
            .sort_values(sort_cols, ascending=False)
            .drop_duplicates(subset=["sample_id", key_col], keep="first"))

def presence_frequency_by_group(sample_fusions: pd.DataFrame, key_col="fusion_key", all_groups=None):
    counts = (sample_fusions
              .groupby([key_col, "group"])["sample_id"]
              .nunique()
              .unstack("group", fill_value=0)
              .sort_index())
    if all_groups is not None:
        for g in all_groups:
            if g not in counts.columns:
                counts[g] = 0
        counts = counts[all_groups]
    presence = (counts > 0).astype(int)
    return presence, counts

def summarize_groups(sample_fusions: pd.DataFrame) -> pd.DataFrame:
    out = []
    for g, gdf in sample_fusions.groupby("group"):
        samples = gdf["sample_id"].nunique()
        unique_fusions = gdf["fusion_key"].nunique()
        conf_counts = gdf["confidence"].fillna("NA").value_counts().to_dict()
        type_counts = gdf["type"].fillna("NA").value_counts().to_dict()
        med_split = gdf["split_reads_sum"].median()
        med_discord = pd.to_numeric(gdf["discordant_mates"], errors="coerce").median()
        med_cov1 = pd.to_numeric(gdf["coverage1"], errors="coerce").median()
        med_cov2 = pd.to_numeric(gdf["coverage2"], errors="coerce").median()
        out.append({
            "group": g,
            "n_samples": samples,
            "n_unique_fusions": unique_fusions,
            "median_split_reads_sum": med_split,
            "median_discordant_mates": med_discord,
            "median_coverage1": med_cov1,
            "median_coverage2": med_cov2,
            "confidence_dist_json": json.dumps(conf_counts, sort_keys=True),
            "type_dist_json": json.dumps(type_counts, sort_keys=True),
        })
    return pd.DataFrame(out).sort_values("group")

def compute_group_sets(sample_fusions: pd.DataFrame) -> dict[str, set]:
    group_sets = {}
    for g, gdf in sample_fusions.groupby("group"):
        group_sets[g] = set(gdf["fusion_key"].unique().tolist())
    return group_sets

def plot_upset(group_sets: dict[str,set], out_png: Path):
    groups = list(group_sets.keys())
    combo_sizes = []
    combos = []
    for r in range(1, len(groups)+1):
        for combo in combinations(groups, r):
            inter = set.intersection(*(group_sets[g] for g in combo)) if combo else set()
            combo_sizes.append(len(inter))
            combos.append(combo)
    order = np.argsort(combo_sizes)[::-1]
    combo_sizes = [combo_sizes[i] for i in order]
    combos = [combos[i] for i in order]
    mat = np.zeros((len(groups), len(combos)), dtype=int)
    for j, combo in enumerate(combos):
        for i, g in enumerate(groups):
            mat[i, j] = 1 if g in combo else 0
    fig = plt.figure(figsize=(max(8, len(combos)*0.4), 6))
    ax_bar = plt.subplot2grid((4,1), (0,0), rowspan=2)
    ax_dot = plt.subplot2grid((4,1), (2,0), rowspan=2, sharex=ax_bar)
    ax_bar.bar(range(len(combos)), combo_sizes)
    ax_bar.set_ylabel("Fusion count in intersection")
    ax_bar.set_title("UpSet-style Intersections of Fusion Sets (by Gene Pair)")
    ax_bar.set_xticks([])
    for i in range(mat.shape[0]):
        y = np.full(mat.shape[1], mat.shape[0]-1 - i)
        ax_dot.scatter(range(mat.shape[1]), y, s=40, marker="o")
        mask = mat[i] == 1
        ax_dot.scatter(np.where(mask)[0], y[mask], s=120, marker="o")
    ax_dot.set_yticks(range(mat.shape[0]))
    ax_dot.set_yticklabels(list(reversed(groups)))
    ax_dot.set_xlabel("Combination index (sorted by size)")
    plt.tight_layout()
    fig.savefig(out_png, dpi=200)
    plt.close(fig)

def plot_heatmap(freq: pd.DataFrame, out_png: Path, top_n: int = 50):
    """
    Heatmap: rows = top recurrent fusions by total samples, cols = groups, values = #samples
    - No gradient decimals; integer ticks 0..max
    - Auto-adjust figure size and margins to avoid clipping
    """
    totals = freq.sum(axis=1).sort_values(ascending=False)
    top = totals.head(top_n).index
    mat = freq.loc[top]

    n_rows, n_cols = mat.shape
    fig_w = max(8, 1.2 * n_cols + 4)
    fig_h = max(4, 0.35 * n_rows + 2)
    fig, ax = plt.subplots(figsize=(fig_w, fig_h), constrained_layout=True)

    im = ax.imshow(mat.values, aspect="auto")

    ax.set_title("Top Recurrent Fusions (by #Samples) across Groups", pad=12)
    ax.set_xticks(range(mat.shape[1]))
    ax.set_xticklabels(mat.columns, rotation=45, ha="right")
    ax.set_yticks(range(mat.shape[0]))
    ax.set_yticklabels(mat.index)

    # --- Integer colorbar ticks ---
    max_val = int(np.nanmax(mat.values))
    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label("#samples with fusion")
    cbar.set_ticks(range(0, max_val + 1))
    cbar.set_ticklabels([str(i) for i in range(0, max_val + 1)])

    # Adjust margins for long y-labels and rotated x-labels
    try:
        maxlab = max(len(str(s)) for s in mat.index)
        left = min(0.55, 0.10 + 0.012 * maxlab)
        bottom = 0.20
        top = 0.92
        right = 0.96
        fig.subplots_adjust(left=left, bottom=bottom, top=top, right=right)
    except Exception:
        pass

    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.close(fig)

# ----------------------------
# Main
# ----------------------------

def main():
    ap = argparse.ArgumentParser(description="Compare Arriba fusion TSVs across groups.")
    ap.add_argument("--root", required=True, help="Root directory containing group subfolders.")
    ap.add_argument("--outdir", required=True, help="Output directory.")
    ap.add_argument("--groups", nargs="+", default=DEFAULT_GROUPS, help="Group folder names to scan.")
    ap.add_argument("--top_n", type=int, default=50, help="Top recurrent fusions to display in heatmap.")
    args = ap.parse_args()

    root = Path(args.root)
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    print("[INFO] Reading fusion TSVs...", file=sys.stderr)
    master = collect_all(root, args.groups)
    if master.empty:
        print("[ERROR] No TSV rows found. Check --root and folder structure.", file=sys.stderr)
        sys.exit(1)

    master_out = outdir / "master_merged.tsv"
    master.to_csv(master_out, sep="\t", index=False)
    print(f"[OK] Wrote {master_out}")

    sample_fusions = dedup_by_sample_fusion(master, key_col="fusion_key")
    presence, freq = presence_frequency_by_group(sample_fusions, key_col="fusion_key", all_groups=args.groups)

    presence_out = outdir / "fusion_presence_by_group.csv"
    freq_out = outdir / "fusion_frequency_by_group.csv"
    presence.to_csv(presence_out)
    freq.to_csv(freq_out)
    print(f"[OK] Wrote {presence_out}")
    print(f"[OK] Wrote {freq_out}")

    summary = summarize_groups(sample_fusions)
    summary_out = outdir / "group_summary.csv"
    summary.to_csv(summary_out, index=False)
    print(f"[OK] Wrote {summary_out}")

    group_sets = compute_group_sets(sample_fusions)
    upset_png = outdir / "upset_groups.png"
    plot_upset(group_sets, upset_png)
    print(f"[OK] Wrote {upset_png}")

    heatmap_png = outdir / "fusion_heatmap.png"
    plot_heatmap(freq, heatmap_png, top_n=args.top_n)
    print(f"[OK] Wrote {heatmap_png}")

    readme = outdir / "README.txt"
    readme.write_text(
        "Outputs:\n"
        f"- {master_out.name}: merged Arriba rows (+ sample_id, group, fusion keys)\n"
        f"- {presence_out.name}: 0/1 presence matrix (fusions × groups)\n"
        f"- {freq_out.name}: #samples frequency matrix (fusions × groups)\n"
        f"- {summary_out.name}: per-group stats (counts, distributions, medians)\n"
        f"- {upset_png.name}: UpSet-style intersections of fusion sets\n"
        f"- {heatmap_png.name}: Heatmap of top recurrent fusions across groups\n"
        "\nNotes:\n"
        "- Fusion identity is defined by gene pair (fusion_key = '#gene1--gene2').\n"
        "- If you need breakpoint-specific comparisons, pivot on 'fusion_key_breakpointed'.\n"
        "- Evidence strength per row uses split_reads_sum = split_reads1 + split_reads2.\n"
    )
    print(f"[OK] Wrote {readme}")

if __name__ == "__main__":
    main()
