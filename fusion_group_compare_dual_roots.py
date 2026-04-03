#!/usr/bin/env python3
import argparse
from pathlib import Path
import sys
import json
import re
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")  # headless plotting
import matplotlib.pyplot as plt
from itertools import combinations

# ----------------------------
# Common schema (Arriba-like)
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

# ----------------------------
# IO helpers
# ----------------------------
def _read_tsv_generic(fp: Path) -> pd.DataFrame:
    compression = "gzip" if fp.suffix == ".gz" else None
    return pd.read_csv(fp, sep="\t", dtype=str, compression=compression)

def _norm_arriba_headers(df: pd.DataFrame) -> pd.DataFrame:
    # Some Arriba versions use gene1/gene2 (no '#')
    if "#gene1" not in df.columns and "gene1" in df.columns:
        df = df.rename(columns={"gene1": "#gene1"})
    if "gene2" not in df.columns and "#gene2" in df.columns:
        df = df.rename(columns={"#gene2": "gene2"})
    return df

def _split_gene_symbol_id(field: str):
    # STAR-Fusion LeftGene/RightGene: SYMBOL^ENSG...
    if pd.isna(field):
        return ".", "."
    parts = str(field).split("^", 1)
    symbol = parts[0] if parts else "."
    gid = parts[1] if len(parts) == 2 else "."
    return symbol, gid

def _parse_breakpoint(bp: str):
    # Expect "chr:pos:strand" (STAR-Fusion) OR "chr:pos" (Arriba)
    if pd.isna(bp):
        return ".", ".", "."
    s = str(bp)
    if s.count(":") >= 2:
        chrom, pos, strand = s.split(":", 2)
        return f"{chrom}:{pos}", strand, s
    elif s.count(":") == 1:
        chrom, pos = s.split(":", 1)
        return f"{chrom}:{pos}", ".", s
    else:
        return s, ".", s

def detect_caller(df: pd.DataFrame) -> str:
    if "#FusionName" in df.columns or "JunctionReadCount" in df.columns or "LeftGene" in df.columns:
        return "starfusion"
    return "arriba"

# ----------------------------
# Normalizers → common schema
# ----------------------------
def normalize_arriba(df: pd.DataFrame) -> pd.DataFrame:
    df = _norm_arriba_headers(df).copy()
    # numeric coercions where present
    for col in ["split_reads1", "split_reads2", "discordant_mates", "coverage1", "coverage2"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    # fill missing expected columns
    for col in ARRIBA_REQUIRED_COLS:
        if col not in df.columns:
            df[col] = np.nan
    return df[ARRIBA_REQUIRED_COLS].copy()

def normalize_starfusion(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)

    # Genes & Ensembl IDs
    g1, g1id = zip(*df.get("LeftGene", pd.Series(["."]*len(df))).map(_split_gene_symbol_id))
    g2, g2id = zip(*df.get("RightGene", pd.Series(["."]*len(df))).map(_split_gene_symbol_id))
    out["#gene1"] = list(g1)
    out["gene2"] = list(g2)
    out["gene_id1"] = list(g1id)
    out["gene_id2"] = list(g2id)

    # Breakpoints & strands
    bp1, strand1, _ = zip(*df.get("LeftBreakpoint", pd.Series(["."]*len(df))).map(_parse_breakpoint))
    bp2, strand2, _ = zip(*df.get("RightBreakpoint", pd.Series(["."]*len(df))).map(_parse_breakpoint))
    out["breakpoint1"] = list(bp1)
    out["breakpoint2"] = list(bp2)
    out["strand1(gene/fusion)"] = list(strand1)
    out["strand2(gene/fusion)"] = list(strand2)

    # Evidence counts
    jrc = pd.to_numeric(df.get("JunctionReadCount", pd.Series(["0"]*len(df))), errors="coerce")
    sfc = pd.to_numeric(df.get("SpanningFragCount", pd.Series(["0"]*len(df))), errors="coerce")
    out["split_reads1"] = jrc
    out["split_reads2"] = sfc
    out["discordant_mates"] = sfc  # proxy
    out["coverage1"] = np.nan
    out["coverage2"] = np.nan

    # Type & confidence
    ann = df.get("annots", pd.Series(["."]*len(df))).fillna(".").astype(str)
    typ = ann.str.extract(r'^\s*"?([A-Z_]+)')[0]
    typ = typ.fillna(df.get("SpliceType", pd.Series(["."]*len(df))))
    out["type"] = typ.fillna(".")

    las = df.get("LargeAnchorSupport", pd.Series(["."]*len(df))).fillna(".").astype(str)
    conf = np.where(las.str.contains("YES", case=False), "high",
            np.where(las.str.contains("JUNCTION|SPLICE", case=False), "medium", "low"))
    out["confidence"] = conf

    # Remaining fields not provided by STAR-Fusion
    out["site1"] = "."
    out["site2"] = "."
    out["reading_frame"] = "."
    out["tags"] = df.get("SpliceType", ".")
    out["retained_protein_domains"] = "."
    out["closest_genomic_breakpoint1"] = "."
    out["closest_genomic_breakpoint2"] = "."
    out["transcript_id1"] = "."
    out["transcript_id2"] = "."
    out["direction1"] = "."
    out["direction2"] = "."
    out["filters"] = "."
    out["fusion_transcript"] = "."
    out["peptide_sequence"] = "."

    jr = df.get("JunctionReads", pd.Series(["."]*len(df))).fillna(".").astype(str)
    sf = df.get("SpanningFrags", pd.Series(["."]*len(df))).fillna(".").astype(str)
    out["read_identifiers"] = [
        "." if (a == "." and b == ".") else (a if b == "." else (b if a == "." else a + "," + b))
        for a, b in zip(jr, sf)
    ]

    for col in ARRIBA_REQUIRED_COLS:
        if col not in out.columns:
            out[col] = np.nan
    return out[ARRIBA_REQUIRED_COLS].copy()

# ----------------------------
# Build keys and collection
# ----------------------------
def build_keys(df: pd.DataFrame) -> pd.DataFrame:
    df["fusion_key"] = df["#gene1"].astype(str) + "--" + df["gene2"].astype(str)
    df["fusion_key_breakpointed"] = (
        df["#gene1"].astype(str) + "--" + df["gene2"].astype(str) +
        "|" + df["breakpoint1"].astype(str) + "--" + df["breakpoint2"].astype(str)
    )
    s1 = pd.to_numeric(df["split_reads1"], errors="coerce").fillna(0)
    s2 = pd.to_numeric(df["split_reads2"], errors="coerce").fillna(0)
    df["split_reads_sum"] = s1 + s2
    return df

def safe_group_dirs(root: Path, groups: list[str]) -> list[Path]:
    if root is None:
        return []
    return [root / g for g in groups if (root / g).exists() and (root / g).is_dir()]

def collect_from_root(root: Path, groups: list[str], caller_hint: str|None, prefix_sample: bool) -> list[pd.DataFrame]:
    """Collect all TSVs from one root (Arriba OR STAR-Fusion), normalize, and return list of DataFrames."""
    if root is None:
        return []
    rows = []
    print(f"[INFO] Scanning root: {root}", file=sys.stderr)
    for gdir in safe_group_dirs(root, groups):
        group = gdir.name
        files = sorted(gdir.glob("*.tsv")) + sorted(gdir.glob("*.tsv.gz"))
        print(f"[INFO] Group '{group}' under {root.name}: {len(files)} files", file=sys.stderr)
        if not files:
            print(f"[WARN] Group '{group}' has no .tsv/.tsv.gz files", file=sys.stderr)

        for fp in files:
            try:
                raw = _read_tsv_generic(fp)
                caller = caller_hint or detect_caller(raw)
                if len(raw) == 0:
                    print(f"[WARN] Empty TSV (header only?) -> {fp}", file=sys.stderr)
                    continue

                if caller == "starfusion":
                    df = normalize_starfusion(raw)
                else:
                    df = normalize_arriba(raw)

                df = build_keys(df)

                # sample_id from filename (strip .tsv/.tsv.gz); prefix to avoid collisions
                name = fp.name
                for suf in (".tsv.gz", ".tsv"):
                    if name.endswith(suf):
                        name = name[: -len(suf)]
                        break
                sample_id = f"{caller}:{name}" if prefix_sample else name

                df["sample_id"] = sample_id
                df["group"] = group
                df["caller"] = caller
                rows.append(df)
                print(f"[INFO]   + {fp.name}: {len(raw)} rows [{caller}]", file=sys.stderr)

            except Exception as e:
                print(f"[WARN] Failed to read {fp}: {e}", file=sys.stderr)

    return rows

# ----------------------------
# Downstream analytics
# ----------------------------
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
    return {g: set(gdf["fusion_key"].unique().tolist())
            for g, gdf in sample_fusions.groupby("group")}

def plot_upset(group_sets: dict[str,set], out_png: Path):
    groups = list(group_sets.keys())
    combo_sizes, combos = [], []
    for r in range(1, len(groups)+1):
        for combo in combinations(groups, r):
            inter = set.intersection(*(group_sets[g] for g in combo)) if combo else set()
            combo_sizes.append(len(inter)); combos.append(combo)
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
    ax_dot.set_yticks(range(mat.shape[0])); ax_dot.set_yticklabels(list(reversed(groups)))
    ax_dot.set_xlabel("Combination index (sorted by size)")
    fig.savefig(out_png, dpi=200, bbox_inches="tight"); plt.close(fig)

def plot_heatmap(freq: pd.DataFrame, out_png: Path, top_n: int = 50):
    totals = freq.sum(axis=1).sort_values(ascending=False)
    top = totals.head(top_n).index
    mat = freq.loc[top]
    n_rows, n_cols = mat.shape
    fig_w = max(8, 1.2 * n_cols + 4)
    fig_h = max(4, 0.35 * n_rows + 2)
    fig, ax = plt.subplots(figsize=(fig_w, fig_h), constrained_layout=True)
    im = ax.imshow(mat.values, aspect="auto")
    ax.set_title("Top Recurrent Fusions (by #Samples) across Groups", pad=12)
    ax.set_xticks(range(mat.shape[1])); ax.set_xticklabels(mat.columns, rotation=45, ha="right")
    ax.set_yticks(range(mat.shape[0])); ax.set_yticklabels(mat.index)
    max_val = int(np.nanmax(mat.values)) if mat.size else 0
    cbar = fig.colorbar(im, ax=ax); cbar.set_label("#samples with fusion")
    cbar.set_ticks(range(0, max_val + 1)); cbar.set_ticklabels([str(i) for i in range(0, max_val + 1)])
    try:
        maxlab = max(len(str(s)) for s in mat.index)
        left = min(0.55, 0.10 + 0.012 * maxlab); bottom = 0.20
        fig.subplots_adjust(left=left, bottom=bottom, top=0.92, right=0.96)
    except Exception:
        pass
    fig.savefig(out_png, dpi=300, bbox_inches="tight"); plt.close(fig)

# ----------------------------
# Main
# ----------------------------
def main():
    ap = argparse.ArgumentParser(description="Compare fusion TSVs across groups (Arriba and/or STAR-Fusion in separate roots).")
    ap.add_argument("--arriba-root", help="Root containing group subfolders with Arriba outputs.")
    ap.add_argument("--starfusion-root", help="Root containing group subfolders with STAR-Fusion outputs.")
    ap.add_argument("--outdir", required=True, help="Output directory.")
    ap.add_argument("--groups", nargs="+", default=DEFAULT_GROUPS, help="Group folder names to scan.")
    ap.add_argument("--top_n", type=int, default=50, help="Top recurrent fusions to display in heatmap.")
    ap.add_argument("--no-sample-prefix", action="store_true",
                    help="Do NOT prefix sample_id with caller; by default we prefix with 'arriba:' or 'starfusion:'.")
    args = ap.parse_args()

    if not args.arriba_root and not args.starfusion_root:
        print("[ERROR] Provide at least one of --arriba-root or --starfusion-root.", file=sys.stderr)
        sys.exit(2)

    outdir = Path(args.outdir); outdir.mkdir(parents=True, exist_ok=True)
    prefix_sample = not args.no_sample_prefix

    rows = []
    # Collect from Arriba root
    if args.arriba_root:
        rows += collect_from_root(Path(args.arriba_root), args.groups, caller_hint="arriba", prefix_sample=prefix_sample)
    # Collect from STAR-Fusion root
    if args.starfusion_root:
        rows += collect_from_root(Path(args.starfusion_root), args.groups, caller_hint="starfusion", prefix_sample=prefix_sample)

    if not rows:
        print("[ERROR] No readable TSV rows found under supplied roots.", file=sys.stderr)
        sys.exit(1)

    master = pd.concat(rows, ignore_index=True)

    # Save merged raw-normalized table
    master_out = outdir / "master_merged.tsv"
    master.to_csv(master_out, sep="\t", index=False)
    print(f"[OK] Wrote {master_out}")

    # Dedup at sample × fusion
    sample_fusions = (master
                      .sort_values(["split_reads_sum","discordant_mates","coverage1","coverage2"], ascending=False)
                      .drop_duplicates(subset=["sample_id", "fusion_key"], keep="first"))

    # Presence & frequency
    presence, freq = presence_frequency_by_group(sample_fusions, key_col="fusion_key", all_groups=args.groups)
    presence_out = outdir / "fusion_presence_by_group.csv"
    freq_out = outdir / "fusion_frequency_by_group.csv"
    presence.to_csv(presence_out); freq.to_csv(freq_out)
    print(f"[OK] Wrote {presence_out}"); print(f"[OK] Wrote {freq_out}")

    # Group-wise summary
    summary = summarize_groups(sample_fusions)
    summary_out = outdir / "group_summary.csv"; summary.to_csv(summary_out, index=False)
    print(f"[OK] Wrote {summary_out}")

    # UpSet + Heatmap
    upset_png = outdir / "upset_groups.png"; plot_upset(compute_group_sets(sample_fusions), upset_png)
    print(f"[OK] Wrote {upset_png}")
    heatmap_png = outdir / "fusion_heatmap.png"; plot_heatmap(freq, heatmap_png, top_n=args.top_n)
    print(f"[OK] Wrote {heatmap_png}")

    # README
    readme = outdir / "README.txt"
    readme.write_text(
        "Outputs:\n"
        f"- {master_out.name}: merged normalized rows (+ sample_id, group, caller, fusion keys)\n"
        f"- {presence_out.name}: 0/1 presence matrix (fusions × groups)\n"
        f"- {freq_out.name}: #samples frequency matrix (fusions × groups)\n"
        f"- {summary_out.name}: per-group stats (counts, distributions, medians)\n"
        f"- {upset_png.name}: UpSet-style intersections of fusion sets\n"
        f"- {heatmap_png.name}: Heatmap of top recurrent fusions across groups\n"
        "\nNotes:\n"
        "- Pass --arriba-root and/or --starfusion-root; script merges both.\n"
        "- fusion_key = '#gene1--gene2'; fusion_key_breakpointed adds '|breakpoint1--breakpoint2'.\n"
        "- split_reads_sum = split_reads1 + split_reads2 (STAR-Fusion: Junction + Spanning counts).\n"
        "- STAR-Fusion 'confidence' is derived heuristically from LargeAnchorSupport.\n"
        "- To avoid sample name collisions across callers, sample_id is prefixed by default (arriba:, starfusion:). Use --no-sample-prefix to disable.\n"
    )
    print(f"[OK] Wrote {readme}")

if __name__ == "__main__":
    main()