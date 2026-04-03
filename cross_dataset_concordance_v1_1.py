#!/usr/bin/env python3
"""
Cross-dataset concordance for fusion pairs WITH COORDINATES (tolerance-based).

Compares unordered gene pairs plus coordinates (chr must match; |posA - posB| <= bp_tolerance)
across up to four summary TSVs (from fusion_concordance v3 or v3_1):

 1) Primary(148389) vs Primary(164677)
 2) Fallback(148389) vs Fallback(164677)
 3) Fallback(148389) vs Primary(164677)
 4) Primary(148389) vs Fallback(164677)

This version prints verbose progress and ALWAYS writes output TSVs (even if 0 rows).
"""

import argparse
import os
import sys
import re
from collections import defaultdict

import pandas as pd

def p(msg):
    print(msg, flush=True)

# --------------------------
# Helpers
# --------------------------

def norm_chr(x):
    if x is None:
        return None
    s = str(x).strip()
    if s == "" or s.lower() in ("none","nan"):
        return None
    return re.sub(r'^chr', '', s, flags=re.IGNORECASE)

def safe_int(x):
    try:
        if x is None: return None
        s = str(x).strip()
        if s == "" or s.lower() == "nan": return None
        return int(float(s))
    except Exception:
        return None

def parse_breakpoints_field(s):
    """
    Parse "GENE:CHR:POS|GENE:CHR:POS" into dict {GENE: (chr, pos)}.
    Ignores entries missing CHR or POS.
    """
    res = {}
    if not isinstance(s, str) or s.strip() == "":
        return res
    for token in s.split("|"):
        parts = token.split(":")
        if len(parts) >= 3:
            gene = parts[0].strip()
            chrom = norm_chr(parts[1])
            pos = safe_int(parts[2])
            if gene and chrom is not None and pos is not None:
                res[gene] = (chrom, pos)
    return res

def collect_coords_from_row(row):
    """
    Collect all available (chrom, pos) per gene from the row by reading
    any of the *_breakpoints columns present.
    Returns: dict {gene -> set((chr, pos), ...)}
    """
    coords = defaultdict(set)
    for col in ["arriba_breakpoints", "fi_breakpoints", "cs_breakpoints"]:
        if col in row and pd.notnull(row[col]):
            d = parse_breakpoints_field(row[col])
            for g, bp in d.items():
                coords[g].add(bp)
    return coords

def load_summary(path):
    """
    Load a summary TSV from fusion_concordance v3/v3_1.
    Returns a normalized DataFrame with required columns present.
    """
    if path is None:
        return None
    if not os.path.exists(path):
        p(f"[warn] file not found: {path}")
        return None
    try:
        df = pd.read_csv(path, sep="\t", dtype=str)
    except pd.errors.EmptyDataError:
        p(f"[warn] empty file: {path}")
        return None
    except Exception as e:
        p(f"[error] failed to read {path}: {e}")
        return None

    # minimal required columns
    for c in ["geneA", "geneB"]:
        if c not in df.columns:
            p(f"[warn] {path} missing column {c}; skipping this dataset.")
            return None

    if "sample" not in df.columns:
        df["sample"] = "NA"
    df["geneA"] = df["geneA"].fillna("").astype(str)
    df["geneB"] = df["geneB"].fillna("").astype(str)
    df["sample"] = df["sample"].fillna("NA").astype(str)

    # add missing breakpoint columns if absent
    for col in ["arriba_breakpoints", "fi_breakpoints", "cs_breakpoints"]:
        if col not in df.columns:
            df[col] = None

    # pair key
    df["pair_key"] = df.apply(lambda r: "–".join(sorted([r["geneA"], r["geneB"]])), axis=1)
    return df

def build_dataset_index(df, label):
    """
    Build an index per unordered pair:
      index[pair_key] = {
         'genes': (gA, gB) sorted,
         'samples': set of sample IDs,
         'coords': {gene -> set((chr, pos), ...)},  # union across rows
         'n_rows': number of rows supporting this pair
      }
    """
    idx = {}
    if df is None or df.empty:
        p(f"[info] {label}: no rows to index.")
        return idx

    p(f"[info] {label}: {len(df)} rows; {df['pair_key'].nunique()} unique pairs.")
    for pair_key, sub in df.groupby("pair_key"):
        genes_sorted = tuple(sorted([sub.iloc[0]["geneA"], sub.iloc[0]["geneB"]]))
        samples = set(sub["sample"].dropna().astype(str).tolist())

        # union of coords across all rows for this pair
        coords = defaultdict(set)
        for _, r in sub.iterrows():
            row_coords = collect_coords_from_row(r)
            for g, s in row_coords.items():
                coords[g].update(s)

        idx[pair_key] = {
            "genes": genes_sorted,
            "samples": samples,
            "coords": coords,
            "n_rows": len(sub),
        }
    p(f"[info] {label}: indexed {len(idx)} pairs.")
    return idx

def coords_match_within_tol(setA, setB, bp_tol):
    """
    Given two sets of (chr, pos), return:
      (True/False, best_match_tuple or None, pos_delta or None)
    where best_match_tuple is ((chrA,posA), (chrB,posB))
    and pos_delta = |posA - posB|.
    """
    best = None
    best_delta = None
    for (cA, pA) in setA:
        for (cB, pB) in setB:
            if cA is None or cB is None or pA is None or pB is None:
                continue
            if str(cA) != str(cB):
                continue
            delta = abs(int(pA) - int(pB))
            if delta <= bp_tol:
                if best_delta is None or delta < best_delta:
                    best = ((cA, pA), (cB, pB))
                    best_delta = delta
    if best is None:
        return (False, None, None)
    return (True, best, best_delta)

def compare_two_indices(idxA, idxB, bp_tol, labelA, labelB):
    """
    Compare two dataset indices and return a DataFrame of concordant pairs
    with context and the coordinate matches used.
    """
    rows = []
    intersect_pairs = sorted(set(idxA.keys()) & set(idxB.keys()))
    p(f"[compare] {labelA} vs {labelB}: {len(intersect_pairs)} gene-pair overlaps (prior to coordinate check).")

    for pk in intersect_pairs:
        eA = idxA[pk]; eB = idxB[pk]
        g1, g2 = eA["genes"]  # same as eB['genes']

        # coords per gene (sets)
        sA1 = eA["coords"].get(g1, set()); sA2 = eA["coords"].get(g2, set())
        sB1 = eB["coords"].get(g1, set()); sB2 = eB["coords"].get(g2, set())

        # Both genes must have at least one coord on BOTH datasets
        if not sA1 or not sA2 or not sB1 or not sB2:
            continue

        ok1, best1, d1 = coords_match_within_tol(sA1, sB1, bp_tol)
        ok2, best2, d2 = coords_match_within_tol(sA2, sB2, bp_tol)
        if not (ok1 and ok2):
            continue

        def fmt_set(S):
            return ";".join([f"{c}:{p}" for (c,p) in sorted(S, key=lambda x: (str(x[0]), int(x[1])))])

        def fmt_pair(p):
            if p is None:
                return ""
            (cA, pA), (cB, pB) = p
            return f"{labelA}={cA}:{pA} | {labelB}={cB}:{pB}"

        rows.append({
            "geneA": g1,
            "geneB": g2,
            "pair_key": pk,
            "bp_tolerance": bp_tol,
            "dataset_A": labelA,
            "dataset_B": labelB,
            "samples_in_A": ",".join(sorted(eA["samples"])),
            "samples_in_B": ",".join(sorted(eB["samples"])),
            "n_rows_A": eA["n_rows"],
            "n_rows_B": eB["n_rows"],
            "coords_A_geneA": fmt_set(sA1),
            "coords_A_geneB": fmt_set(sA2),
            "coords_B_geneA": fmt_set(sB1),
            "coords_B_geneB": fmt_set(sB2),
            "matched_coord_geneA": fmt_pair(best1),
            "matched_coord_geneB": fmt_pair(best2),
            "pos_delta_geneA": d1,
            "pos_delta_geneB": d2,
        })

    cols = [
        "geneA","geneB","pair_key","bp_tolerance",
        "dataset_A","dataset_B",
        "samples_in_A","samples_in_B",
        "n_rows_A","n_rows_B",
        "coords_A_geneA","coords_A_geneB",
        "coords_B_geneA","coords_B_geneB",
        "matched_coord_geneA","matched_coord_geneB",
        "pos_delta_geneA","pos_delta_geneB",
    ]
    df = pd.DataFrame(rows, columns=cols).sort_values(["geneA","geneB"]) if rows else pd.DataFrame(columns=cols)
    p(f"[compare] {labelA} vs {labelB}: {len(df)} concordant pairs (after coordinate check).")
    return df

def write_tsv(df, path, label):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    df.to_csv(path, sep="\t", index=False)
    p(f"[write] {label}: wrote {len(df)} rows -> {path}")

# --------------------------
# CLI
# --------------------------

def main():
    ap = argparse.ArgumentParser(description="Concordant fusion pairs BETWEEN datasets (gene + coordinate, tolerance-based).")
    ap.add_argument("--g148-p", help="GSE148389 Primary summary TSV (from v3)")
    ap.add_argument("--g164-p", help="GSE164677 Primary summary TSV (from v3)")
    ap.add_argument("--g148-fb", help="GSE148389 Fallback summary TSV (from v3_1)")
    ap.add_argument("--g164-fb", help="GSE164677 Fallback summary TSV (from v3_1)")
    ap.add_argument("--bp-tol", type=int, default=100, help="Breakpoint tolerance in bp (default: 100)")
    ap.add_argument("--outdir", required=True, help="Output directory for comparison TSVs")
    args = ap.parse_args()

    p("[start] Cross-dataset concordance")
    p(f"  bp_tolerance = {args.bp_tol}")
    p(f"  outdir       = {args.outdir}")

    # Load
    p("[load] Reading inputs…")
    df_148_p  = load_summary(args.g148_p)  if args.g148_p  else None
    df_164_p  = load_summary(args.g164_p)  if args.g164_p  else None
    df_148_fb = load_summary(args.g148_fb) if args.g148_fb else None
    df_164_fb = load_summary(args.g164_fb) if args.g164_fb else None

    # Basic diagnostics
    def diag(name, df):
        if df is None:
            p(f"  - {name}: (missing or unreadable)")
            return
        p(f"  - {name}: rows={len(df)}, unique pairs={df['pair_key'].nunique()}")

        # Warn if no breakpoint columns contain any data
        has_bp = any(df[c].notna().any() for c in ["arriba_breakpoints","fi_breakpoints","cs_breakpoints"])
        if not has_bp:
            p(f"    [warn] {name}: no breakpoint columns have values; coordinate concordance will be impossible.")

    diag("GSE148389_primary", df_148_p)
    diag("GSE164677_primary", df_164_p)
    diag("GSE148389_fallback", df_148_fb)
    diag("GSE164677_fallback", df_164_fb)

    # Build indices
    p("[index] Building per-dataset indices…")
    idx_148_p  = build_dataset_index(df_148_p,  "GSE148389_primary")  if df_148_p  is not None else {}
    idx_164_p  = build_dataset_index(df_164_p,  "GSE164677_primary")  if df_164_p  is not None else {}
    idx_148_fb = build_dataset_index(df_148_fb, "GSE148389_fallback") if df_148_fb is not None else {}
    idx_164_fb = build_dataset_index(df_164_fb, "GSE164677_fallback") if df_164_fb is not None else {}

    # Ensure outdir
    os.makedirs(args.outdir, exist_ok=True)

    # 1) Primary vs Primary
    p("[run] Comparison 1/4: Primary vs Primary")
    df_pp = compare_two_indices(idx_148_p, idx_164_p, args.bp_tol, "GSE148389_primary", "GSE164677_primary")
    write_tsv(df_pp, os.path.join(args.outdir, "concordant_primary_vs_primary.tsv"), "P vs P")

    # 2) Fallback vs Fallback
    p("[run] Comparison 2/4: Fallback vs Fallback")
    df_ff = compare_two_indices(idx_148_fb, idx_164_fb, args.bp_tol, "GSE148389_fallback", "GSE164677_fallback")
    write_tsv(df_ff, os.path.join(args.outdir, "concordant_fallback_vs_fallback.tsv"), "F vs F")

    # 3) Fallback(148) vs Primary(164)
    p("[run] Comparison 3/4: Fallback(148) vs Primary(164)")
    df_fp = compare_two_indices(idx_148_fb, idx_164_p, args.bp_tol, "GSE148389_fallback", "GSE164677_primary")
    write_tsv(df_fp, os.path.join(args.outdir, "concordant_fallback148_vs_primary164.tsv"), "FB(148) vs P(164)")

    # 4) Primary(148) vs Fallback(164)
    p("[run] Comparison 4/4: Primary(148) vs Fallback(164)")
    df_pf = compare_two_indices(idx_148_p, idx_164_fb, args.bp_tol, "GSE148389_primary", "GSE164677_fallback")
    write_tsv(df_pf, os.path.join(args.outdir, "concordant_primary148_vs_fallback164.tsv"), "P(148) vs FB(164)")

    p("[done] All comparisons complete.")

if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        # Catch any unexpected crash and show message
        p(f"[fatal] Unhandled error: {e}")
        sys.exit(1)
