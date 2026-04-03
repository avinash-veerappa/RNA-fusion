#!/usr/bin/env python3
"""
Enrich cross-dataset concordance TSVs with biological annotations from raw caller outputs.

Inputs:
  - One or more TSVs from cross_dataset_concordance_v1_1.py (via --inputs-dir or repeated --file)
  - Two dataset roots containing per-sample outputs for GSE148389 and GSE164677:
      Each sample directory may contain any of:
        * *arriba.tsv
        * *FusionInspector.fusions.tsv (or *finspector.FusionInspector.fusions.tsv)
        * *examiner_finalResult.txt  (ChimeRScope)

Output:
  - For each input TSV: enriched_*.tsv (adds Arriba/FI/ChimeRScope biology per side A/B)
  - A combined enriched_all.tsv with a 'comparison' column.

Usage:
  python enrich_cross_concordance.py \
    --inputs-dir /path/cross_concordance \
    --root148 /path/GSE148389 \
    --root164 /path/GSE164677 \
    --outdir  /path/cross_enriched
"""

import argparse
import os
import re
import glob
from collections import defaultdict, Counter

import pandas as pd
import numpy as np

# ---------- plumbing ----------

def p(msg):
    print(msg, flush=True)

def ensure_dir(d):
    os.makedirs(d, exist_ok=True)

def as_set_str(s):
    """Compact set to sorted comma-joined string (or '')"""
    if not s:
        return ""
    return ",".join(sorted([str(x) for x in s if str(x).strip() != ""]))

def median_or_none(vals):
    vals = [v for v in vals if v is not None]
    if not vals:
        return None
    return float(np.median(vals))

# ---------- pair key helpers ----------

def pair_key_from_genes(g1, g2):
    return "–".join(sorted([str(g1), str(g2)]))

# ---------- Arriba loader ----------

def split_genes_field(s):
    if s is None:
        return []
    toks = [t.strip() for t in re.split(r',\s*', str(s)) if t.strip()]
    out = []
    for t in toks:
        t2 = re.sub(r'\(.*?\)', '', t).strip()
        if t2 and t2 != '.':
            out.append(t2)
    # unique preserving order
    seen, uniq = set(), []
    for t in out:
        if t not in seen:
            uniq.append(t); seen.add(t)
    return uniq

def safe_int(x):
    try:
        if x is None: return None
        s = str(x).strip()
        if s == "" or s.lower() == "nan": return None
        return int(float(s))
    except Exception:
        return None

def safe_float(x):
    try:
        if x is None: return None
        s = str(x).strip()
        if s == "" or s.lower() == "nan": return None
        return float(s)
    except Exception:
        return None

def load_arriba(path):
    """Return list of records with fields for enrichment keyed by pair_key."""
    # Read header lines beginning with '#'
    header = None
    try:
        with open(path, 'r', encoding='utf-8', errors='replace') as f:
            for line in f:
                if not line.startswith('#'):
                    break
                candidate = line[1:].rstrip('\n').split('\t')
                if 'gene1' in candidate and 'gene2' in candidate:
                    header = candidate
        df = pd.read_csv(path, sep='\t', comment='#', header=None, dtype=str)
    except FileNotFoundError:
        return []
    except pd.errors.EmptyDataError:
        return []
    except Exception:
        return []

    if df.empty or header is None:
        return []

    ncols = df.shape[1]
    if len(header) != ncols:
        if len(header) < ncols:
            header = header + [f'col_{i}' for i in range(len(header), ncols)]
        else:
            header = header[:ncols]
    df.columns = header
    if 'gene1' not in df.columns or 'gene2' not in df.columns:
        return []

    recs = []
    for _, r in df.iterrows():
        g1_list = split_genes_field(r.get('gene1'))
        g2_list = split_genes_field(r.get('gene2'))
        if not g1_list or not g2_list:
            continue
        sup = {
            'type': (r.get('type') or '').strip().lower() if r.get('type') is not None else None,
            'reading_frame': (r.get('reading_frame') or '').strip().lower() if r.get('reading_frame') is not None else None,
            'confidence': (r.get('confidence') or '').strip().lower() if r.get('confidence') is not None else None,
            'split_reads1': safe_int(r.get('split_reads1')),
            'split_reads2': safe_int(r.get('split_reads2')),
            'discordant_mates': safe_int(r.get('discordant_mates')),
            'filters': r.get('filters'),
            'tags': r.get('tags'),
        }
        for g1 in g1_list:
            for g2 in g2_list:
                recs.append({
                    'pair_key': pair_key_from_genes(g1, g2),
                    'ordered': f"{g1}--{g2}",
                    **sup
                })
    return recs

# ---------- FusionInspector loader ----------

def load_fusioninspector(path):
    """Supports both FI native and STAR-Fusion-like outputs."""
    try:
        df = pd.read_csv(path, sep="\t", dtype=str)
    except FileNotFoundError:
        return []
    except pd.errors.EmptyDataError:
        return []
    except Exception:
        return []
    if df.empty:
        return []

    recs = []
    # Mode 1: has LeftGene/RightGene
    if {'LeftGene','RightGene'}.issubset(df.columns):
        for _, r in df.iterrows():
            gL  = (r.get('LeftGene') or '').split('^')[0]
            gR  = (r.get('RightGene') or '').split('^')[0]
            if not gL or not gR:
                continue
            sup = {
                'junction_reads': safe_int(r.get('JunctionReadCount')),
                'spanning_frags': safe_int(r.get('SpanningFragCount')),
                'ffpm': safe_float(r.get('FFPM')),
                # common annotation columns in FusionInspector/FusionAnnotator outputs
                'annot': r.get('FusionAnnotator') or r.get('annots') or r.get('ANNOTATIONS') or None,
                'frame': (r.get('PROT_FUSION_TYPE') or r.get('Frame') or '').strip().lower() or None,
            }
            recs.append({
                'pair_key': pair_key_from_genes(gL, gR),
                'ordered': f"{gL}--{gR}",
                **sup
            })
        return recs

    # Mode 2: has FusionName
    name_col = '#FusionName' if '#FusionName' in df.columns else ('FusionName' if 'FusionName' in df.columns else None)
    if name_col:
        for _, r in df.iterrows():
            name = (r.get(name_col) or '').strip()
            if '--' not in name:
                continue
            gL, gR = [x.strip() for x in name.split('--', 1)]
            sup = {
                'junction_reads': safe_int(r.get('JunctionReadCount')),
                'spanning_frags': safe_int(r.get('SpanningFragCount')),
                'ffpm': safe_float(r.get('FFPM')),
                'annot': r.get('FusionAnnotator') or r.get('annots') or r.get('ANNOTATIONS') or None,
                'frame': (r.get('PROT_FUSION_TYPE') or r.get('Frame') or '').strip().lower() or None,
            }
            recs.append({
                'pair_key': pair_key_from_genes(gL, gR),
                'ordered': f"{gL}--{gR}",
                **sup
            })
        return recs

    return []

# ---------- ChimeRScope loader ----------

def load_chimerscope(path):
    cols = ["score","count","gene5p","chr5p","pos5p","orient5p","tx5p",
            "gene3p","chr3p","pos3p","orient3p","tx3p"]
    try:
        df = pd.read_csv(path, sep="\t", header=None, names=cols, usecols=range(len(cols)), dtype=str)
    except FileNotFoundError:
        return []
    except pd.errors.EmptyDataError:
        return []
    except Exception:
        return []
    if df.empty:
        return []

    recs = []
    for _, r in df.iterrows():
        g5 = r.get('gene5p'); g3 = r.get('gene3p')
        if not g5 or not g3: 
            continue
        recs.append({
            'pair_key': pair_key_from_genes(g5, g3),
            'ordered': f"{g5}--{g3}",
            'score': safe_float(r.get('score')),
            'count': safe_int(r.get('count')),
        })
    return recs

# ---------- Scan dataset roots ----------

def find_tool_files_in_dir(d):
    arriba = None; fi = None; cs = None
    a = sorted(glob.glob(os.path.join(d, "*arriba.tsv")))
    if a: arriba = a[0]
    for pat in ["*FusionInspector.fusions.tsv", "*finspector.FusionInspector.fusions.tsv"]:
        c = sorted(glob.glob(os.path.join(d, pat)))
        if c: fi = c[0]; break
    c = sorted(glob.glob(os.path.join(d, "*examiner_finalResult.txt")))
    if c: cs = c[0]
    return (arriba, fi, cs)

def index_dataset(root_dir, label_for_logs):
    """
    Build per-sample and per-pair indices for one dataset root.
    Returns:
      per_sample: { sample -> { 'arriba': [recs], 'fi': [recs], 'cs': [recs] } }
      per_pair:   { pair_key -> { 'arriba': [recs], 'fi': [recs], 'cs': [recs] } }  (across ALL samples)
    """
    per_sample = {}
    per_pair = defaultdict(lambda: {'arriba':[], 'fi':[], 'cs':[]})

    if not root_dir or not os.path.isdir(root_dir):
        p(f"[warn] dataset root not found: {root_dir}")
        return per_sample, per_pair

    n_samples = 0
    for root, dirs, files in os.walk(root_dir):
        a, f, c = find_tool_files_in_dir(root)
        if not any([a, f, c]):
            continue
        sample = os.path.basename(root.rstrip(os.sep))
        n_samples += 1

        arr = load_arriba(a) if a else []
        fi  = load_fusioninspector(f) if f else []
        cs  = load_chimerscope(c) if c else []

        per_sample[sample] = {'arriba': arr, 'fi': fi, 'cs': cs}

        for rec in arr:
            per_pair[rec['pair_key']]['arriba'].append(rec)
        for rec in fi:
            per_pair[rec['pair_key']]['fi'].append(rec)
        for rec in cs:
            per_pair[rec['pair_key']]['cs'].append(rec)

    p(f"[index] {label_for_logs}: scanned {n_samples} sample dirs, {len(per_pair)} unique pairs indexed")
    return per_sample, per_pair

# ---------- Summaries per side ----------

ONCO_PATTERNS = re.compile(r"(cosmic|oncokb|tcga|known[_-]?fusion|oncogen|driver|clinvar)", re.IGNORECASE)

def summarize_arriba(records):
    if not records: 
        return {}
    type_set = set()
    frame_set = set()
    conf_set = set()
    split_max = []
    disc = []
    tags = set()
    for r in records:
        if r.get('type'): type_set.add(r['type'])
        if r.get('reading_frame'): frame_set.add(r['reading_frame'])
        if r.get('confidence'): conf_set.add(r['confidence'])
        s1 = r.get('split_reads1'); s2 = r.get('split_reads2')
        m = max([x for x in [s1, s2] if x is not None], default=None)
        if m is not None: split_max.append(int(m))
        d = r.get('discordant_mates')
        if d is not None: disc.append(int(d))
        if r.get('tags'):
            for t in str(r['tags']).split(','):
                tags.add(t.strip())
    return {
        'arriba_type_set': as_set_str(type_set),
        'arriba_frame_set': as_set_str(frame_set),
        'arriba_conf_set': as_set_str(conf_set),
        'arriba_split_max_median': median_or_none(split_max),
        'arriba_disc_median': median_or_none(disc),
        'arriba_tags_set': as_set_str(tags),
        'arriba_oncogenic_like': bool(ONCO_PATTERNS.search(",".join(tags))) if tags else False,
    }

def summarize_fi(records):
    if not records:
        return {}
    jr = []; sp = []; ff = []; annot = set(); frame = set()
    for r in records:
        if r.get('junction_reads') is not None: jr.append(int(r['junction_reads']))
        if r.get('spanning_frags') is not None: sp.append(int(r['spanning_frags']))
        if r.get('ffpm') is not None: ff.append(float(r['ffpm']))
        if r.get('annot'):
            for t in str(r['annot']).split(','):
                annot.add(t.strip())
        if r.get('frame'):
            frame.add(r['frame'])
    return {
        'fi_junction_median': median_or_none(jr),
        'fi_spanning_median': median_or_none(sp),
        'fi_ffpm_median': median_or_none(ff),
        'fi_annot_set': as_set_str(annot),
        'fi_frame_set': as_set_str(frame),
        'fi_oncogenic_like': bool(ONCO_PATTERNS.search(",".join(annot))) if annot else False,
    }

def summarize_cs(records):
    if not records:
        return {}
    score = []; count = []
    for r in records:
        if r.get('score') is not None: score.append(float(r['score']))
        if r.get('count') is not None: count.append(int(r['count']))
    return {
        'cs_score_median': median_or_none(score),
        'cs_count_median': median_or_none(count),
    }

def summarize_side(pair_key, per_pair_index):
    """Return combined summary for a given pair_key from a dataset per_pair index."""
    bucket = per_pair_index.get(pair_key, {})
    arr = bucket.get('arriba', [])
    fi  = bucket.get('fi', [])
    cs  = bucket.get('cs', [])

    s_arr = summarize_arriba(arr)
    s_fi  = summarize_fi(fi)
    s_cs  = summarize_cs(cs)

    # side-wide flags
    onc_like = any([s_arr.get('arriba_oncogenic_like'), s_fi.get('fi_oncogenic_like')])

    merged = {}
    merged.update(s_arr); merged.update(s_fi); merged.update(s_cs)
    merged['oncogenic_like'] = onc_like
    return merged

# ---------- Concordance TSV handling ----------

EXPECTED_CC_COLS = [
    "geneA","geneB","pair_key","bp_tolerance",
    "dataset_A","dataset_B","samples_in_A","samples_in_B",
    "n_rows_A","n_rows_B",
    "coords_A_geneA","coords_A_geneB","coords_B_geneA","coords_B_geneB",
    "matched_coord_geneA","matched_coord_geneB",
    "pos_delta_geneA","pos_delta_geneB",
]

def load_cc_file(path):
    df = pd.read_csv(path, sep="\t", dtype=str)
    # coerce deltas to numeric
    for c in ["pos_delta_geneA","pos_delta_geneB"]:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
        else:
            df[c] = np.nan
    # ensure columns
    for c in EXPECTED_CC_COLS:
        if c not in df.columns: df[c] = None
    # label
    df['comparison'] = os.path.basename(path).replace("concordant_", "").replace(".tsv","")
    return df

def gather_cc_inputs(inputs_dir=None, files=None):
    dfs = []
    if files:
        for f in files:
            if os.path.exists(f):
                dfs.append(load_cc_file(f))
    if inputs_dir:
        for name in os.listdir(inputs_dir):
            if name.endswith(".tsv") and name.startswith("concordant_"):
                dfs.append(load_cc_file(os.path.join(inputs_dir, name)))
    if not dfs:
        raise SystemExit("No concordance TSVs found. Provide --inputs-dir or one or more --file.")
    return dfs

# ---------- Main enrichment ----------

def enrich_one_cc_df(cc_df, idx_148_pair, idx_164_pair):
    """
    Add biological summaries for side A and side B depending on which dataset
    label includes '148' vs '164'.
    """
    rows = []
    for _, r in cc_df.iterrows():
        pair_key = r['pair_key']
        dsA = (r['dataset_A'] or '')
        dsB = (r['dataset_B'] or '')

        # pick which per_pair index belongs to A/B
        sideA_index = idx_148_pair if '148' in dsA else idx_164_pair
        sideB_index = idx_148_pair if '148' in dsB else idx_164_pair

        A = summarize_side(pair_key, sideA_index) if sideA_index else {}
        B = summarize_side(pair_key, sideB_index) if sideB_index else {}

        row = dict(r)
        # prefix fields for clarity
        for k, v in A.items():
            row[f"A_{k}"] = v
        for k, v in B.items():
            row[f"B_{k}"] = v

        # convenience rollups
        row['A_any_inframe_like'] = (('in-frame' in str(A.get('arriba_frame_set',''))) or ('inframe' in str(A.get('fi_frame_set',''))))
        row['B_any_inframe_like'] = (('in-frame' in str(B.get('arriba_frame_set',''))) or ('inframe' in str(B.get('fi_frame_set',''))))
        row['oncogenic_like_either_side'] = bool(A.get('oncogenic_like') or B.get('oncogenic_like'))

        rows.append(row)

    return pd.DataFrame(rows, columns=list(rows[0].keys()) if rows else list(cc_df.columns))

# ---------- CLI ----------

def main():
    ap = argparse.ArgumentParser(description="Enrich cross-dataset concordance TSVs with biological annotations from raw fusion-caller outputs.")
    ap.add_argument("--inputs-dir", help="Dir with concordant_*.tsv from cross_dataset_concordance_v1_1.py")
    ap.add_argument("--file", action="append", help="Explicit concordance TSV path (can repeat)")
    ap.add_argument("--root148", required=True, help="Dataset root for GSE148389 (contains per-sample subdirs)")
    ap.add_argument("--root164", required=True, help="Dataset root for GSE164677 (contains per-sample subdirs)")
    ap.add_argument("--outdir", required=True, help="Where to write enriched TSVs")
    args = ap.parse_args()

    ensure_dir(args.outdir)

    p("[load] Reading concordance TSVs…")
    cc_list = gather_cc_inputs(inputs_dir=args.inputs_dir, files=args.file)

    p(f"[index] Building indices for GSE148389 from {args.root148} …")
    _ps148, idx148_pair = index_dataset(args.root148, "GSE148389")

    p(f"[index] Building indices for GSE164677 from {args.root164} …")
    _ps164, idx164_pair = index_dataset(args.root164, "GSE164677")

    enriched_dfs = []
    for cc_df in cc_list:
        if cc_df.empty:
            p(f"[warn] {cc_df['comparison'].iloc[0] if 'comparison' in cc_df.columns and len(cc_df)>0 else 'file'}: empty; writing passthrough.")
            out_path = os.path.join(args.outdir, f"enriched_{cc_df['comparison'].iloc[0] if len(cc_df)>0 else 'unknown'}.tsv")
            cc_df.to_csv(out_path, sep="\t", index=False)
            continue

        comp = cc_df['comparison'].iloc[0]
        p(f"[enrich] {comp}: {len(cc_df)} rows…")
        dfE = enrich_one_cc_df(cc_df, idx148_pair, idx164_pair)

        out_path = os.path.join(args.outdir, f"enriched_{comp}.tsv")
        dfE.to_csv(out_path, sep="\t", index=False)
        p(f"[write] {comp}: wrote {len(dfE)} rows -> {out_path}")
        enriched_dfs.append(dfE)

    if enriched_dfs:
        combined = pd.concat(enriched_dfs, ignore_index=True)
        combined.to_csv(os.path.join(args.outdir, "enriched_all.tsv"), sep="\t", index=False)
        p(f"[done] Wrote combined enriched_all.tsv with {len(combined)} rows")
    else:
        p("[done] No enriched data to combine.")

if __name__ == "__main__":
    main()
