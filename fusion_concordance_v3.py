#!/usr/bin/env python3
"""
Find ≥2-tool concordant fusion calls across Arriba, FusionInspector (Star-Fusion),
and ChimeRScope. v3 adds:
 - Richer per-tool columns in the output
 - Batch mode: recursively scan a root directory for sample folders,
   write per-sample outputs, and a combined summary TSV.

Patterns recognized inside each sample folder:
  *.arriba.tsv
  *FusionInspector.fusions.tsv
  *examiner_finalResult.txt

Example (batch):
  python fusion_concordance_v3.py \
    --scan-root /work/.../Fusion_Gene_Analysis \
    --summary-out /work/.../Fusion_Gene_Analysis/concordant_any2_summary.tsv

Example (single):
  python fusion_concordance_v3.py \
    --arriba BT20.arriba.tsv \
    --fusioninspector BT20_finspector.FusionInspector.fusions.tsv \
    --chimerscope BT20_examiner_finalResult.txt \
    --out BT20_concordant_any2.tsv
"""

import argparse
import itertools
import os
import re
import glob
from collections import defaultdict

import pandas as pd

# -----------------------------
# Utilities
# -----------------------------

def norm_chr(x):
    if x is None:
        return None
    return re.sub(r'^chr', '', str(x), flags=re.IGNORECASE)

def safe_int(x):
    try:
        if x is None:
            return None
        s = str(x).strip()
        if s == '' or s.lower() == 'nan':
            return None
        return int(float(s))
    except Exception:
        return None

def parse_bp(s):
    """Parse 'chr:pos' or 'chr:pos:strand' -> (chr, pos:int|None)."""
    if s is None:
        return (None, None)
    parts = str(s).split(':')
    if len(parts) < 2:
        return (None, None)
    chrom = norm_chr(parts[0])
    pos = safe_int(parts[1])
    return (chrom, pos)

def split_genes_field(s):
    """
    Arriba gene fields can contain multiple comma-separated candidates with parentheses
    e.g., 'GBA3(25056),AC097512.1(144516)' -> ['GBA3','AC097512.1']
    """
    if s is None:
        return []
    toks = [t.strip() for t in re.split(r',\s*', str(s)) if t.strip()]
    out = []
    for t in toks:
        t2 = re.sub(r'\(.*?\)', '', t).strip()
        if t2 and t2 != '.':
            out.append(t2)
    seen, uniq = set(), []
    for t in out:
        if t not in seen:
            uniq.append(t); seen.add(t)
    return uniq

# -----------------------------
# Loaders (robust to missing/empty files)
# -----------------------------

def load_arriba(path):
    """
    Read Arriba TSV with commented header line(s). Returns list of normalized records.
    """
    try:
        header = None
        with open(path, 'r', encoding='utf-8', errors='replace') as f:
            for line in f:
                if not line.startswith('#'):
                    break
                candidate = line[1:].rstrip('\n').split('\t')
                if 'gene1' in candidate and 'gene2' in candidate:
                    header = candidate

        df = pd.read_csv(
            path,
            sep='\t',
            comment='#',
            header=None,
            dtype=str
        )
    except FileNotFoundError:
        print(f"[warn] Arriba file not found: {path} — skipping")
        return []
    except pd.errors.EmptyDataError:
        return []
    except Exception as e:
        print(f"[warn] Arriba read error for {path}: {e} — skipping")
        return []

    if df.empty or header is None:
        return []

    # Fix header length if needed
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

        bp1_chr, bp1_pos = parse_bp(r.get('breakpoint1'))
        bp2_chr, bp2_pos = parse_bp(r.get('breakpoint2'))

        support = {
            'split_reads1': r.get('split_reads1'),
            'split_reads2': r.get('split_reads2'),
            'discordant_mates': r.get('discordant_mates'),
            'confidence': r.get('confidence'),
            'type': r.get('type'),
            'reading_frame': r.get('reading_frame'),
            'filters': r.get('filters'),
            'tags': r.get('tags'),
        }

        for g1 in g1_list:
            for g2 in g2_list:
                pair_key = tuple(sorted([g1, g2]))
                recs.append({
                    'source': 'arriba',
                    'pair_key': pair_key,
                    'ordered_pair': (g1, g2),
                    'bp_by_gene': {g1: (bp1_chr, bp1_pos), g2: (bp2_chr, bp2_pos)},
                    'support': support
                })
    return recs

def load_fusioninspector(path):
    """
    Read FusionInspector fusions.tsv.
    Normal path uses Left/Right* columns; fallback parses '#FusionName'.
    """
    try:
        df = pd.read_csv(path, sep='\t', dtype=str)
    except FileNotFoundError:
        print(f"[warn] FusionInspector file not found: {path} — skipping")
        return []
    except pd.errors.EmptyDataError:
        return []
    except Exception as e:
        print(f"[warn] FusionInspector read error for {path}: {e} — skipping")
        return []

    if df.empty:
        return []

    recs = []

    if {'LeftGene','RightGene','LeftBreakpoint','RightBreakpoint'}.issubset(df.columns):
        for _, r in df.iterrows():
            left_symbol  = (r.get('LeftGene') or '').split('^')[0]
            right_symbol = (r.get('RightGene') or '').split('^')[0]
            if not left_symbol or not right_symbol:
                continue
            pair_key = tuple(sorted([left_symbol, right_symbol]))
            bpL_chr, bpL_pos = parse_bp(r.get('LeftBreakpoint'))
            bpR_chr, bpR_pos = parse_bp(r.get('RightBreakpoint'))
            recs.append({
                'source': 'fusioninspector',
                'pair_key': pair_key,
                'ordered_pair': (left_symbol, right_symbol),
                'bp_by_gene': {left_symbol: (bpL_chr, bpL_pos), right_symbol: (bpR_chr, bpR_pos)},
                'support': {
                    'junction_reads': r.get('JunctionReadCount'),
                    'spanning_frags': r.get('SpanningFragCount'),
                    'ffpm': r.get('FFPM'),
                }
            })
        return recs

    # Fallback: only #FusionName present
    fname_col = None
    if '#FusionName' in df.columns:
        fname_col = '#FusionName'
    elif 'FusionName' in df.columns:
        fname_col = 'FusionName'

    if fname_col:
        for _, r in df.iterrows():
            name = (r.get(fname_col) or '').strip()
            if '--' not in name:
                continue
            left_symbol, right_symbol = [x.strip() for x in name.split('--', 1)]
            if not left_symbol or not right_symbol:
                continue
            pair_key = tuple(sorted([left_symbol, right_symbol]))
            recs.append({
                'source': 'fusioninspector',
                'pair_key': pair_key,
                'ordered_pair': (left_symbol, right_symbol),
                'bp_by_gene': {left_symbol: (None, None), right_symbol: (None, None)},
                'support': {}
            })
        return recs

    print("[warn] FusionInspector missing expected columns — skipping")
    return []

def load_chimerscope(path):
    """
    Read ChimeRScope examiner_finalResult.txt (12 columns, no header).
    """
    cols = ["score","count","gene5p","chr5p","pos5p","orient5p","tx5p",
            "gene3p","chr3p","pos3p","orient3p","tx3p"]
    try:
        df = pd.read_csv(
            path,
            sep='\t',
            header=None,
            names=cols,
            usecols=range(len(cols)),
            dtype=str
        )
    except FileNotFoundError:
        print(f"[warn] ChimeRScope file not found: {path} — skipping")
        return []
    except pd.errors.EmptyDataError:
        return []
    except Exception as e:
        print(f"[warn] ChimeRScope read error for {path}: {e} — skipping")
        return []

    if df.empty:
        return []

    if 'gene5p' not in df.columns or 'gene3p' not in df.columns:
        return []

    recs = []
    for _, r in df.iterrows():
        g5, g3 = r.get('gene5p'), r.get('gene3p')
        if not g5 or not g3:
            continue
        pair_key = tuple(sorted([g5, g3]))
        bp5 = (norm_chr(r.get('chr5p')), safe_int(r.get('pos5p')))
        bp3 = (norm_chr(r.get('chr3p')), safe_int(r.get('pos3p')))
        recs.append({
            'source': 'chimerscope',
            'pair_key': pair_key,
            'ordered_pair': (g5, g3),  # explicit 5' -> 3'
            'bp_by_gene': {g5: bp5, g3: bp3},
            'support': {'count': r.get('count'), 'score': r.get('score')}
        })
    return recs

# -----------------------------
# Matching logic
# -----------------------------

def breakpoints_agree(recA, recB, pair_key, tol_bp=100):
    """Check if breakpoints agree within tolerance across two records for the same gene pair."""
    gA, gB = pair_key

    def check(mapping):
        for a, b in mapping:
            bpa = recA['bp_by_gene'].get(a)
            bpb = recB['bp_by_gene'].get(b)
            if not bpa or not bpb:
                return False
            ca, pa = bpa
            cb, pb = bpb
            if ca is None or cb is None or pa is None or pb is None:
                return False
            if norm_chr(ca) != norm_chr(cb):
                return False
            if abs(int(pa) - int(pb)) > tol_bp:
                return False
        return True

    return check([(gA, gA), (gB, gB)]) or check([(gA, gB), (gB, gA)])

BASE_COLUMNS = [
    'sample','folder',
    'geneA','geneB','reported_by','n_tools','bp_agree_within_tol',
]

ARRIBA_COLUMNS = [
    'arriba_ordered','arriba_breakpoints',
    'arriba_split_reads1','arriba_split_reads2',
    'arriba_discordant_mates','arriba_confidence',
    'arriba_type','arriba_reading_frame','arriba_filters','arriba_tags',
]

FI_COLUMNS = [
    'fi_ordered','fi_breakpoints',
    'fi_junction_reads','fi_spanning_frags','fi_ffpm',
]

CS_COLUMNS = [
    'cs_ordered','cs_breakpoints',
    'cs_count','cs_score',
]

RESULT_COLUMNS = BASE_COLUMNS + ARRIBA_COLUMNS + FI_COLUMNS + CS_COLUMNS

def _as_result_df(rows):
    df = pd.DataFrame(rows, columns=RESULT_COLUMNS)
    if not df.empty:
        df = df.sort_values(['sample','n_tools','geneA','geneB'], ascending=[True,False,True,True])
    return df

def _fmt_bp(bp_by_gene):
    if not bp_by_gene:
        return None
    # stable order for readability
    items = []
    for g in sorted(bp_by_gene.keys()):
        c, p = bp_by_gene[g]
        items.append(f"{g}:{c}:{p}")
    return "|".join(items)

def find_concordant(arriba_path=None, fi_path=None, chim_path=None, bp_tol=100, sample='NA', folder=''):
    """
    Return a DataFrame with RESULT_COLUMNS for one sample.
    """
    records = []
    if arriba_path: records += load_arriba(arriba_path)
    if fi_path:     records += load_fusioninspector(fi_path)
    if chim_path:   records += load_chimerscope(chim_path)

    by_pair = defaultdict(list)
    for r in records:
        by_pair[r['pair_key']].append(r)

    rows = []
    for pair_key, recs in by_pair.items():
        sources = sorted({r['source'] for r in recs})
        if len(sources) < 2:
            continue  # need ≥2 distinct tools

        # summarize per source (last record per source wins if multiple)
        per_src = {}
        for r in recs:
            per_src[r['source']] = r

        # breakpoint agreement within tolerance across different sources
        bp_ok = False
        for a, b in itertools.combinations(recs, 2):
            if a['source'] == b['source']:
                continue
            if breakpoints_agree(a, b, pair_key, tol_bp=bp_tol):
                bp_ok = True
                break

        # Build rich row
        gA, gB = pair_key
        row = {
            'sample': sample,
            'folder': folder,
            'geneA': gA, 'geneB': gB,
            'reported_by': ",".join(sources),
            'n_tools': len(sources),
            'bp_agree_within_tol': bp_ok,

            # Arriba
            'arriba_ordered': None,
            'arriba_breakpoints': None,
            'arriba_split_reads1': None,
            'arriba_split_reads2': None,
            'arriba_discordant_mates': None,
            'arriba_confidence': None,
            'arriba_type': None,
            'arriba_reading_frame': None,
            'arriba_filters': None,
            'arriba_tags': None,

            # FusionInspector
            'fi_ordered': None,
            'fi_breakpoints': None,
            'fi_junction_reads': None,
            'fi_spanning_frags': None,
            'fi_ffpm': None,

            # ChimeRScope
            'cs_ordered': None,
            'cs_breakpoints': None,
            'cs_count': None,
            'cs_score': None,
        }

        if 'arriba' in per_src:
            a = per_src['arriba']
            g1, g2 = a['ordered_pair']
            row['arriba_ordered'] = f"{g1}--{g2}"
            row['arriba_breakpoints'] = _fmt_bp(a['bp_by_gene'])
            row['arriba_split_reads1'] = a['support'].get('split_reads1')
            row['arriba_split_reads2'] = a['support'].get('split_reads2')
            row['arriba_discordant_mates'] = a['support'].get('discordant_mates')
            row['arriba_confidence'] = a['support'].get('confidence')
            row['arriba_type'] = a['support'].get('type')
            row['arriba_reading_frame'] = a['support'].get('reading_frame')
            row['arriba_filters'] = a['support'].get('filters')
            row['arriba_tags'] = a['support'].get('tags')

        if 'fusioninspector' in per_src:
            f = per_src['fusioninspector']
            g1, g2 = f['ordered_pair']
            row['fi_ordered'] = f"{g1}--{g2}"
            row['fi_breakpoints'] = _fmt_bp(f['bp_by_gene'])
            row['fi_junction_reads'] = f['support'].get('junction_reads')
            row['fi_spanning_frags'] = f['support'].get('spanning_frags')
            row['fi_ffpm'] = f['support'].get('ffpm')

        if 'chimerscope' in per_src:
            c = per_src['chimerscope']
            g1, g2 = c['ordered_pair']
            row['cs_ordered'] = f"{g1}--{g2}"
            row['cs_breakpoints'] = _fmt_bp(c['bp_by_gene'])
            row['cs_count'] = c['support'].get('count')
            row['cs_score'] = c['support'].get('score')

        rows.append(row)

    return _as_result_df(rows)

# -----------------------------
# Batch scanning
# -----------------------------

def find_tool_files_in_dir(d):
    """
    Return (arriba_path, fi_path, chim_path) from a sample directory by globbing.
    """
    arriba = None
    fi = None
    chim = None

    # Arriba
    candidates = sorted(glob.glob(os.path.join(d, "*arriba.tsv")))
    if candidates:
        arriba = candidates[0]

    # FusionInspector
    # be generous with pattern (some pipelines vary the prefix)
    fi_patterns = [
        "*FusionInspector.fusions.tsv",
        "*finspector.FusionInspector.fusions.tsv"
    ]
    for pat in fi_patterns:
        cands = sorted(glob.glob(os.path.join(d, pat)))
        if cands:
            fi = cands[0]
            break

    # ChimeRScope
    cands = sorted(glob.glob(os.path.join(d, "*examiner_finalResult.txt")))
    if cands:
        chim = cands[0]

    return (arriba, fi, chim)

def scan_and_process(scan_root, summary_out, bp_tol=100):
    """
    Recursively scan scan_root for sample folders, write per-sample TSVs, and
    return combined DataFrame across all samples. Sample name = folder name.
    """
    all_rows = []
    for root, dirs, files in os.walk(scan_root):
        # Only treat directories that contain at least one tool file
        a, f, c = find_tool_files_in_dir(root)
        if not any([a, f, c]):
            continue

        sample = os.path.basename(root.rstrip(os.sep))
        out_path = os.path.join(root, f"{sample}_concordant_any2.tsv")

        df = find_concordant(
            arriba_path=a, fi_path=f, chim_path=c,
            bp_tol=bp_tol, sample=sample, folder=root
        )

        # Write per-sample TSV (headers even if empty)
        df.to_csv(out_path, sep='\t', index=False)
        print(f"[{sample}] wrote: {out_path} (rows: {len(df)})")

        all_rows.append(df)

    if all_rows:
        combined = pd.concat(all_rows, ignore_index=True)
    else:
        combined = pd.DataFrame(columns=RESULT_COLUMNS)

    # Write summary
    combined.to_csv(summary_out, sep='\t', index=False)
    print(f"[summary] wrote: {summary_out} (rows: {len(combined)})")
    return combined

# -----------------------------
# CLI
# -----------------------------

def main():
    ap = argparse.ArgumentParser(
        description="Find ≥2-tool concordant fusion calls across Arriba, FusionInspector, and ChimeRScope. Batch or single."
    )
    # single-sample mode
    ap.add_argument('--arriba', required=False, help="Path to Arriba TSV")
    ap.add_argument('--fusioninspector', required=False, help="Path to FusionInspector fusions.tsv")
    ap.add_argument('--chimerscope', required=False, help="Path to ChimeRScope examiner_finalResult.txt")
    ap.add_argument('--out', required=False, help="Output TSV path for single-sample mode")

    # batch mode
    ap.add_argument('--scan-root', required=False, help="Root directory to recursively scan for sample folders")
    ap.add_argument('--summary-out', required=False, help="Where to write the combined summary TSV (batch mode)")

    # shared
    ap.add_argument('--bp_tol', type=int, default=100, help="Breakpoint tolerance (bp), default 100")

    args = ap.parse_args()

    # Batch mode if --scan-root is provided
    if args.scan_root:
        if not args.summary_out:
            raise SystemExit("ERROR: --summary-out is required when using --scan-root.")
        scan_and_process(args.scan_root, args.summary_out, bp_tol=args.bp_tol)
        return

    # Otherwise single-sample mode
    if not args.out:
        raise SystemExit("ERROR: For single-sample mode, provide --out.")

    df = find_concordant(
        arriba_path=args.arriba,
        fi_path=args.fusioninspector,
        chim_path=args.chimerscope,
        bp_tol=args.bp_tol,
        sample='NA',
        folder=os.path.dirname(os.path.abspath(args.out)) if args.out else ''
    )

    if df.empty:
        print("No ≥2-tool concordant fusions found.")
    else:
        print(df.to_string(index=False))

    df.to_csv(args.out, sep='\t', index=False)
    print(f"Wrote: {args.out}")

if __name__ == "__main__":
    main()
