#!/usr/bin/env python3
"""
Find ≥2-tool concordant fusion calls across Arriba, FusionInspector (Star-Fusion),
and ChimeRScope. Robust to:
 - Missing tool files (skips with a warning)
 - Header-only/empty files (quietly contribute zero rows)
 - Arriba's commented header and variable gene lists per side
 - FusionInspector's gene format with '^ENSG...' and chr:pos:strand breakpoints,
   with a fallback for files that only provide '#FusionName'
 - ChimeRScope's headerless 12-col TSV with chr/pos per side

Example:
  python fusion_concordance_v2_1.py \
    --arriba BT20.arriba.tsv \
    --fusioninspector BT20_finspector.FusionInspector.fusions.tsv \
    --chimerscope BT20_examiner_finalResult.txt \
    --bp_tol 100 \
    --out BT20_concordant_any2.tsv
"""

import argparse
import itertools
import re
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
        # capture the actual header line containing 'gene1'/'gene2'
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

    # Align header length to data column count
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

        for g1 in g1_list:
            for g2 in g2_list:
                pair_key = tuple(sorted([g1, g2]))
                recs.append({
                    'source': 'arriba',
                    'pair_key': pair_key,
                    'ordered_pair': (g1, g2),
                    'bp_by_gene': {g1: (bp1_chr, bp1_pos), g2: (bp2_chr, bp2_pos)},
                    'support': {
                        'split_reads1': r.get('split_reads1'),
                        'split_reads2': r.get('split_reads2'),
                        'discordant_mates': r.get('discordant_mates'),
                        'confidence': r.get('confidence'),
                    }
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

    # Preferred: full columns present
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

RESULT_COLUMNS = [
    'geneA','geneB','reported_by','n_tools',
    'arriba_ordered','arriba_breakpoints',
    'fusioninspector_ordered','fusioninspector_breakpoints',
    'chimerscope_ordered','chimerscope_breakpoints',
    'bp_agree_within_tol'
]

def _as_result_df(rows):
    df = pd.DataFrame(rows, columns=RESULT_COLUMNS)
    if not df.empty:
        df = df.sort_values(['n_tools','geneA','geneB'], ascending=[False,True,True])
    return df

def find_concordant(arriba_path=None, fi_path=None, chim_path=None, bp_tol=100):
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

        per_src = {}
        for r in recs:
            g1, g2 = r['ordered_pair']
            bp_str = "|".join([f"{g}:{bp[0]}:{bp[1]}" for g, bp in r['bp_by_gene'].items()])
            per_src[r['source']] = {'ordered': f"{g1}--{g2}", 'bp': bp_str, 'support': r['support']}

        bp_ok = False
        for a, b in itertools.combinations(recs, 2):
            if a['source'] == b['source']:
                continue
            if breakpoints_agree(a, b, pair_key, tol_bp=bp_tol):
                bp_ok = True
                break

        rows.append({
            'geneA': pair_key[0], 'geneB': pair_key[1],
            'reported_by': ",".join(sources), 'n_tools': len(sources),
            'arriba_ordered': per_src.get('arriba', {}).get('ordered'),
            'arriba_breakpoints': per_src.get('arriba', {}).get('bp'),
            'fusioninspector_ordered': per_src.get('fusioninspector', {}).get('ordered'),
            'fusioninspector_breakpoints': per_src.get('fusioninspector', {}).get('bp'),
            'chimerscope_ordered': per_src.get('chimerscope', {}).get('ordered'),
            'chimerscope_breakpoints': per_src.get('chimerscope', {}).get('bp'),
            'bp_agree_within_tol': bp_ok
        })

    return _as_result_df(rows)

# -----------------------------
# CLI
# -----------------------------

def main():
    ap = argparse.ArgumentParser(description="Find ≥2-tool concordant fusion calls across Arriba, FusionInspector, and ChimeRScope.")
    ap.add_argument('--arriba', required=False, help="Path to Arriba TSV (e.g., BT20.arriba.tsv)")
    ap.add_argument('--fusioninspector', required=False, help="Path to FusionInspector fusions.tsv")
    ap.add_argument('--chimerscope', required=False, help="Path to ChimeRScope examiner_finalResult.txt")
    ap.add_argument('--bp_tol', type=int, default=100, help="Breakpoint tolerance in bp (default: 100)")
    ap.add_argument('--out', default='concordant_any2.tsv', help="Output TSV path (default: concordant_any2.tsv)")
    args = ap.parse_args()

    df = find_concordant(args.arriba, args.fusioninspector, args.chimerscope, bp_tol=args.bp_tol)

    if df.empty:
        print("No ≥2-tool concordant fusions found.")
    else:
        print(df.to_string(index=False))

    df.to_csv(args.out, sep='\t', index=False)
    print(f"Wrote: {args.out}")

if __name__ == "__main__":
    main()
