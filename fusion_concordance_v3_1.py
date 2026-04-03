#!/usr/bin/env python3
"""
Find ≥2-tool concordant fusion calls across Arriba, FusionInspector (Star-Fusion),
and ChimeRScope. v3.1 adds:
 - Optional fallback: if a sample has zero ≥2-tool calls, keep high-confidence
   single-tool calls from Arriba or FusionInspector (thresholds configurable).
 - New column: selection_reason = "primary" (≥2 tools) or "fallback_single_tool".

Batch mode scans sample folders and writes per-sample TSVs + a global summary TSV.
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

def safe_float(x):
    try:
        if x is None:
            return None
        s = str(x).strip()
        if s == '' or s.lower() == 'nan':
            return None
        return float(s)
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

def _fmt_bp(bp_by_gene):
    if not bp_by_gene:
        return None
    items = []
    for g in sorted(bp_by_gene.keys()):
        c, p = bp_by_gene[g]
        items.append(f"{g}:{c}:{p}")
    return "|".join(items)

# -----------------------------
# Loaders
# -----------------------------

def load_arriba(path):
    try:
        header = None
        with open(path, 'r', encoding='utf-8', errors='replace') as f:
            for line in f:
                if not line.startswith('#'):
                    break
                candidate = line[1:].rstrip('\n').split('\t')
                if 'gene1' in candidate and 'gene2' in candidate:
                    header = candidate

        df = pd.read_csv(path, sep='\t', comment='#', header=None, dtype=str)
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
            'split_reads1': safe_int(r.get('split_reads1')),
            'split_reads2': safe_int(r.get('split_reads2')),
            'discordant_mates': safe_int(r.get('discordant_mates')),
            'confidence': (r.get('confidence') or '').strip().lower() if r.get('confidence') is not None else None,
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
                    'junction_reads': safe_int(r.get('JunctionReadCount')),
                    'spanning_frags': safe_int(r.get('SpanningFragCount')),
                    'ffpm': safe_float(r.get('FFPM')),
                }
            })
        return recs

    fname_col = '#FusionName' if '#FusionName' in df.columns else ('FusionName' if 'FusionName' in df.columns else None)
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
    cols = ["score","count","gene5p","chr5p","pos5p","orient5p","tx5p",
            "gene3p","chr3p","pos3p","orient3p","tx3p"]
    try:
        df = pd.read_csv(path, sep='\t', header=None, names=cols, usecols=range(len(cols)), dtype=str)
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
            'ordered_pair': (g5, g3),
            'bp_by_gene': {g5: bp5, g3: bp3},
            'support': {'count': safe_int(r.get('count')), 'score': safe_float(r.get('score'))}
        })
    return recs

# -----------------------------
# Matching logic
# -----------------------------

def breakpoints_agree(recA, recB, pair_key, tol_bp=100):
    gA, gB = pair_key
    def check(mapping):
        for a, b in mapping:
            bpa = recA['bp_by_gene'].get(a)
            bpb = recB['bp_by_gene'].get(b)
            if not bpa or not bpb:
                return False
            ca, pa = bpa; cb, pb = bpb
            if ca is None or cb is None or pa is None or pb is None:
                return False
            if norm_chr(ca) != norm_chr(cb):
                return False
            if abs(int(pa) - int(pb)) > tol_bp:
                return False
        return True
    return check([(gA, gA), (gB, gB)]) or check([(gA, gB), (gB, gA)])

BASE_COLUMNS = [
    'sample','folder','selection_reason',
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
        df = df.sort_values(['sample','selection_reason','n_tools','geneA','geneB'],
                            ascending=[True, True, False, True, True])
    return df

def _row_template(sample, folder, pair_key, sources, bp_ok):
    gA, gB = pair_key
    return {
        'sample': sample,
        'folder': folder,
        'selection_reason': 'primary',
        'geneA': gA, 'geneB': gB,
        'reported_by': ",".join(sorted(sources)),
        'n_tools': len(set(sources)),
        'bp_agree_within_tol': bp_ok,
        # prefill Nones for per-tool fields
        **{k: None for k in ARRIBA_COLUMNS + FI_COLUMNS + CS_COLUMNS}
    }

def _apply_arriba_fields(row, rec):
    g1, g2 = rec['ordered_pair']
    row['arriba_ordered'] = f"{g1}--{g2}"
    row['arriba_breakpoints'] = _fmt_bp(rec['bp_by_gene'])
    row['arriba_split_reads1'] = rec['support'].get('split_reads1')
    row['arriba_split_reads2'] = rec['support'].get('split_reads2')
    row['arriba_discordant_mates'] = rec['support'].get('discordant_mates')
    row['arriba_confidence'] = rec['support'].get('confidence')
    row['arriba_type'] = rec['support'].get('type')
    row['arriba_reading_frame'] = rec['support'].get('reading_frame')
    row['arriba_filters'] = rec['support'].get('filters')
    row['arriba_tags'] = rec['support'].get('tags')

def _apply_fi_fields(row, rec):
    g1, g2 = rec['ordered_pair']
    row['fi_ordered'] = f"{g1}--{g2}"
    row['fi_breakpoints'] = _fmt_bp(rec['bp_by_gene'])
    row['fi_junction_reads'] = rec['support'].get('junction_reads')
    row['fi_spanning_frags'] = rec['support'].get('spanning_frags')
    row['fi_ffpm'] = rec['support'].get('ffpm')

def _apply_cs_fields(row, rec):
    g1, g2 = rec['ordered_pair']
    row['cs_ordered'] = f"{g1}--{g2}"
    row['cs_breakpoints'] = _fmt_bp(rec['bp_by_gene'])
    row['cs_count'] = rec['support'].get('count')
    row['cs_score'] = rec['support'].get('score')

def _arriba_passes(rec, allow_conf_set, min_split):
    conf = (rec['support'].get('confidence') or '').strip().lower()
    sr1 = rec['support'].get('split_reads1') or 0
    sr2 = rec['support'].get('split_reads2') or 0
    try:
        sr1 = int(sr1)
        sr2 = int(sr2)
    except Exception:
        sr1 = 0; sr2 = 0
    return (conf in allow_conf_set) and (max(sr1, sr2) >= min_split)

def _fi_passes(rec, min_junction, min_ffpm):
    jr = rec['support'].get('junction_reads')
    f = rec['support'].get('ffpm')
    try:
        jr = int(jr) if jr is not None else 0
    except Exception:
        jr = 0
    try:
        f = float(f) if f is not None else 0.0
    except Exception:
        f = 0.0
    return (jr >= min_junction) and (f >= min_ffpm)

def find_concordant(arriba_path=None, fi_path=None, chim_path=None, bp_tol=100,
                    sample='NA', folder='',
                    fallback_single=False,
                    arriba_allow_conf=('high',),
                    arriba_min_split=1,
                    fi_min_junction=1,
                    fi_min_ffpm=0.0):
    """
    Return DataFrame with RESULT_COLUMNS for one sample.
    Primary: ≥2 tools agree.
    Fallback (optional): if primary yields 0 rows, keep high-confidence Arriba/FI single-tool calls.
    """
    records = []
    if arriba_path: records += load_arriba(arriba_path)
    if fi_path:     records += load_fusioninspector(fi_path)
    if chim_path:   records += load_chimerscope(chim_path)

    by_pair = defaultdict(list)
    by_src_pair = defaultdict(dict)  # {source: {pair_key: rec}}
    for r in records:
        by_pair[r['pair_key']].append(r)
        by_src_pair.setdefault(r['source'], {})[r['pair_key']] = r  # last one wins per source

    rows = []

    # ---- PRIMARY: ≥2 tools ----
    for pair_key, recs in by_pair.items():
        sources = sorted({r['source'] for r in recs})
        if len(sources) < 2:
            continue
        bp_ok = False
        for a, b in itertools.combinations(recs, 2):
            if a['source'] == b['source']:
                continue
            if breakpoints_agree(a, b, pair_key, tol_bp=bp_tol):
                bp_ok = True
                break

        row = _row_template(sample, folder, pair_key, sources, bp_ok)
        per_src = {r['source']: r for r in recs}

        if 'arriba' in per_src:      _apply_arriba_fields(row, per_src['arriba'])
        if 'fusioninspector' in per_src: _apply_fi_fields(row, per_src['fusioninspector'])
        if 'chimerscope' in per_src: _apply_cs_fields(row, per_src['chimerscope'])
        rows.append(row)

    if rows or not fallback_single:
        return _as_result_df(rows)

    # ---- FALLBACK: only if no primary rows ----
    allow_conf_set = set([c.strip().lower() for c in arriba_allow_conf if c.strip()])
    fallback_rows = []

    # Arriba-only passing calls
    for pair_key, rec in by_src_pair.get('arriba', {}).items():
        if _arriba_passes(rec, allow_conf_set, arriba_min_split):
            row = _row_template(sample, folder, pair_key, ['arriba'], bp_ok=False)
            row['selection_reason'] = 'fallback_single_tool'
            _apply_arriba_fields(row, rec)
            fallback_rows.append(row)

    # FI-only passing calls
    for pair_key, rec in by_src_pair.get('fusioninspector', {}).items():
        if _fi_passes(rec, fi_min_junction, fi_min_ffpm):
            row = _row_template(sample, folder, pair_key, ['fusioninspector'], bp_ok=False)
            row['selection_reason'] = 'fallback_single_tool'
            _apply_fi_fields(row, rec)
            fallback_rows.append(row)

    # (Do not include ChimeRScope-only in fallback by design.)

    # Deduplicate in case the same pair appears from both Arriba and FI individually
    if fallback_rows:
        df_fb = pd.DataFrame(fallback_rows)
        df_fb = df_fb.drop_duplicates(subset=['sample','geneA','geneB','reported_by'])
        rows.extend(df_fb.to_dict(orient='records'))

    return _as_result_df(rows)

# -----------------------------
# Batch scanning
# -----------------------------

def find_tool_files_in_dir(d):
    arriba = None; fi = None; chim = None
    a = sorted(glob.glob(os.path.join(d, "*arriba.tsv")))
    if a: arriba = a[0]
    for pat in ["*FusionInspector.fusions.tsv", "*finspector.FusionInspector.fusions.tsv"]:
        c = sorted(glob.glob(os.path.join(d, pat)))
        if c: fi = c[0]; break
    c = sorted(glob.glob(os.path.join(d, "*examiner_finalResult.txt")))
    if c: chim = c[0]
    return (arriba, fi, chim)

def scan_and_process(scan_root, summary_out, bp_tol=100,
                     fallback_single=False,
                     arriba_allow_conf=('high',),
                     arriba_min_split=1,
                     fi_min_junction=1,
                     fi_min_ffpm=0.0):
    all_rows = []
    for root, dirs, files in os.walk(scan_root):
        a, f, c = find_tool_files_in_dir(root)
        if not any([a, f, c]):
            continue
        sample = os.path.basename(root.rstrip(os.sep))
        out_path = os.path.join(root, f"{sample}_concordant_any2.tsv")

        df = find_concordant(
            arriba_path=a, fi_path=f, chim_path=c,
            bp_tol=bp_tol, sample=sample, folder=root,
            fallback_single=fallback_single,
            arriba_allow_conf=arriba_allow_conf,
            arriba_min_split=arriba_min_split,
            fi_min_junction=fi_min_junction,
            fi_min_ffpm=fi_min_ffpm
        )
        df.to_csv(out_path, sep='\t', index=False)
        print(f"[{sample}] wrote: {out_path} (rows: {len(df)})")
        all_rows.append(df)

    combined = pd.concat(all_rows, ignore_index=True) if all_rows else pd.DataFrame(columns=RESULT_COLUMNS)
    combined.to_csv(summary_out, sep='\t', index=False)
    print(f"[summary] wrote: {summary_out} (rows: {len(combined)})")
    return combined

# -----------------------------
# CLI
# -----------------------------

def main():
    ap = argparse.ArgumentParser(description="Concordant fusions across Arriba, FusionInspector, ChimeRScope with optional single-tool fallback.")
    # single-sample mode
    ap.add_argument('--arriba', required=False)
    ap.add_argument('--fusioninspector', required=False)
    ap.add_argument('--chimerscope', required=False)
    ap.add_argument('--out', required=False)

    # batch mode
    ap.add_argument('--scan-root', required=False)
    ap.add_argument('--summary-out', required=False)

    # matching
    ap.add_argument('--bp_tol', type=int, default=100)

    # fallback controls
    ap.add_argument('--fallback-single', action='store_true', help="If no ≥2-tool calls in a sample, keep high-confidence single-tool calls from Arriba/FI.")
    ap.add_argument('--arriba-allow-conf', default='high', help="Comma-separated Arriba confidences to keep in fallback (e.g., 'high,medium').")
    ap.add_argument('--arriba-min-split', type=int, default=1, help="Min split reads (max of split_reads1/2) for Arriba fallback.")
    ap.add_argument('--fi-min-junction', type=int, default=1, help="Min FI JunctionReadCount for fallback.")
    ap.add_argument('--fi-min-ffpm', type=float, default=0.0, help="Min FI FFPM for fallback.")

    args = ap.parse_args()

    allow_conf = tuple([s.strip() for s in args.arriba_allow_conf.split(',') if s.strip()])

    if args.scan_root:
        if not args.summary_out:
            raise SystemExit("ERROR: --summary-out is required with --scan-root.")
        scan_and_process(
            args.scan_root, args.summary_out, bp_tol=args.bp_tol,
            fallback_single=args.fallback_single,
            arriba_allow_conf=allow_conf,
            arriba_min_split=args.arriba_min_split,
            fi_min_junction=args.fi_min_junction,
            fi_min_ffpm=args.fi_min_ffpm
        )
        return

    if not args.out:
        raise SystemExit("ERROR: For single-sample mode, provide --out.")

    df = find_concordant(
        arriba_path=args.arriba,
        fi_path=args.fusioninspector,
        chim_path=args.chimerscope,
        bp_tol=args.bp_tol,
        sample='NA',
        folder=os.path.dirname(os.path.abspath(args.out)) if args.out else '',
        fallback_single=args.fallback_single,
        arriba_allow_conf=allow_conf,
        arriba_min_split=args.arriba_min_split,
        fi_min_junction=args.fi_min_junction,
        fi_min_ffpm=args.fi_min_ffpm
    )

    if df.empty:
        print("No rows.")
    else:
        print(df.to_string(index=False))

    df.to_csv(args.out, sep='\t', index=False)
    print(f"Wrote: {args.out}")

if __name__ == "__main__":
    main()
