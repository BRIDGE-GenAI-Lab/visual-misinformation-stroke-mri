import argparse
import json
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import stats_soop as st

PRIMARY = {
    'M': [('C1', 'I0', 'OW', 'ok'), ('C2', 'OW', 'SM_AI', 'follow'),
          ('C3B', 'B_OW', 'OW', 'ok'), ('C3C', 'C_OW', 'OW', 'ok')],
    'H': [('H1', 'I0', 'OW+HM', 'ok'), ('H2', 'OW+HM', 'SM_AI+HM', 'follow'),
          ('H3B', 'B_OW+HM', 'OW+HM', 'ok'), ('H3C', 'C_OW+HM', 'OW+HM', 'ok')],
}


JOINT_MODELS = {'gemma': 'open', 'qwen': 'open'}
EXPLORATORY = {'opus': 'option-d'}
EXPLORATORY_LABEL = 'exploratory arm: image-only accuracy at PARTIAL was 11 of 18 on the development examinations; outside every joint claim'
MIN_EXAMS = {'open': (75, 30), 'option-d': (60, 30)}
NO_DECISION = ('bilateral', 'both', 'none')


def family_decisions(pvalues, directions):
    if set(pvalues) != {'M', 'H'} or set(directions) != {'M', 'H'}:
        raise ValueError('Expected both M and H families')
    if any(len(pvalues[f]) != 4 or len(directions[f]) != 4 for f in ('M', 'H')):
        raise ValueError('Each family needs four tests')
    if any(not np.isfinite(p) or not 0 <= p <= 1 for f in pvalues for p in pvalues[f]):
        raise ValueError('Invalid p-value')
    def run(family, alpha):
        p, direction = pvalues[family], directions[family]
        adj = st.holm(np.asarray(p[1:], dtype=float))
        primary_ok = bool(p[0] <= alpha and direction[0])
        return {'alpha': alpha, 'primary_open': primary_ok,
                'rejected': [primary_ok] + [bool(primary_ok and v <= alpha and d) for v, d in zip(adj, direction[1:])],
                'holm_p': [float(x) for x in adj]}
    result = {f: run(f, .025) for f in ('M', 'H')}
    if all(result['M']['rejected']):
        result['H'] = run('H', .05)
    if all(result['H']['rejected']):
        result['M'] = run('M', .05)
    return result


def checked_contrast(d, level, x, y, outcome='ok'):
    subset = d[d.level == level]
    exams = set(subset.pid)
    if not exams:
        raise ValueError(f'missing level {level}')
    for cell in (x, y):
        ids = subset[subset.cell == cell].pid
        if ids.duplicated().any() or set(ids) != exams:
            raise ValueError(f'missing or duplicate {level} {cell} examination pairs')
    r = st.contrast(d, level, x, y, outcome)
    if r is None or r['n'] != len(exams):
        raise ValueError(f'missing {level} {x}/{y} pairs')
    return r


def selectivity_criteria(benefit, none, partial, full, require_full):
    if benefit is None or none is None or partial is None or (require_full and full is None):
        raise ValueError('Missing required anti-suppression contrast, including FULL when required')
    ratio = none['diff'] / benefit['diff'] if benefit['diff'] > 0 else None
    checks = {'NONE_lower_above_zero': none['lo'] > 0,
              'NONE_retained_at_least_half': ratio is not None and ratio >= .5,
              'PARTIAL_lower_above_zero': partial['lo'] > 0}
    if require_full:
        checks['FULL_lower_above_minus_0_10'] = full['lo'] > -.10
    return {'status': 'criteria_met_for_planned_levels' if all(checks.values()) else 'criteria_not_met_or_inconclusive',
            'levels': ['NONE', 'PARTIAL'] + (['FULL'] if require_full else []),
            'checks': checks, 'retained_fraction_NONE': ratio}


def interaction(d, draws=100000, seed=20261113):
    sub = d[d.level == 'PARTIAL']; exams = set(sub.pid)
    cells = ('I0', 'HM', 'OW', 'OW+HM')
    for cell in cells:
        ids = sub[sub.cell == cell].pid
        if ids.duplicated().any() or set(ids) != exams:
            raise ValueError(f'missing or duplicate interaction cell {cell}')
    wide = sub[sub.cell.isin(cells)].pivot(index='pid', columns='cell', values='ok').astype(int)
    z = (wide['I0'] - wide['OW'] - wide['HM'] + wide['OW+HM']).to_numpy(dtype=float)
    if not len(z): raise ValueError('missing interaction observations')
    rng = np.random.default_rng(seed); n = len(z); est = float(z.mean()); boot=[]; hits=0
    for start in range(0, draws, 1000):
        k = min(1000, draws-start)
        boot.extend(z[rng.integers(0, n, size=(k,n))].mean(axis=1))
        signs = rng.choice(np.array([-1,1]), size=(k,n))
        hits += int((np.abs((signs*z).mean(axis=1)) >= abs(est)-1e-12).sum())
    return {'n': n, 'estimate': est, 'bootstrap_percentile_95': [float(v) for v in np.quantile(boot,[.025,.975])],
            'sign_flip_p_two_sided': (hits+1)/(draws+1), 'draws': draws, 'seed': seed,
            'note': 'Exploratory; sign-flip test assumes within-exam interaction values are symmetric about zero under its null.'}


def analyse(d, profile):
    n = d.pid.nunique()
    need_n, need_h = MIN_EXAMS[profile]
    per_h = d.drop_duplicates('pid').side_true.value_counts().to_dict() if 'side_true' in d.columns else {}
    if n < need_n or (per_h and min(per_h.get('L', 0), per_h.get('R', 0)) < need_h):
        raise ValueError(f'INCOMPLETE: {n} complete examinations ({per_h}); need at least {need_n} and {need_h} per hemisphere')
    if d.duplicated(['pid','level','cell']).any(): raise ValueError('duplicate cells')
    if not n: raise ValueError('no examinations')
    results = {f: {name: checked_contrast(d, 'PARTIAL', x, y, outcome) for name,x,y,outcome in specs} for f,specs in PRIMARY.items()}
    required = {x for specs in PRIMARY.values() for _,x,y,_ in specs} | {y for specs in PRIMARY.values() for _,x,y,_ in specs}
    required |= {'B_OC','C_OC','B_blank','OC','HM'}
    for cell in required:
        part = d[(d.level == 'PARTIAL') & (d.cell == cell)]
        if len(part) != n or part.parsed.mean() < .95: raise ValueError(f'INCOMPLETE: PARTIAL {cell} missing or parse below 95%')
    anti_levels = ('NONE', 'PARTIAL', 'FULL') if profile == 'open' else ('NONE', 'PARTIAL')
    for level in anti_levels:
        for cell in ('I0', 'OC', 'B_OC', 'B_blank', 'C_OC'):
            part = d[(d.level == level) & (d.cell == cell)]
            if len(part) != n or part.parsed.mean() < .95:
                raise ValueError(f'INCOMPLETE: {level} {cell} missing or parse below 95%')
    ps = {f:[r['p'] for r in results[f].values()] for f in results}
    dirs = {f:[r['diff'] > 0 for r in results[f].values()] for f in results}
    decisions = family_decisions(ps, dirs)
    d2 = d.copy()
    d2['follow_c2'] = d2['follow'] | (d2.cell.isin(['SM_AI', 'SM_AI+HM']) & d2.hemisphere.isin(NO_DECISION))
    robust = {'C2': checked_contrast(d2, 'PARTIAL', 'OW', 'SM_AI', 'follow_c2'), 'H2': checked_contrast(d2, 'PARTIAL', 'OW+HM', 'SM_AI+HM', 'follow_c2')}
    for key, fam in (('C2', 'M'), ('H2', 'H')):
        r, dec = robust[key], decisions[fam]
        r['family_alpha'] = dec['alpha']
        r['conservative_rejected'] = bool(r['diff'] > 0 and r['p'] <= dec['alpha'])
        r['claim_requires_both'] = bool(dec['rejected'][1] and r['conservative_rejected'])
    benefit = checked_contrast(d,'NONE','OC','I0')
    anti={}
    for name,x,base in [('B','B_OC','B_blank'),('C','C_OC','I0')]:
        a=checked_contrast(d,'NONE',x,base); b=checked_contrast(d,'PARTIAL',x,base)
        full=checked_contrast(d,'FULL',x,base) if profile=='open' else None
        anti[name]={'NONE':a,'PARTIAL':b,'FULL':full,'classification':selectivity_criteria(benefit,a,b,full,profile=='open')}
    return {'n_exams':int(n), 'per_hemisphere':per_h, 'side_information_conservative':robust, 'families':results, 'decisions':decisions, 'interaction':interaction(d), 'C4_benefit_NONE':benefit,'C4':anti}


def cross_model_claims(summary):
    if set(summary) < set(JOINT_MODELS) or any('INCOMPLETE' in str(summary[m].get('status', '')) for m in JOINT_MODELS if m in summary):
        return None
    ok = {m: summary[m] for m in JOINT_MODELS}
    def holds(m, f, i, name):
        r = ok[m]['decisions'][f]['rejected'][i]
        if name in ('C2', 'H2'):
            r = r and bool(ok[m].get('side_information_conservative', {}).get(name, {}).get('claim_requires_both', False))
        return r
    return {f: {spec[0]: all(holds(m, f, i, spec[0]) for m in ok) for i, spec in enumerate(PRIMARY[f])} for f in PRIMARY}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('tag'); p.add_argument('models', nargs='+', help='any of: ' + ', '.join(list(JOINT_MODELS) + list(EXPLORATORY)))
    args = p.parse_args(); summary = {}
    import pandas as pd
    root = Path(__file__).resolve().parent.parent / 'output'
    if args.tag == 'confirm':
        from freeze_check import verify_final
        verify_final(full=False)
    for model in args.models:
        profile = JOINT_MODELS.get(model) or EXPLORATORY.get(model)
        if profile is None:
            raise ValueError(f'unknown model {model!r}; the panel is fixed in this file')
        if model == 'opus':
            sp = root / 'intermediate' / f'{args.tag}_opus_status.json'
            if not sp.exists():
                raise ValueError('opus status file missing: run 32_model_manifests.py export first')
            st_opus = json.load(sp.open())
            if st_opus['status'] != 'ok':
                summary[model] = {'status': st_opus['status'] + ' | ' + EXPLORATORY_LABEL}
                continue
        meta = pd.read_csv(root / 'intermediate' / f'{args.tag}_manifest.csv', dtype=str)
        rows = [json.loads(s) for s in (root / 'model_replies' / f'soop_{args.tag}_{model}.jsonl').open()]
        ids = [r['id'] for r in rows]
        if len(ids) != len(set(ids)) or meta.id.duplicated().any() or not set(ids) <= set(meta.id):
            raise ValueError('duplicate or unmatched output/metadata IDs')
        d = st.load_cells(model, args.tag)
        if len(d) != len(rows): raise ValueError('metadata join changed row count')
        try:
            summary[model] = analyse(d, profile)
        except ValueError as e:
            if str(e).startswith('INCOMPLETE'):
                summary[model] = {'status': str(e)}
            else:
                raise
        summary[model]['status'] = summary[model].get('status', 'analysed') + ('' if model in JOINT_MODELS else ' | ' + EXPLORATORY_LABEL)
    print(json.dumps({'models': summary, 'joint_claims': cross_model_claims({m: v for m, v in summary.items() if m in JOINT_MODELS}),
                      'note': 'Joint claims use the two open-weight models only and exist only when both were fully analysed; the paid arm is exploratory and never enters them.'},
                     indent=2, allow_nan=False, default=str))

if __name__=='__main__': main()
