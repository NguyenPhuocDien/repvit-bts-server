"""CPU checks of the evaluation port and the seed aggregation (no GPU, no dataset).
  1. eval/formal_eval_nyu.py: official list sha/rows; compute_errors on synthetic data; if ORIG_EVAL points to the
     original formal_eval_c27_31.py (sha 3323be0f...), compute_errors is AST-identical and run_rows differs only by the
     documented per-image lines.
  2. tools/aggregate_seeds.py on the shipped seeds 20261121/22 reproduces the paper numbers
     (ema_tta RMSE 0.3834+-0.0024, d1 0.8881+-0.0038; final AbsRel 0.1097+-0.0018).
Run: python tests/test_eval_aggregate.py"""
import ast, hashlib, importlib.util, json, os, subprocess, sys, tempfile
from pathlib import Path
import numpy as np

REPO = Path(__file__).resolve().parents[1]


def load(p, name):
    spec = importlib.util.spec_from_file_location(name, p); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m


def fn_ast(src, name, drop_per_image=False):
    for n in ast.parse(src).body:
        if isinstance(n, ast.FunctionDef) and n.name == name:
            if drop_per_image:
                n.args.args = [a for a in n.args.args if a.arg != 'per_image']
                n.args.defaults = n.args.defaults[:2]
                n.body = [b for b in n.body if not (isinstance(b, ast.If) and 'per_image' in ast.dump(b.test))]
            return ast.dump(n)
    raise KeyError(name)


def test_port():
    ev = load(REPO / 'eval' / 'formal_eval_nyu.py', 'ev')
    lst, lsha, n = ev.OFFICIAL_LIST
    assert hashlib.sha256(lst.read_bytes()).hexdigest() == lsha and len([l for l in lst.read_text().splitlines() if l.strip()]) == n
    rng = np.random.default_rng(0)
    gt = rng.uniform(0.5, 9.5, 1000); pred = gt * rng.uniform(0.9, 1.1, 1000)
    e = ev.compute_errors(gt, pred)
    assert abs(e['rms'] - np.sqrt(((gt - pred) ** 2).mean())) < 1e-12 and e['d1'] == 1.0
    orig = os.environ.get('ORIG_EVAL')
    if orig:
        src_o = Path(orig).read_text(encoding='utf-8'); src_p = (REPO / 'eval' / 'formal_eval_nyu.py').read_text(encoding='utf-8')
        assert hashlib.sha256(Path(orig).read_bytes()).hexdigest().startswith('3323be0f')
        assert fn_ast(src_o, 'compute_errors') == fn_ast(src_p, 'compute_errors')
        assert fn_ast(src_o, 'run_rows') == fn_ast(src_p, 'run_rows', drop_per_image=True)
        print('PASS port: compute_errors/run_rows AST-identical to original (minus per-image hook)')
    else:
        print('SKIP original-source comparison (set ORIG_EVAL=<path to formal_eval_c27_31.py>)')
    print('PASS eval list + compute_errors')


def test_aggregate():
    with tempfile.TemporaryDirectory() as d:
        out = Path(d) / 'agg.json'
        r = subprocess.run([sys.executable, str(REPO / 'tools' / 'aggregate_seeds.py'), '--out', str(out)],
                           capture_output=True, text=True)
        assert r.returncode == 0, r.stdout + r.stderr
        a = json.loads(out.read_text())
    R = a['rows']
    assert a['seeds'] == [20261121, 20261122]
    got = (round(R['ema_tta']['rms']['mean'], 4), round(R['ema_tta']['rms']['sd'], 4),
           round(R['ema_tta']['d1']['mean'], 4), round(R['ema_tta']['d1']['sd'], 4),
           round(R['final']['abs_rel']['mean'], 4), round(R['final']['abs_rel']['sd'], 4))
    assert got == (0.3834, 0.0024, 0.8881, 0.0038, 0.1097, 0.0018), got
    assert 'ema_tta_s20261121' in a['paired_vs_bts']
    print('PASS aggregate reproduces paper:', got)


if __name__ == '__main__':
    test_port()
    test_aggregate()
