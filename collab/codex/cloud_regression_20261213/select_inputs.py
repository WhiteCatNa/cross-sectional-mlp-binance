"""Pin a minimal regression-only snapshot. No numerical execution on this host."""
from pathlib import Path
import json,hashlib,ast,struct,zipfile,datetime,os,re
os.umask(0o077)
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
LAB=ROOT/'roles/rsi_20261115/rl_crypto_next/opt_lab'
CK=ROOT/'checkpoints/rl_crypto_next'
cfg=json.loads((HERE/'protocol.json').read_text())
def digest(f):
    h=hashlib.sha256()
    with f.open('rb')as stream:
        for b in iter(lambda:stream.read(262144),b''):h.update(b)
    return h.hexdigest()
def load_set():
    todo=[ROOT/q for q in cfg['inputs'] if q.endswith('.py')]
    files=set()
    def add(p):
        p=Path(p)
        if p not in files and p.is_file():todo.append(p)
    while todo:
        f=todo.pop()
        if f in files:continue
        assert f.is_relative_to(ROOT) and f.is_file() and not f.is_symlink()
        files.add(f)
        for parent in f.parents:
            if parent==ROOT:break
            add(parent/'__init__.py')
        s=f.read_text()
        for n in ast.walk(ast.parse(s)):
            if not isinstance(n,(ast.Import,ast.ImportFrom)):continue
            base=f.parents[n.level-1]if getattr(n,'level',0)else ROOT
            mod=getattr(n,'module',None)
            for imp in ([mod]if mod else [])+[(mod+'.'if mod else '')+a.name for a in n.names]:
                if not re.fullmatch('[a-zA-Z0-9_.]+',imp):continue
                p=base.joinpath(*imp.split('.'))
                add(p.with_suffix('.py'));add(p/'__init__.py')
    a2=next(LAB.glob('agent02*'));a7=next(LAB.glob('agent07*'))
    files.add(ROOT/'docs/tft_ablation_20261108/protocol.json')
    files.add(a7/'colab_bench_spec.json')
    m=a2/'candidates/MANIFEST.json';files.add(m)
    files.update((a2/'candidates').glob('*.npz'))
    files.update((a7/'candidates').glob('*.npz'))
    for name in ['v15/V15_Fam1_StreamNorm_W4Laws_ValFiLM_24h_oos.npz','v16/V16_Fam1_GrandApex_StreamNorm_W4Laws_S36_24h_oos.npz','v16/V7toV16_GrandApex_Hier2L_PreStagV6_Growth_12p0_oos.npz']:
        files.add(CK/name)
    times={}
    for name in ['bundles/u16_binance_4h_bundle.npz','bundles/u60_binance_4h_bundle.npz','hourly_1h/u16_binance_1h_bundle.npz']:
        f=CK/name
        with zipfile.ZipFile(f)as z:
            raw=z.read('timestamps_ns.npy')
            assert b"'<i8'" in raw[:128] and raw[6]==1
            offset=10+int.from_bytes(raw[8:10],'little')
            last=max(t[0]for t in struct.iter_unpack('<q',raw[offset:]))
            final=datetime.datetime.fromtimestamp(last/1e9,datetime.timezone.utc)
            assert final.isoformat()<'2026-09-01'
            times[name]=final.isoformat()
        files.add(f)
    items=sorted(str(f.relative_to(ROOT)) for f in files)
    for f in files:
        assert not f.is_symlink() and f.resolve()==f and f.is_file()
        assert f.suffix in ['.npz','.py','.json'] and not re.search(r'blind_oos|overfit_audit|/data/|/live/|credentials|secret|/tft_width32',str(f))
        if f.suffix!='.npz':
            assert not re.search(r'BEGIN (RSA |EC )?PRIVATE KEY|eyJ[a-zA-Z0-9_-]{75,}|(?i:(?:password|[a-z]*api[_-]?key|access[_-]?token)\s*=\s*["\x27][^"\x27]{16,}["\x27])',f.read_text()),f
    return files,items,times
if __name__=='__main__':
    files,items,times=load_set()
    data=dict(sha256={q:digest(ROOT/q)for q in items},last_utc=times,tests=[q for q in cfg['inputs'] if q.endswith('.py') and not q.endswith('test_r3_to_geometry_ab.py')])
    assert all(data['sha256'][q]==h for q,h in cfg['inputs'].items())
    p=HERE/'inputs.json'
    text=json.dumps(data,indent=2)+'\n'
    assert not p.exists() or p.read_text()==text
    if not p.exists():p.write_text(text)
    print('Total',len(items),round(sum(f.stat().st_size for f in files)/2**20,2),'MiB',times)
    print('Root imports', [k for k in items if '/' not in k])
    print('Code',len([f for f in files if f.suffix=='.py']))
    print('Agents',sorted(set(v.split('/')[4] for v in items if '/opt_lab/agent' in v)))
