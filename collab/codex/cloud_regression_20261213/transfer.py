"""Single isolated CPU. Bitwise-verified, bounded-memory transfer. No local tests or training."""
from select_inputs import HERE,ROOT,digest,load_set
import sys,json,time,tarfile,re,subprocess,os,shutil,hashlib,fcntl
from pathlib import Path
os.umask(0o077)
scratch=Path.home()/'.gemini/antigravity/brain/9cff7981-919b-416e-a290-6e395de91f2b/scratch/codex_opt_recheck'
scratch.mkdir(mode=0o700,exist_ok=True)
cli=Path.home()/'.local/bin/colab'
cfg=scratch/'isolated.json'
session='opt-recheck-1213'
remote='/content/cr1213'
state=scratch/'phase'
def log(*a):print(time.strftime('%H:%M:%S'),*a,flush=True)
def run(*a,timeout=90,tries=1):
    for n in range(tries):
        try:
            out=subprocess.run([str(cli),'--config',str(cfg),*map(str,a)],text=True,capture_output=True,timeout=timeout)
            if out.returncode==0:return out.stdout
            err=re.sub(r'https?://\S+|[a-zA-Z0-9/_:+.=-]{48,}','[private]',(out.stderr or out.stdout))
            if n+1==tries:raise RuntimeError(a[0]+' '+err[-1150:])
        except subprocess.TimeoutExpired:
            if n+1==tries:raise RuntimeError('CLI timeout: '+a[0])
        log('retry',a[0],n+1);time.sleep(2**(n+1))
def warm():return cfg.exists() and bool(json.load(cfg.open()))
def package():
    files,items,end=load_set()
    sealed=json.loads((HERE/'inputs.json').read_text())
    assert items==list(sealed['sha256']) and sealed['last_utc']==end
    assert digest(HERE/'protocol.json')==(HERE/'protocol.sha256').read_text().split()[0]
    path=scratch/'inputs.tar'
    with tarfile.open(path,'w')as tar:
        for k in items+['inputs.json']:
            f=HERE/'inputs.json' if k=='inputs.json' else ROOT/k
            if k!='inputs.json':assert digest(f)==sealed['sha256'][k]
            info=tarfile.TarInfo(k);info.size=f.stat().st_size;info.mode=0o600
            with f.open('rb')as stream:tar.addfile(info,stream)
    return path
def upload():
    path=scratch/'inputs.tar'
    if not path.exists():path=package()
    h=digest(path)
    if (scratch/'tarsha').exists():assert (scratch/'tarsha').read_text()==h
    (scratch/'tarsha').write_text(h)
    if not warm():
        assert not state.exists()
        run('new','-s',session,timeout=170)
        state.write_text('allocated')
        log('Isolated CPU allocated')
    chunk=scratch/'packet.tmp'
    try:
        sent=scratch/'count'
        first=int(sent.read_text())if sent.exists()else 0
        sz=3145728
        total=(path.stat().st_size+sz-1)//sz
        with path.open('rb')as src:
            src.seek(first*sz)
            for i in range(first,total):
                chunk.write_bytes(src.read(sz))
                run('upload','-s',session,chunk,f'/content/cr1213_{i:03d}.part',timeout=130,tries=6)
                sent.write_text(str(i+1))
                if i%10==0 or i==total-1:log('upload',i+1,'/',total)
        state.write_text('uploaded')
        path.unlink()
    finally:chunk.unlink(missing_ok=True)
def remote_code(code,timeout=2000):
    assert warm()
    script=scratch/'job.py';script.write_text(code)
    compile(code,'job.py','exec')
    raw=run('exec','-s',session,'--timeout','0','-f',script,timeout=timeout)
    return re.sub(r'https?://\S+|eyJ[A-Za-z0-9._-]+','[private]',raw)
def execute(stage):
    code=(HERE/'regression.py').read_text().replace('__TAR__',(scratch/'tarsha').read_text()).replace('__STAGE__',stage)
    log('cloud',stage)
    response=remote_code(code,3900);log(response[-900:])
    (scratch/(stage+'.log')).write_text(response)
    h=re.search('RESULT_([a-z0-9]+) ([a-f0-9]{64})',response)
    assert h and h[1]==stage
    out=scratch/(stage+'.tar.gz')
    run('download','-s',session,remote+'/'+out.name,out,timeout=150,tries=6)
    assert digest(out)==h[2]
    with tarfile.open(out,'r:gz')as t:
        for f in t:
            assert f.name.split('/')[0]==stage and (f.isfile()or f.isdir())
            target=HERE/f.name
            if target.exists() and f.isfile():assert digest(target)==hashlib.sha256(t.extractfile(f).read()).hexdigest()
        t.extractall(HERE,filter='data')
    out.unlink()
    state.write_text(stage)
    log('verified',stage)
def finish():
    result=remote_code("import shutil,glob,os\nshutil.rmtree('/content/cr1213',ignore_errors=True)\nfor p in glob.glob('/content/cr1213_*.part'):os.remove(p)\nassert not os.path.exists('/content/cr1213')and not glob.glob('/content/cr1213_*.part')\nprint('CLEAN_CONFIRMED')",150)
    assert 'CLEAN_CONFIRMED' in result
    run('stop','-s',session,timeout=160)
    assert not warm()
    for fn in ('inputs.tar','packet.tmp','job.py'):(scratch/fn).unlink(missing_ok=True)
    state.write_text('closed');log('Verified remote cleanup and CPU release')
if __name__=='__main__':
    lock=(scratch/'job.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    for action in sys.argv[1:]:
        if action=='upload':upload()
        elif action=='finish':finish()
        else:
            assert re.fullmatch('[a-z0-9]+',action)
            execute(action)
