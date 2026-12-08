"""Run one frozen train/dev-only Soft7 or EMA experiment in a new directory."""
import argparse,datetime,json,os,subprocess,sys,time
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--variant',choices=['soft7','ema'],required=True)
    p.add_argument('--seed',type=int,default=1111)
    p.add_argument('--run-dir',type=Path,required=True)
    p.add_argument('--data-path',type=Path)
    p.add_argument('--print-only',action='store_true')
    a=p.parse_args();run=a.run_dir.resolve()
    config=json.loads((ROOT/'experiments'/('mosi_'+a.variant+'_published.json')).read_text(encoding='utf8'))
    config.update(seed=a.seed,run_dir=str(run))
    if a.data_path:config['data_path']=str(a.data_path.resolve())
    assert config['skip_test'] and config['selection_rule']=='validation'
    command=[sys.executable,'-u',str(ROOT/'src/main.py')]
    for key,value in config.items():command+=['--'+key,str(value)]
    if a.print_only:print(subprocess.list2cmdline(command));return
    launcher=Path(str(run)+'.launcher.json');log=Path(str(run)+'.console.log')
    if any(p.exists() for p in (run,launcher,log)):raise ValueError('Use a fresh output directory; existing attempts are preserved')
    run.parent.mkdir(parents=True,exist_ok=True)
    row={'status':'running','command':command,'config':config,'started_at':datetime.datetime.now(datetime.timezone.utc).isoformat()}
    launcher.write_text(json.dumps(row,indent=2),encoding='utf8')
    env=dict(os.environ,HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1');start=time.monotonic()
    with log.open('w',encoding='utf8') as stream:
        child=subprocess.Popen(command,cwd=ROOT,env=env,stdout=stream,stderr=subprocess.STDOUT)
        row['pid']=child.pid;launcher.write_text(json.dumps(row,indent=2),encoding='utf8')
        try:code=child.wait(timeout=1800)
        except subprocess.TimeoutExpired:
            if os.name=='nt':subprocess.run(['taskkill','/PID',str(child.pid),'/T','/F'],capture_output=True)
            else:child.kill()
            child.wait();code=-9
    row.update(returncode=code,status='completed' if code==0 else 'interrupted' if code==-9 else 'failed',training_process_wall_seconds=time.monotonic()-start)
    if code==0:
        verify=[sys.executable,str(ROOT/'scripts/verify_prototype_validation.py'),'--checkpoint',str(run/'best.pt'),'--output',str(run/'reload.json')]
        with (run/'reload.log').open('w',encoding='utf8') as stream:
            check=subprocess.run(verify,cwd=ROOT,env=env,stdout=stream,stderr=subprocess.STDOUT,timeout=180)
        row['reload_status']='passed' if check.returncode==0 else 'failed'
        if check.returncode:row['status']='verification_failed'
    row['finished_at']=datetime.datetime.now(datetime.timezone.utc).isoformat()
    row['attempt_wall_seconds']=time.monotonic()-start
    launcher.write_text(json.dumps(row,indent=2),encoding='utf8')
    print(json.dumps(row,indent=2))
    if row['status']!='completed':raise SystemExit(1)
if __name__=='__main__':main()
