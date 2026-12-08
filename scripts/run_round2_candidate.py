"""Run one frozen200-epoch round2 train/dev experiment in a new directory."""
import argparse,datetime,json,os,shutil,subprocess,sys,time
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--variant',choices=['ema','fusion'],required=True)
    p.add_argument('--seed',type=int,default=1111)
    p.add_argument('--run-dir',type=Path,required=True)
    p.add_argument('--data-path',type=Path)
    p.add_argument('--print-only',action='store_true')
    # Python3.8 Windows may retain a relative path when its parent does not exist.
    a=p.parse_args();run=Path(os.path.abspath(a.run_dir)).resolve()
    config=json.loads((ROOT/'experiments'/('mosi_round2_'+a.variant+'.json')).read_text(encoding='utf8'))
    config.update(seed=a.seed,run_dir=str(run))
    if a.data_path:config['data_path']=str(Path(os.path.abspath(a.data_path)).resolve())
    assert config['skip_test'] and config['selection_rule']=='validation'
    command=[sys.executable,'-u',str(ROOT/'src/main.py')]
    for key,value in config.items():command+=['--'+key,str(value)]
    if a.print_only:print(subprocess.list2cmdline(command));return
    if shutil.disk_usage(run.anchor).free < 1024**3:
        raise RuntimeError('Need at least1GiB free on the output volume for best checkpoint and atomic replacement')
    launcher=Path(str(run)+'.launcher.json');log=Path(str(run)+'.console.log')
    if any(p.exists() for p in (run,launcher,log)):raise ValueError('Use a fresh output directory; existing attempts are preserved')
    run.parent.mkdir(parents=True,exist_ok=True)
    row={'status':'running','command':command,'config':config,'started_at':datetime.datetime.now(datetime.timezone.utc).isoformat()}
    launcher.write_text(json.dumps(row,indent=2),encoding='utf8')
    env=dict(os.environ,HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1');start=time.monotonic()
    with log.open('w',encoding='utf8') as stream:
        child=subprocess.Popen(command,cwd=ROOT,env=env,stdout=stream,stderr=subprocess.STDOUT)
        row['pid']=child.pid;launcher.write_text(json.dumps(row,indent=2),encoding='utf8')
        try:code=child.wait(timeout=2700)
        except subprocess.TimeoutExpired:
            if os.name=='nt':subprocess.run(['taskkill','/PID',str(child.pid),'/T','/F'],capture_output=True)
            else:child.kill()
            child.wait();code=-9
    row.update(returncode=code,status='completed' if code==0 else 'interrupted' if code==-9 else 'failed',training_process_wall_seconds=time.monotonic()-start)
    if code==0:
        verify=[sys.executable,str(ROOT/'scripts/verify_prototype_validation.py'),'--checkpoint',str(run/'best.pt'),'--output',str(run/'reload.json')]
        with (run/'reload.log').open('w',encoding='utf8') as stream:
            check=subprocess.Popen(verify,cwd=ROOT,env=env,stdout=stream,stderr=subprocess.STDOUT)
            try:check_code=check.wait(timeout=180)
            except subprocess.TimeoutExpired:
                if os.name=='nt':subprocess.run(['taskkill','/PID',str(check.pid),'/T','/F'],capture_output=True)
                else:check.kill()
                check.wait();check_code=-9;row['reload_failure']='timeout'
        row['reload_status']='passed' if check_code==0 else 'failed'
        if check_code:row['status']='verification_failed'
    row['finished_at']=datetime.datetime.now(datetime.timezone.utc).isoformat()
    row['attempt_wall_seconds']=time.monotonic()-start
    launcher.write_text(json.dumps(row,indent=2),encoding='utf8')
    print(json.dumps(row,indent=2))
    if row['status']!='completed':raise SystemExit(1)
if __name__=='__main__':main()
