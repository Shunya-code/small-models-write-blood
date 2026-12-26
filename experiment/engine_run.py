"""Can a model translate a whole Qwen engine from Python to Blood?

usage: engine_run.py MODEL [--tries 6] [--extra] [--split] [--reuse RESULTS.jsonl] [--url http://localhost:11434/v1]

It translates 18 connected functions, one at a time. Each is tested on its own, then all are joined and must
generate exactly the same tokens as the Python engine. The result is saved in engine-MODEL/.
"""
import argparse,inspect,json,os,re,time
import engine
from engine import PIECES
from engine_judge import judge_piece,only,build,engine_test
from engine_solutions import S
from habits import fix,hint
from judge import extract
from habits_extra import fix_extra
from run import SHEET,EXAMPLES,ASK,server

def request(name):
    msgs=[{"role":"system","content":SHEET}]
    for e in EXAMPLES: msgs+=[{"role":"user","content":ASK.format(sig=e["signature"],py=e["python"])},{"role":"assistant","content":"```blood\n"+e["blood"]+"\n```"}]
    sig,uses=PIECES[name];q=ASK.format(sig=sig,py=inspect.getsource(getattr(engine,name)).strip())
    if uses: q+="\n\nThese Blood functions already exist. Call them; do not write them again:\n"+"\n".join(PIECES[u][0] for u in uses)
    return msgs+[{"role":"user","content":q}]

def main():
    p=argparse.ArgumentParser(usage=__doc__);p.add_argument("model");p.add_argument("--tries",type=int,default=6);p.add_argument("--url",default="http://localhost:11434/v1");p.add_argument("--extra",action="store_true",help="also use habits_extra.py");p.add_argument("--split",action="store_true",help="cut rotate into two functions");p.add_argument("--reuse",help="take the other pieces from this results file");p.add_argument("--temp",type=float,default=0.6)
    a=p.parse_args();ask=server(a.url,a.model,a.temp);tag=re.sub(r"[^A-Za-z0-9.]+","_",a.model).strip("_")+("_extra" if a.extra else "")+("_split" if a.split else "");clean=fix_extra if a.extra else fix;t0=time.time()
    if a.split: import engine_split;engine_split.use_split()
    log=open(f"results-{tag}-engine.jsonl","w",encoding="utf8");done={};raw_first=fixed_first=0;kept={}
    if a.reuse:
        for r in map(json.loads,open(a.reuse,encoding="utf8")):
            if r["verdict"]=="pass" and r["task"] in PIECES and not(a.split and r["task"]=="rotate"): kept[r["task"]]=r["code"]
    for name in PIECES:
        if name in kept:
            v,why=judge_piece(name,kept[name])
            if v=="pass": done[name]=kept[name];print(f"{name:16} kept from {a.reuse}",flush=True);continue
        msgs=request(name)
        for turn in range(a.tries):
            raw=only(name,extract(re.sub(r"<think>.*?</think>","",ask(msgs,turn),flags=re.S)));code=clean(raw)
            v,why=judge_piece(name,raw);first=v
            if v!="pass" and code!=raw: v,why=judge_piece(name,code)
            elif v=="pass": code=raw
            log.write(json.dumps({"task":name,"turn":turn,"raw_verdict":first,"verdict":v,"raw":raw,"code":code,"message":why},ensure_ascii=False)+"\n");log.flush()
            if turn==0: raw_first+=first=="pass";fixed_first+=v=="pass"
            if v=="pass": done[name]=code;break
            msgs=request(name)
            # Every third try starts clean, so one bad idea cannot fill every retry.
            if turn%3!=2: msgs[-1]["content"]+=f"\n\nAn earlier attempt was wrong:\n```\n{code}\n```\nProblem: {why.splitlines()[0][:300] if why else 'wrong result'}\n{hint(why)}\nWrite a corrected version."
        print(f"{name:16} "+(f"correct on try {turn+1}"+(" (with habit fixes)" if first!="pass" else "") if name in done else f"NOT SOLVED in {a.tries} tries: {why.splitlines()[0][:110] if why else ''}"),flush=True)
    missing=[n for n in PIECES if n not in done];k=len(PIECES)
    print(f"\n{a.model}{' with extra habit fixes' if a.extra else ''}: pieces correct out of {k}{'' if a.reuse else f"""\n  First try, exactly as written       {raw_first:3}\n  First try, with habit fixes         {fixed_first:3}"""}\n  Within {a.tries} tries                      {len(done):3}")
    if missing: print(f"\nThe model could not write: {', '.join(missing)}.\nIts engine is incomplete, so the test below uses the reference version of {'that piece' if len(missing)==1 else 'those pieces'}.")
    folder=f"engine-{tag}";pieces={n:done.get(n,S[n]) for n in PIECES};label={n:a.model if n in done else "reference version, because the model could not" for n in PIECES}
    err=build(folder,pieces,label)
    if err: print("\nFULL ENGINE: the pieces did not build together.\n"+err)
    else:
        ok,notes=engine_test(folder);print(f"\nFULL ENGINE ({len(done)} pieces by the model, {len(missing)} reference): {ok} of {len(notes)} prompts gave exactly the same tokens as the Python")
        for q,w,g in notes:
            if w!=g: print(f"  prompt {q}\n    Python {w}\n    Blood  {g}")
        print(f"  The engine is in {folder}/")
    print(f"  took {(time.time()-t0)/60:.1f} min; every attempt is in {log.name}")
if __name__=="__main__": main()
