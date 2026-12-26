"""Does a clearer compiler message help a small model? Same model, seeds and compiler; only the wording of one hint differs.
usage: hint_test.py MODEL [--runs 10] [--tries 8] [--url http://localhost:11434/v1]"""
import argparse,inspect,json,math,re,time
import engine,engine_judge
from habits_extra import fix_extra
from judge import extract
from run import SHEET,EXAMPLES,ASK,server

def rope_angle(pos, i, half, theta):
    power = i / half
    return pos / math.pow(theta, power)

def decay(step, rate):
    return step / (1.0 + rate)

def scaled_bias(count, value, bias):
    return count * value + bias

def weighted_share(part, whole, weight):
    share = part / whole
    return share * weight

TASKS={"rope_angle":("pos: u64, i: u64, half: u64, theta: f32",[(5,1,4,10000.0),(0,2,4,100.0),(3,0,2,1000000.0),(7,3,4,1000000.0)]),
"decay":("step: u64, rate: f32",[(5,0.5),(0,2.0),(7,0.3)]),
"scaled_bias":("count: u64, value: f32, bias: f32",[(3,0.5,1.25),(0,2.0,-1.5),(9,0.1,0.0)]),
"weighted_share":("part: u64, whole: u64, weight: f32",[(1,4,0.5),(3,2,1.5),(0,5,2.0)])}
for n,(p,c) in TASKS.items(): engine.PIECES[n]=(f"pub fn {n}({p}) -> f32",[]);setattr(engine,n,globals()[n]);engine_judge.CASES[n]=c

OLD=re.compile(r"expected `([ui]\d+)`, found `(f\d+)`: convert it with `\.to_\1\(\)`")
def new_wording(m): return OLD.sub(r"expected `\1`, found `\2`: convert the `\1` with `.to_\2()` to keep the fraction, or use `.to_\1()` to truncate",m)

def main():
    p=argparse.ArgumentParser();p.add_argument("model");p.add_argument("--runs",type=int,default=10);p.add_argument("--tries",type=int,default=8);p.add_argument("--url",default="http://localhost:11434/v1");a=p.parse_args()
    ask=server(a.url,a.model,0.6);log=open("results-hint-test.jsonl","w",encoding="utf8");seen={};t0=time.time();total={"old":0,"new":0};met=0
    def judge(n,code):
        if (n,code) not in seen: seen[n,code]=engine_judge.judge_piece(n,code)
        return seen[n,code]
    print(f"{'':16}{'old message':>14}{'new message':>14}   (solved out of {a.runs}, up to {a.tries} tries)")
    for n in TASKS:
        score={"old":0,"new":0}
        for run in range(a.runs):
            for kind in score:
                extra="";hit=False
                for turn in range(a.tries):
                    msgs=[{"role":"system","content":SHEET}]
                    for e in EXAMPLES: msgs+=[{"role":"user","content":ASK.format(sig=e["signature"],py=e["python"])},{"role":"assistant","content":"```blood\n"+e["blood"]+"\n```"}]
                    msgs.append({"role":"user","content":ASK.format(sig=engine.PIECES[n][0],py=inspect.getsource(globals()[n]).strip())+extra})
                    code=fix_extra(extract(ask(msgs,1000*run+turn)));v,why=judge(n,code);line=(why.splitlines() or ["wrong result"])[0]
                    hit|=bool(OLD.search(line))
                    if kind=="new": line=new_wording(line)
                    log.write(json.dumps(dict(task=n,run=run,message=kind,turn=turn,verdict=v,code=code,shown=line if v!="pass" else ""),ensure_ascii=False)+"\n");log.flush()
                    if v=="pass": score[kind]+=1;break
                    extra=f"\n\nAn earlier attempt was wrong:\n```\n{code}\n```\nProblem: {line[:400]}\nWrite a corrected version."
                met+=hit
        for k in total: total[k]+=score[k]
        print(f"{n:16}{score['old']:14}{score['new']:14}",flush=True)
    print(f"{'TOTAL':16}{total['old']:14}{total['new']:14}   out of {a.runs*len(TASKS)} each\n  the hint in question came up in {met} of {2*a.runs*len(TASKS)} runs\n  took {(time.time()-t0)/60:.1f} min; every answer is in {log.name}")
if __name__=="__main__": main()
