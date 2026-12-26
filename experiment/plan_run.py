"""Can a model plan AND translate the maths of Qwen?

usage: plan_run.py MODEL [--tries 6] [--plans 3] [--resume OLD_RESULTS.jsonl] [--url http://localhost:11434]

The model gets three long Python functions (whole.py). It decides how to split them into pieces, then writes each piece in Blood.
Functions over 30 lines are split one step at a time: the model picks some lines and moves them into a function of its own.
Nothing is filled in for it: if a piece cannot be solved, the engine is not finished. Types and test values are read off
automatically while the model's own Python runs. The result is saved in planned-MODEL/, with its plan in plan.py.
"""
import argparse,ast,inspect,json,os,random,re,shutil,subprocess,sys,tempfile,textwrap,time,urllib.error,urllib.request
import engine,engine_judge,whole
from habits import fix,hint
from judge import BLOOD,BANNED,extract
from run import SHEET,EXAMPLES,ASK
HERE=os.path.dirname(os.path.abspath(__file__));LONG=20;STOP=30;GIVE_UP=45
RESERVED=set("fn let mut move pub priv struct enum match if else while for in loop return break continue true false const type trait impl test view needs fails fail provide try catch defer errdefer layer_ linear namespace requires ensures dbg main classify in_table contraction piece_end merge_piece encode_plain byte_alphabet unprintable vec map set str near".split())

class Model:
    def __init__(s,url,name,temp,log): s.url,s.name,s.temp,s.log,s.native=url.rstrip("/"),name,temp,log,True
    def ask(s,msgs,seed,room=3000):
        def post(path,body): return json.load(urllib.request.urlopen(urllib.request.Request(s.url+path,json.dumps(body).encode(),{"Content-Type":"application/json"}),timeout=900))
        if s.native:
            try: return post("/api/chat",{"model":s.name,"messages":msgs,"stream":False,"options":{"num_ctx":8192,"num_predict":room,"temperature":s.temp,"seed":seed}})["message"]["content"]
            except urllib.error.HTTPError as e:
                if e.code!=404: raise
                if "model" in e.read().decode(errors="replace"): sys.exit(f"Ollama does not have {s.name}. Run: ollama pull {s.name}")
                s.native=False
            except urllib.error.URLError as e: sys.exit(f"Could not reach the model at {s.url}: {e.reason}. Is Ollama running?")
        return post("/v1/chat/completions",{"model":s.name,"messages":msgs,"temperature":s.temp,"seed":seed,"max_tokens":room})["choices"][0]["message"]["content"]
    def note(s,**k): s.log.write(json.dumps(k,ensure_ascii=False)+"\n");s.log.flush()

def run_python(source,entry,cases):
    try: r=subprocess.run([sys.executable,"-I",HERE+"/sandbox.py"],input=json.dumps({"source":source,"entry":entry,"cases":cases}),capture_output=True,text=True,timeout=40)
    except subprocess.TimeoutExpired: return {"error":"It ran too long; there may be an endless loop."}
    try: return json.loads(r.stdout)
    except ValueError: return {"error":"It ran too long or used too much memory."}

def functions(source):
    lines=source.splitlines();return {n.name:"\n".join(lines[n.lineno-1:n.end_lineno]) for n in ast.parse(source).body if isinstance(n,ast.FunctionDef)}
def calls(src,known):
    out=[]
    for n in ast.walk(ast.parse(src)):
        if isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and n.func.id in known and n.func.id not in out: out.append(n.func.id)
    return out
def length(src): return len([l for l in src.splitlines() if l.strip() and not l.strip().startswith("#")])
def order(entry,pool):
    out=[]
    def go(n,path):
        if n in path: raise ValueError(f"{n} calls itself; do not use recursion.")
        if n in out: return
        for c in calls(pool[n],pool): go(c,path+[n])
        out.append(n)
    go(entry,[]);return out
def join(names,pool): return "import math\n\n"+"\n\n".join(pool[n] for n in names)+"\n"

def same(a,b):
    if isinstance(a,dict) or isinstance(b,dict): return a==b
    if isinstance(a,list) and isinstance(b,list): return len(a)==len(b) and all(same(x,y) for x,y in zip(a,b))
    if isinstance(a,(int,float)) and isinstance(b,(int,float)): return abs(a-b)<=1e-7*(1+abs(b))
    return a==b

ONE={"int":"u64","float":"f32","neg":"i64","bool":"bool"}
def blood_type(k,own):
    if k=="bytes" and not own: return "[u8]"
    if k in ONE: return ONE[k]
    if k.startswith("list:"):
        i=k[5:];t="f32" if i=="empty" else ONE.get(i) if i in("int","float","neg") else blood_type(i,True) if i.startswith("list:") else None
        if t: return f"Vec<{t}>" if own else f"[{t}]"
    raise ValueError("Every function must take and return only numbers, True/False, or lists of numbers.")
def signature(name,s):
    if name in whole.SIGNATURES: return whole.SIGNATURES[name]
    if s["kinds"] is None: raise ValueError(f"{name} is never used.")
    ps=[(f"mut {p}: "+blood_type(k,True)) if i in s["mut"] and k.startswith("list:") else f"{p}: "+blood_type(k,False) for i,(p,k) in enumerate(zip(s["params"],s["kinds"]))]
    return f"pub fn {name}({', '.join(ps)})"+("" if s["ret"]=="none" else " -> "+blood_type(s["ret"],True))

PLAN="""Split this Python function into several small functions that call each other. Give each small function one clear job.

```python
{py}
```

Rules:
- Keep `{entry}` with the same name, parameters and results. It should mostly call your new functions.
- Every function should be at most 15 lines. Write a calculation that repeats only once, as a function you call again.
- Use only lists, numbers, plain loops, ifs and `math`. No classes, no default values, no functions inside functions, no slices.
- Each function returns one value.
{have}
Reply with the complete Python code of all functions, including `{entry}`, in one code block."""

def split(m,entry,pool,cases,tries,tag,seed):
    """Asks the model to break pool[entry] up. Returns the new pool, or None."""
    names=order(entry,pool);want=run_python(join(names,pool),entry,cases);assert "error" not in want,want
    have={n:s for n,s in pool.items() if n!=entry and n not in whole.SIGNATURES};old=pool[entry];why=""
    helptext="\nThese functions already exist. Call them where they fit; do not write them again:\n```python\n"+"\n\n".join(have.values())+"\n```\n" if have else ""
    for t in range(tries):
        q=PLAN.format(py=old,entry=entry,have=helptext)
        if why and t%3: q+=f"\n\nYour last answer had this problem: {why}\nAvoid it this time."
        code=extract(re.sub(r"<think>.*?</think>","",m.ask([{"role":"user","content":q}],seed+t),flags=re.S));why=""
        try:
            f=functions(code)
            if entry not in f: raise ValueError(f"`{entry}` is missing from the reply.")
            f={n:s for n,s in f.items() if n==entry or n not in whole.SIGNATURES}
            bad=[n for n in f if n!=entry and (n in RESERVED or not re.fullmatch(r"[a-z][a-z0-9_]*",n))]
            if bad: raise ValueError(f"The name `{bad[0]}` is not available; choose another.")
            new={**have,**{n:s for n,s in f.items() if n not in have or n==entry}};use=order(entry,new)
            fresh=[n for n in use if n not in pool]
            if len(use)<2 or not calls(new[entry],new): raise ValueError("It was not split up; write smaller functions and call them.")
            longest=max(length(new[n]) for n in fresh+[entry])
            if longest>length(old) or longest==length(old)>LONG or not(fresh or length(new[entry])<length(old)): raise ValueError("One function is as long as the original; split it into smaller jobs.")
            got=run_python(join(use,new),entry,cases)
            if "error" in got: raise ValueError(got["error"])
            if not all(same(a,b) for a,b in zip(got["results"],want["results"])): raise ValueError(f"`{entry}` no longer gives the same results as the original.")
            for n in use: signature(n,got["seen"][n])
        except SyntaxError as e: why=f"Python syntax error: {e.msg}"
        except ValueError as e: why=str(e)
        m.note(step="plan",entry=entry,turn=t,problem=why,code=code)
        if why: print(f"    plan refused ({t+1} of {tries}): {why[:110]}",flush=True)
        if not why:
            print(f"  {tag}{entry}: split into {len(fresh)+1} functions on try {t+1}: {', '.join(n for n in use if n in fresh)}"+(f"; reuses {', '.join(n for n in use if n in have)}" if any(n in have for n in use) else ""),flush=True)
            return {**{n:s for n,s in pool.items() if n!=entry},**{n:new[n] for n in use}}
    print(f"  {tag}{entry}: no working split in {tries} tries. Last problem: {why[:140]}",flush=True);return None

STEP="""Here is a long Python function with numbered lines. Improve it by one small step: choose a group of neighbouring lines that does one clear job, and move that job into a new function.

{py}
{have}
Reply in exactly this form:

NEW FUNCTION
```python
def some_name(...):
    ...
```
LINES first-last
REPLACEMENT
```python
the line or lines that now stand in place of those lines, calling the function
```

Rules:
- Choose at most 25 lines, and only whole loops or whole statements.
- Pass everything the new function needs as parameters. It returns one value: a number or a list. It may also change a list it is given.
- Use only lists, numbers, plain loops, ifs and `math`. No default values, no slices.
- If a function that already exists does the job, leave out NEW FUNCTION and call that one.
- The results of `{entry}` must stay exactly the same."""

def tidy(block):
    """Puts right harmless indentation and copied line numbers. Leaves anything else for the checks to refuse."""
    b=re.sub(r"(?m)^ *\d+ ?\| ?","",block).strip("\n");L=b.splitlines()
    if L and all(re.match(r" *\d+ {2,}\S| *\d+ [A-Za-z#]",l) for l in L if l.strip()): b="\n".join(re.sub(r"^ *\d+ ","",l) for l in L)
    b=textwrap.dedent(b);L=b.splitlines();options=[b]
    if len(L)>1:
        options.append(L[0].lstrip()+"\n"+textwrap.dedent("\n".join(L[1:])))
        options.append("\n".join(l[4:] if l.startswith("    ") else l for l in L))
    for o in options:
        try: ast.parse(o);return o
        except SyntaxError: pass
    return b

def read_step(reply):
    """The new functions, line range and replacement code in a reply."""
    m=re.search(r"(?i)\blines?\b\W*(\d+)\s*(?:-|–|to)\s*(\d+)",re.sub(r"```.*?```","\n",reply,flags=re.S)) or re.search(r"(?i)\bline\b\W*(\d+)()",re.sub(r"```.*?```","\n",reply,flags=re.S))
    if not m: raise ValueError("The reply has no line range such as `LINES 12-18`.")
    defs={};rest=[]
    for block in re.findall(r"```[a-zA-Z]*\n(.*?)```",reply,re.S):
        b=tidy(block);f=functions(b);defs.update(f);lines=b.splitlines()
        used={i for n in ast.parse(b).body if isinstance(n,(ast.FunctionDef,ast.Import,ast.ImportFrom)) for i in range(n.lineno-1,n.end_lineno)}
        rest+=[l for i,l in enumerate(lines) if i not in used and l.strip() and not l.strip().startswith("#")]
    if not rest: raise ValueError("The reply has no REPLACEMENT code that calls the function.")
    return defs,int(m[1]),int(m[2] or m[1]),"\n".join(rest)

def apply_step(entry,pool,cases,want,reply,shift=(0,0)):
    """Carries out one move. Raises ValueError or SyntaxError if it is not acceptable."""
    old=[l for l in pool[entry].splitlines() if l.strip()];have={n for n in pool if n!=entry and n not in whole.SIGNATURES}
    f,a,b,text=read_step(reply);a+=shift[0];b+=shift[1]
    if not 1<a<=b<=len(old): raise ValueError(f"Lines {a}-{b} are not inside the function body.")
    f={n:s for n,s in f.items() if n!=entry and n not in whole.SIGNATURES and n not in have}
    bad=[n for n in f if n in RESERVED or not re.fullmatch(r"[a-z][a-z0-9_]*",n)]
    if bad: raise ValueError(f"The name `{bad[0]}` is not available; choose another.")
    pad=old[a-1][:len(old[a-1])-len(old[a-1].lstrip())];body="\n".join(old[:a-1]+textwrap.indent(textwrap.dedent(text),pad).splitlines()+old[b:])
    new={**pool,**f,entry:body}
    if entry not in functions(body): raise ValueError("The function is broken after this change; choose whole loops or whole statements.")
    use=order(entry,new);fresh=[n for n in use if n not in pool]
    if length(body)>=length(pool[entry]): raise ValueError("The function did not get shorter; move a larger group of lines.")
    if not any(n in calls(textwrap.dedent(text),new) for n in new): raise ValueError("The replacement does not call a function.")
    got=run_python(join(use,new),entry,cases)
    if "error" in got: raise ValueError(got["error"])
    if not all(same(x,y) for x,y in zip(got["results"],want["results"])): raise ValueError(f"After replacing lines {a}-{b}, `{entry}` no longer gives the same results.")
    for n in use: signature(n,got["seen"][n])
    moved=f"lines {a}-{b} became {', '.join(fresh) or 'a call to '+', '.join(calls(textwrap.dedent(text),new))}"
    return new,use,moved

def step_by_step(m,entry,pool,cases,tries,tag,seed):
    """Lets the model shorten a long function one move at a time. Returns the pool as far as it got."""
    start=length(pool[entry]);step=0;miss=0;why=""
    want=run_python(join(order(entry,pool),pool),entry,cases);assert "error" not in want,want
    while length(pool[entry])>STOP and miss<tries:
        old=[l for l in pool[entry].splitlines() if l.strip()];have={n:s for n,s in pool.items() if n!=entry and n not in whole.SIGNATURES}
        q=STEP.format(py="\n".join(f"{i+1:3} | {l}" for i,l in enumerate(old)),entry=entry,have="\nThese functions already exist:\n```python\n"+"\n\n".join(have.values())+"\n```\n" if have else "")
        if why: q+=f"\n\nYour last answer had this problem: {why}\nFix it, or choose a different group of lines."
        reply=re.sub(r"<think>.*?</think>","",m.ask([{"role":"user","content":q}],seed+97*step+miss,1500),flags=re.S);why="";moved=""
        try:
            new,use,moved=apply_step(entry,pool,cases,want,reply);body=new[entry]
        except SyntaxError as e: why=f"Python syntax error: {e.msg}"
        except ValueError as e: why=str(e)
        m.note(step="move",entry=entry,turn=miss,problem=why,code=reply)
        if why: miss+=1;print(f"    move refused ({miss} of {tries}): {why[:110]}",flush=True);continue
        pool={n:new[n] for n in new if n in use or n in pool};step+=1;miss=0
        print(f"  {tag}step {step}: {moved}; {entry} is now {length(body)} lines",flush=True)
    now=length(pool[entry]);print(f"  {tag}{entry}: from {start} to {now} lines in {step} steps"+("" if now<=STOP else f", then stuck after {tries} tries. Last problem: {why[:120]}"),flush=True)
    return pool if now<=GIVE_UP else None

def lit(v,t):
    if isinstance(v,dict): return "["+", ".join(map(str,v["bytes"]))+"]"
    if isinstance(v,list): i=t[4:-1] if t.startswith("Vec<") else t[1:-1];return "["+", ".join(lit(x,i) for x in v)+"]"
    if isinstance(v,bool): return str(v).lower()
    return f"{v:.9f}" if t=="f32" else str(int(v))
def params_of(sig): return [p.strip().rsplit(": ",1) for p in sig.split("(",1)[1].rsplit(")",1)[0].split(", ") if p.strip()]
def tests(name,sig,seen):
    ret=sig.rsplit(") -> ",1)[1] if ") -> " in sig else None;out=["fn near(a: f32, b: f32) -> bool { (a - b).abs() <= 0.0005 * (1.0 + b.abs()) }",""]
    def expect(got,v,t,k):
        if t=="f32": return [f"    assert near({got}, {lit(v,t)})"]
        if not t.startswith("Vec<"): return [f"    assert {got} == {lit(v,t)}"]
        r=[f"    let want{k}: {t} = {lit(v,t)}",f"    assert {got}.len() == want{k}.len()"];i=t[4:-1]
        if not i.startswith("Vec<"): r.append(f"    for i in 0..want{k}.len() {{ assert "+(f"near({got}[i], want{k}[i])" if i=="f32" else f"{got}[i] == want{k}[i]")+" }")
        else: r.append(f"    for j in 0..want{k}.len() {{\n        assert {got}[j].len() == want{k}[j].len()\n        for i in 0..want{k}[j].len() {{ assert near({got}[j][i], want{k}[j][i]) }}\n    }}")
        return r
    for n,(before,r,after) in enumerate(seen["calls"]):
        out.append(f'test "case {n}" {{');args=[]
        for (p,t),v in zip(params_of(sig),before):
            mut=p.startswith("mut ");p=p.replace("mut ","");own=re.sub(r"^\[(.*)\]$",r"Vec<\1>",t);out.append(f"    let in_{p}: {own} = {lit(v,own)}");args.append(("mut " if mut else "")+"in_"+p)
        out.append(f"    {'let got = ' if ret else ''}{name}({', '.join(args)})")
        if ret: out+=expect("got",r,ret,"")
        for (p,t),v in zip(params_of(sig),after):
            if p.startswith("mut "): out+=expect("in_"+p[4:],v,t,"_"+p[4:])
        out+=["}",""]
    return "\n".join(out)

def judge(name,sig,code,parts,seen,timeout=60):
    if BANNED.search(code): return "banned","Write only the function: no tests, imports, attributes or system access."
    if not re.search(r"\bfn\s+"+name+r"\b",code): return "refused",f"The reply has no function called {name}."
    d=tempfile.mkdtemp(prefix="planned")
    try:
        w=lambda f,s:open(f"{d}/{f}","w",encoding="utf8").write(s)
        w("package.blood",'Package {\n    name: "job"\n    version: "0.1.0"\n}\n');w("main.blood","namespace job\n\n"+code+"\n")
        if parts: w("parts.blood","namespace job\n\n"+"\n\n".join(parts)+"\n")
        run=lambda *a:subprocess.run([BLOOD,*a],cwd=d,capture_output=True,text=True,timeout=timeout)
        c=run("check");msg=(c.stdout+c.stderr).replace(d,"")
        if c.returncode: return "refused",msg.strip()[:1500]
        w("main_tests.blood","namespace job\n\n"+tests(name,sig,seen));t=run("test");msg=(t.stdout+t.stderr).replace(d,"")
        if t.returncode==0 and f"passed={len(seen['calls'])} " in msg: return "pass",""
        return ("refused",msg.strip()[:1500]) if "[check] rejected" in msg else ("wrong","It compiles but gives wrong results.")
    except subprocess.TimeoutExpired: return "wrong","It ran too long; there may be an endless loop."
    finally: shutil.rmtree(d,ignore_errors=True)

def only(name,code,pool):
    for other in pool:
        m=re.search(r"(?:pub )?fn "+other+r"\(",code) if other!=name else None
        if not m or code.find("{",m.start())<0: continue
        depth=0
        for j in range(code.find("{",m.start()),len(code)):
            depth+={"{":1,"}":-1}.get(code[j],0)
            if depth==0: code=code[:m.start()]+code[j+1:];break
    return code.strip()

def translate(m,name,pool,info,done,tries,tag,seed,stats):
    sig=signature(name,info[name]);uses=calls(pool[name],pool);ask=ASK.format(sig=sig,py=pool[name].strip())
    sigs=[signature(u,info[u]) for u in uses]
    if uses: ask+="\n\nThese Blood functions already exist. Call them; do not write them again:\n"+"\n".join(sigs)
    if any("mut " in s for s in sigs): ask+="\nWhere a parameter is marked `mut`, write `mut` at the call too, for example `f(mut out)`."
    base=[{"role":"system","content":SHEET}]
    for e in EXAMPLES: base+=[{"role":"user","content":ASK.format(sig=e["signature"],py=e["python"])},{"role":"assistant","content":"```blood\n"+e["blood"]+"\n```"}]
    parts=[done[n] for n in order(name,pool) if n!=name];extra=""
    for t in range(tries):
        raw=only(name,extract(re.sub(r"<think>.*?</think>","",m.ask(base+[{"role":"user","content":ask+extra}],seed+t,2000),flags=re.S)),pool);code=raw
        v,why=judge(name,sig,raw,parts,info[name])
        if v!="pass" and fix(raw)!=raw: code=fix(raw);v,why=judge(name,sig,code,parts,info[name])
        m.note(step="translate",task=name,turn=t,verdict=v,raw=raw,code=code,message=why)
        if v=="pass": stats["first"]+=t==0;print(f"  {tag}{name}: correct on try {t+1}",flush=True);return code
        line=why.splitlines()[0][:300] if why else "wrong result"
        print(f"    {name} refused ({t+1} of {tries}): {line[:110]}",flush=True)
        extra="" if t%3==2 else f"\n\nAn earlier attempt was wrong:\n```\n{code}\n```\nProblem: {line}\n{hint(why)}\nWrite a corrected version."
    print(f"  {tag}{name}: NOT SOLVED in {tries} tries: {line[:120]}",flush=True);return None

def solve(m,entry,pool,done,cases,a,seed,stats):
    """Plans and translates one long function. Returns the new pool and translations, or None."""
    pool=step_by_step(m,entry,pool,cases,a.tries*2,"",seed) if length(pool[entry])>STOP else split(m,entry,pool,cases,a.tries*2,"",seed)
    if pool is None: return None
    tried=set()
    while True:
        info=run_python(join(order(entry,pool),pool),entry,cases)["seen"]
        big=[n for n in order(entry,pool) if length(pool[n])>LONG and n!=entry and n not in done and n not in tried]
        if not big: break
        n=big[0];tried.add(n);c=[x[0] for x in info[n]["calls"]] if n!=entry else cases
        pool=split(m,n,pool,c,a.tries,"still long, ",seed+100+len(tried)) or pool
    done=dict(done);again=set()
    while True:
        info=run_python(join(order(entry,pool),pool),entry,cases)["seen"];todo=[n for n in order(entry,pool) if n not in done]
        if not todo: return {n:pool[n] for n in pool if n in done},done
        n=todo[0];code=translate(m,n,pool,info,done,a.tries,"",seed+200,stats)
        if code: done[n]=code;continue
        if n in again: return None
        again.add(n);c=[x[0] for x in info[n]["calls"]] if n!=entry else cases
        new=split(m,n,pool,c,a.tries,"splitting further, ",seed+300) if length(pool[n])>2 else None
        if new is None: return None
        stats["resplit"]+=1;pool=new

def recover(rows,entry,pool,done,cases):
    """Rebuilds a finished function from an earlier run, testing every piece again."""
    try:
        for x in rows:
            if x["step"]=="plan" and not x["problem"] and x["entry"] in pool: pool={**pool,**{n:s for n,s in functions(x["code"]).items() if n==x["entry"] or n not in pool}}
        info=run_python(join(order(entry,pool),pool),entry,cases)["seen"];done=dict(done)
        for n in order(entry,pool):
            if n in done: continue
            good=[x["code"] for x in rows if x["step"]=="translate" and x["task"]==n and x["verdict"]=="pass"]
            if not good or judge(n,signature(n,info[n]),good[-1],[done[k] for k in order(n,pool) if k!=n],info[n])[0]!="pass": return None
            done[n]=good[-1]
        return {n:pool[n] for n in pool if n in done},done
    except (KeyError,ValueError,SyntaxError): return None

def cases():
    r=random.Random(41);f=lambda n,s=2.0:[round(r.uniform(-s,s),3) for _ in range(n)]
    H,F,h,k,d=6,5,4,2,4;w=lambda:[f(H),f(h*d*H),f(k*d*H),f(k*d*H),f(H*h*d),f(d),f(d),f(H),f(F*H),f(F*H),f(H*F)]
    b=[r.randrange(256) if i%2==0 else r.choice([0x3e,0x3f,0x40,0xbd,0xbf,0xc0]) for i in range(16)]
    return {"next_token":[[f(6),f(6),f(60),10,6,1e-6],[f(4),f(4),f(12),3,4,1e-6],[[1.0,1.0],[1.0,1.0],[-3.0,-3.0,-1.0,-1.0,-2.0,-2.0],3,2,1e-6]],
            "decode_weights":[[{"bytes":b},0,8],[{"bytes":b},4,3],[{"bytes":[0,0,128,63,0,192,205,61]},0,4]],
            "layer":[[f(H),w(),[],[],0,H,F,h,k,d,1e-6,10000.0],[f(H),w(),f(2*k*d),f(2*k*d),2,H,F,h,k,d,1e-6,10000.0]]}

def main():
    p=argparse.ArgumentParser(usage=__doc__);p.add_argument("model");p.add_argument("--tries",type=int,default=6);p.add_argument("--plans",type=int,default=3);p.add_argument("--url",default="http://localhost:11434");p.add_argument("--resume",help="keep the functions finished in an earlier results file");p.add_argument("--temp",type=float,default=0.6)
    a=p.parse_args();tag=re.sub(r"[^A-Za-z0-9.]+","_",a.model).strip("_");old=[json.loads(l) for l in open(a.resume,encoding="utf8")] if a.resume else [];log=open(f"results-{tag}-planned.jsonl","w",encoding="utf8");m=Model(a.url,a.model,a.temp,log);t0=time.time()
    pool={};done={};stats={"first":0,"resplit":0};C=cases();failed=[];used={}
    for k,entry in enumerate(whole.SIGNATURES):
        src=inspect.getsource(getattr(whole,entry)).strip();print(f"\n{entry} ({length(src)} lines of Python)",flush=True);r=None;plan=0
        if old:
            r=recover(old,entry,{**pool,entry:src},done,C[entry])
            if r:
                fresh=[n for n in r[1] if n not in done];pool,done=r;print(f"  kept from {a.resume}: {', '.join(fresh)}",flush=True);stats["kept"]=stats.get("kept",0)+len(fresh);used[entry]=1
                for x in old:
                    if x.get("entry")==entry or x.get("task") in fresh: m.note(**x)
                continue
        for plan in range(a.plans):
            if plan: print(f"  starting again with a new plan ({plan+1} of {a.plans})",flush=True)
            keep=dict(stats);r=solve(m,entry,{**pool,entry:src},done,C[entry],a,10000*k+1000*plan,stats)
            if r: break
            stats=keep
        used[entry]=plan+1
        if r: pool,done=r
        else: failed.append(entry)
    helpers=[n for n in done if n not in whole.SIGNATURES]
    print(f"\n{a.model}: planned and translated {len(done)} functions ({len(helpers)} of its own design)\n  Right on the first try: {stats['first']}{f" (not counting {stats['kept']} kept from the earlier run)" if stats.get('kept') else ''}\n  Pieces it split again after failing: {stats['resplit']}\n  Plans needed: "+", ".join(f"{e} {n}" for e,n in used.items()))
    if failed: print(f"\nENGINE NOT FINISHED: no working version of {', '.join(failed)}. Nothing was filled in for it.")
    else:
        folder=f"planned-{tag}";shutil.rmtree(folder,ignore_errors=True);shutil.copytree(HERE+"/plan_glue",folder)
        open(folder+"/package.blood","w").write('Package {\n    name: "qwen"\n    version: "0.1.0"\n    entry: "qwen.main"\n}\n')
        open(folder+"/plan.py","w",encoding="utf8").write(f'"""How {a.model} split up the maths of Qwen."""\n'+join(list(done),pool))
        for n,c in done.items(): open(f"{folder}/piece_{n}.blood","w",encoding="utf8").write(f"/// Planned and written by: {a.model}\nnamespace qwen\n\n{c}\n")
        b=subprocess.run([BLOOD,"build","-o","engine"],cwd=folder,capture_output=True,text=True,timeout=600)
        if b.returncode: print("\nFULL ENGINE: the pieces did not build together.\n"+(b.stdout+b.stderr)[:3000])
        else:
            ok,notes=engine_judge.engine_test(folder);print(f"\nFULL ENGINE (all {len(done)} functions planned and written by the model): {ok} of {len(notes)} prompts gave exactly the same tokens as the Python\n  The engine and its plan are in {folder}/")
            for q,w,g in notes:
                if w!=g: print(f"  prompt {q}\n    Python {w}\n    Blood  {g}")
    print(f"  took {(time.time()-t0)/60:.1f} min; every step is in {log.name}")
if __name__=="__main__": main()
