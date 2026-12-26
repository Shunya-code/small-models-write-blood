"""Tests one piece on its own, beside known-good versions of the pieces it calls, and builds the whole engine."""
import copy,os,random,re,shutil,subprocess,tempfile
import engine
from engine import PIECES
from engine_solutions import S
from judge import BLOOD,BANNED
HERE=os.path.dirname(os.path.abspath(__file__))

def only(name,code):
    """Drops any other known piece the model wrote again beside the one it was asked for."""
    for other in PIECES:
        if other==name: continue
        m=re.search(r"(?:pub )?fn "+other+r"\(",code)
        if not m: continue
        i=code.find("{",m.start())
        if i<0: continue
        depth=0
        for j in range(i,len(code)):
            depth+={"{":1,"}":-1}.get(code[j],0)
            if depth==0: code=code[:m.start()]+code[j+1:];break
    return code.strip()

def needed(name):
    out=[]
    for n in PIECES[name][1]:
        for x in needed(n)+[n]:
            if x not in out: out.append(x)
    return out

def cases():
    r=random.Random(31);f=lambda n,s=2.0:[round(r.uniform(-s,s),3) for _ in range(n)]
    b=lambda n:[r.randrange(256) if i%2==0 else r.choice([0,0x3e,0x3f,0x40,0xbd,0xbf,0xc0]) for i in range(n)]
    H,F,h,k,d=6,5,4,2,4
    lw=[f(H),f(h*d*H),f(k*d*H),f(k*d*H),f(H*h*d),f(d),f(d),f(H),f(F*H),f(F*H),f(H*F)]
    return {
    "read_u16":[([1,2,3,255],0),([1,2,3,255],2),([0,9,200],1)],
    "widen":[(0x3f80,),(0xbf80,),(0x4049,),(0x3dcd,),(0,),(0xc2f7,),(0x3f01,)],
    "decode_weights":[(b(12),0,6),(b(12),4,3)],
    "add":[(f(5),f(5)),([],[])],"take":[(f(9),2,4),(f(3),0,3)],
    "matmul":[(f(12),f(4),3,4),(f(10),f(2),5,2)],
    "softmax":[(f(6),),([1000.0,1001.0,999.0],)],"argmax":[(f(9),),([1.0,4.0,4.0,2.0],),([-5.0,-2.0,-9.0],)],
    "rms_norm":[(f(8),f(8),1e-6),([0.0,0.0],[1.0,1.0],0.25)],
    "norm_heads":[(f(12),f(4),3,4,1e-6),(f(4),f(2),2,2,0.5)],
    "rotate":[(f(8),5,10000.0),(f(4),0,1000000.0),(f(2),3,100.0)],
    "rotate_heads":[(f(12),3,4,7,1000000.0),(f(4),1,4,2,100.0)],
    "head_rows":[(f(24),3,8,4,4),(f(12),2,6,2,3)],
    "attend":[(f(4),f(12),f(12),3),(f(2),f(2),f(2),1)],
    "attention_heads":[(f(16),f(24),f(24),3,4,2,4),(f(6),f(12),f(12),2,3,3,2)],
    "silu_gate":[(f(6),f(6)),([0.0,20.0,-20.0],f(3))],
    "feed_forward":[(f(4),f(12),f(12),f(12),4,3)],
    "layer":[(f(H),lw,[],[],0,H,F,h,k,d,1e-6,10000.0),(f(H),lw,f(2*k*d),f(2*k*d),2,H,F,h,k,d,1e-6,10000.0)],
    }
CASES=cases()

def lit(v,t):
    if isinstance(v,list): return "["+", ".join(lit(x,"") for x in v)+"]"
    return str(v) if isinstance(v,int) else f"{v:.9f}"

def tests(name):
    sig=PIECES[name][0];head,ret=sig.split(") -> ");params=[p.strip().rsplit(": ",1) for p in head.split("(",1)[1].split(", ")]
    out=["fn near(a: f32, b: f32) -> bool { (a - b).abs() <= 0.0003 * (1.0 + b.abs()) }",""]
    def same(got,want,k): return [f"    let want{k}: Vec<f32> = {lit(want,'')}",f"    assert {got}.len() == want{k}.len()",f"    for i in 0..want{k}.len() {{ assert near({got}[i], want{k}[i]) }}"]
    for n,case in enumerate(CASES[name]):
        args=copy.deepcopy(list(case));e=getattr(engine,name)(*args);out.append(f'test "case {n}" {{');call=[]
        for (p,t),v in zip(params,case):
            m=p.startswith("mut ");p=p.replace("mut ","");own=re.sub(r"^\[(.*)\]$",r"Vec<\1>",t)
            out.append(f"    let in_{p}: {own} = {lit(v,t)}");call.append(("mut " if m else "")+"in_"+p)
        out.append(f"    let got = {name}({', '.join(call)})")
        out+=same("got",e,"") if ret=="Vec<f32>" else [f"    assert near(got, {e:.9f})" if ret=="f32" else f"    assert got == {e}"]
        for (p,t),v in zip(params,args):
            if p.startswith("mut "): out+=same("in_"+p[4:],v,"_"+p[4:])
        out+=["}",""]
    return "\n".join(out)

def judge_piece(name,code,timeout=60):
    if BANNED.search(code): return "banned","Write only the function: no tests, imports, attributes or system access."
    if not re.search(r"\bfn\s+"+name+r"\b",code): return "refused",f"The reply has no function called {name}."
    d=tempfile.mkdtemp(prefix="piece")
    try:
        open(d+"/package.blood","w").write('Package {\n    name: "job"\n    version: "0.1.0"\n}\n')
        open(d+"/main.blood","w").write("namespace job\n\n"+code+"\n")
        if needed(name): open(d+"/parts.blood","w").write("namespace job\n\n"+"\n\n".join(S[n] for n in needed(name))+"\n")
        run=lambda *a:subprocess.run([BLOOD,*a],cwd=d,capture_output=True,text=True,timeout=timeout)
        c=run("check");msg=(c.stdout+c.stderr).replace(d,"")
        if c.returncode: return "refused",msg.strip()[:1500]
        open(d+"/main_tests.blood","w").write("namespace job\n\n"+tests(name))
        t=run("test");msg=(t.stdout+t.stderr).replace(d,"")
        if t.returncode==0 and f"passed={len(CASES[name])} " in msg: return "pass",""
        return ("refused" if "[check] rejected" in msg else "wrong"),("It compiles but gives wrong results." if "[check] rejected" not in msg else msg.strip()[:1500])
    except subprocess.TimeoutExpired: return "wrong","It ran too long; there may be an endless loop."
    finally: shutil.rmtree(d,ignore_errors=True)

def build(folder,pieces,label):
    """Joins the pieces with the fixed glue code and builds the engine. Returns the compiler's message, empty if it built."""
    shutil.rmtree(folder,ignore_errors=True);shutil.copytree(HERE+"/engine_glue",folder)
    open(folder+"/package.blood","w").write('Package {\n    name: "qwen"\n    version: "0.1.0"\n    entry: "qwen.main"\n}\n')
    for n in PIECES: open(f"{folder}/piece_{n}.blood","w",encoding="utf8").write(f"/// Written by: {label[n]}\nnamespace qwen\n\n{pieces[n]}\n")
    r=subprocess.run([BLOOD,"build","-o","engine"],cwd=folder,capture_output=True,text=True,timeout=600)
    return "" if r.returncode==0 else (r.stdout+r.stderr)[:3000]

def engine_test(folder):
    """Same tokens as the Python engine on every test prompt? Returns (matching prompts, details)."""
    tiny=tempfile.mkdtemp(prefix="tiny");engine.make_tiny(tiny);ok=0;notes=[]
    for p in engine.PROMPTS:
        want,_=engine.generate(tiny,p,16)
        try: r=subprocess.run([folder+"/engine","ids",tiny,",".join(map(str,p)),"16"],capture_output=True,text=True,timeout=120);got=[int(x) for x in r.stdout.split()] if r.returncode==0 else (r.stderr[-300:] or "crashed")
        except subprocess.TimeoutExpired: got="ran too long"
        ok+=got==want;notes.append((p,want,got))
    shutil.rmtree(tiny,ignore_errors=True);return ok,notes
