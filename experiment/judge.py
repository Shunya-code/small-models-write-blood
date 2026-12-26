"""Decides whether a piece of Blood is a correct translation: it must compile and match the Python on every test input."""
import os,re,shutil,subprocess,tempfile
from tasks import SIGNATURES,CASES,expected
BLOOD=shutil.which("blood") or os.path.expanduser("~/.blood/bin/blood")
BANNED=re.compile(r"std\.(sys|os|net|ffi)|\bprovide\b|\bextern\b|\btest\s+\"|^\s*@|\bnamespace\b|\bimport\b",re.M)

def extract(reply):
    """The code inside the first ``` fence, or the whole reply."""
    m=re.search(r"```[a-zA-Z]*\n(.*?)(?:```|\Z)",reply,re.S)
    return (m[1] if m else reply).strip()

def lit(v,ints=False):
    if isinstance(v,list): return "["+", ".join(lit(x,ints) for x in v)+"]"
    return str(v) if isinstance(v,int) else f"{v:.9f}"

def tests(name):
    out=["fn near(a: f32, b: f32) -> bool { (a - b).abs() <= 0.0001 * (1.0 + b.abs()) }",""]
    params=re.findall(r"(\w+): (\[?\w+\]?)",SIGNATURES[name].split("->")[0]);ret=SIGNATURES[name].split("-> ")[1]
    for n,case in enumerate(CASES[name]):
        out.append(f'test "case {n}" {{')
        for (p,t),v in zip(params,case): out.append(f"    let in_{p}: {t.replace('[','Vec<').replace(']','>')} = {lit(v)}")
        call=f"{name}({', '.join('in_'+p for p,_ in params)})";e=expected(name,case)
        out.append(f"    let got = {call}")
        if ret.startswith("Vec"):
            out+=[f"    let want: {ret} = {lit(e)}","    assert got.len() == want.len()","    for i in 0..want.len() { assert "+("near(got[i], want[i])" if "f32" in ret else "got[i] == want[i]")+" }"]
        else: out.append(f"    assert near(got, {lit(float(e))})" if ret=="f32" else f"    assert got == {str(e).lower()}")
        out+=["}",""]
    return "\n".join(out)

def judge(name,code,timeout=30):
    """Returns (verdict, message): verdict is pass, wrong (compiled, bad result), refused (did not compile) or banned."""
    if BANNED.search(code): return "banned","Write only the function: no tests, imports, attributes or system access."
    if not re.search(r"\bfn\s+"+name+r"\b",code): return "refused",f"The reply has no function called {name}."
    d=tempfile.mkdtemp(prefix="judge")
    try:
        open(d+"/package.blood","w").write('Package {\n    name: "job"\n    version: "0.1.0"\n}\n')
        open(d+"/main.blood","w").write("namespace job\n\n"+code+"\n")
        run=lambda *a:subprocess.run([BLOOD,*a],cwd=d,capture_output=True,text=True,timeout=timeout)
        c=run("check");msg=(c.stdout+c.stderr).replace(d,"")
        if c.returncode: return "refused",msg.strip()[:1500]
        open(d+"/main_tests.blood","w").write("namespace job\n\n"+tests(name))
        t=run("test");msg=(t.stdout+t.stderr).replace(d,"")
        if t.returncode==0 and f"passed={len(CASES[name])} " in msg: return "pass",""
        return ("refused" if "[check] rejected" in msg else "wrong"),msg.strip()[:1500]
    except subprocess.TimeoutExpired: return "wrong","It ran too long; there may be an endless loop."
    finally: shutil.rmtree(d,ignore_errors=True)
