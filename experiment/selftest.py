import json,sys,time
import tasks
if "--new" in sys.argv: tasks.use_new_set()
from tasks import SIGNATURES
from judge import judge
if "--new" in sys.argv: from solutions_new import S,BREAK
else: from solutions import S,BREAK
t=time.time();ok=0
for n,s in S.items():
    code=SIGNATURES[n]+" "+s;a,b=BREAK[n];assert a in s
    good,m=judge(n,code);bad,_=judge(n,SIGNATURES[n]+" "+s.replace(a,b,1));ok+=good=="pass" and bad=="wrong"
    print(f"{n:11} correct: {good:8} broken: {bad}",m[:600])
if "--new" in sys.argv: print("judge correct on",ok,"of",len(S));sys.exit()
for n,c in {"Rust habits":"pub fn dot(a: &[f32], b: &[f32]) -> f32 {\n    let mut t = 0.0;\n    for i in 0..a.len() { t += a[i] * b[i]; }\n    t\n}","endless loop":"pub fn dot(a: [f32], b: [f32]) -> f32 {\n    while true { }\n    0.0\n}","file access":"pub fn dot(a: [f32], b: [f32]) -> f32 { std.sys.Fs.read_text(\"x\") }"}.items():
    v,m=judge("dot",c);print(n,"->",v,"|",m[:250].replace("\n"," "))
print("judge correct on",ok,"of",len(S),f"{time.time()-t:.0f}s")
for e in json.load(open("examples.json")):
    # examples must compile too
    import judge as J,re
    nm=re.search(r"fn (\w+)",e["blood"])[1];J.SIGNATURES[nm]=e["signature"];J.CASES[nm]=[([1.0,-2.0,4.0],)]
    ns={"math":__import__("math")};exec(e["python"],ns);J.expected=lambda _,c,f=ns[nm]:f(*c)
    print("example",nm,judge(nm,e["blood"]))
