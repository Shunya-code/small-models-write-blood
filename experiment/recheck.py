"""Checks saved first moves on `layer` again with the current checker. Does not run the model.
usage: recheck.py RESULTS.jsonl"""
import collections,inspect,json,sys
import whole
from plan_run import apply_step,cases,run_python,join,order,functions
rows=[json.loads(l) for l in open(sys.argv[1],encoding="utf8")];pool={}
for x in rows:
    if x["step"]=="plan" and not x["problem"] and x["entry"]!="layer": pool.update({n:s for n,s in functions(x["code"]).items() if n not in pool})
pool={n:s for n,s in pool.items() if n not in whole.SIGNATURES};pool["layer"]=inspect.getsource(whole.layer).strip()
C=cases()["layer"];want=run_python(join(order("layer",pool),pool),"layer",C)
moves=[];
for x in rows:
    if x["step"]=="move" and x["entry"]=="layer":
        if not x["problem"]: break
        moves.append(x)
def test(x,shift=(0,0)):
    try: return apply_step("layer",pool,C,want,x["code"],shift)[2],""
    except SyntaxError as e: return "","Python syntax error: "+e.msg
    except ValueError as e: return "",str(e)
ok=[];near=[];left=collections.defaultdict(list)
for i,x in enumerate(moves):
    got,why=test(x)
    if got: ok.append((i+1,x["problem"],got));continue
    hit=next(((s,g) for s in [(a,b) for a in range(-2,3) for b in range(-2,3) if a or b] for g in [test(x,s)[0]] if g),None)
    if hit: near.append((i+1,why,hit))
    left[why.split(" lines ")[0][:100] if why.startswith("After") else why[:100]].append(x)
print(f"{len(moves)} saved moves\n  Fine after all, refused only because of my checker: {len(ok)}")
for i,p,g in ok: print(f"    try {i}: {g}   (was: {p[:60]})")
print(f"  Still wrong: {len(moves)-len(ok)}, of which {len(near)} would work with the line numbers moved by 1 or 2")
for i,w,(s,g) in near: print(f"    try {i}: start {s[0]:+d}, end {s[1]:+d} -> {g}")
for w,xs in sorted(left.items(),key=lambda k:-len(k[1])): print(f"  {len(xs)} x {w}")
if left:
    w,xs=max(left.items(),key=lambda k:len(k[1]));print(f"\nAn example of the most common problem ({w}):\n{xs[0]['code'][:1800]}")
