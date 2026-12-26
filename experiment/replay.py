"""Applies the extra habit fixes to answers already saved, without running the model again.
usage: replay.py RESULTS.jsonl PIECE"""
import json,sys
from engine_judge import judge_piece
from habits_extra import fix_extra
rows=[json.loads(l) for l in open(sys.argv[1],encoding="utf8")];rows=[r for r in rows if r["task"]==sys.argv[2]]
seen={};left={}
for r in rows:
    code=fix_extra(r["raw"])
    if code not in seen: seen[code]=judge_piece(sys.argv[2],code)
    r["new"]=seen[code]
good=[r["turn"]+1 for r in rows if r["new"][0]=="pass"]
print(f"{sys.argv[2]}: {len(rows)} saved answers. Correct before: {sum(r['verdict']=='pass' for r in rows)}. With the extra fixes: {len(good)}"+(f" (tries {', '.join(map(str,good))})" if good else ""))
for code,(v,m) in seen.items():
    if v!="pass": left.setdefault(m.splitlines()[0][:170] if m else v,[]).append(code)
for m,c in sorted(left.items(),key=lambda x:-len(x[1])): print(f"\n{len(c)} different answers still fail with: {m}")
if left:
    m,c=max(left.items(),key=lambda x:len(x[1]));print("\nOne of the most common kind:\n"+c[0])
