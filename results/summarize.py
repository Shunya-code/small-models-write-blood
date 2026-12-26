"""Recomputes the scores in docs/results.md from the saved answers. usage: summarize.py [FILE.jsonl ...]"""
import collections,glob,json,os,sys
def tasks(rows): return list(dict.fromkeys(r["task"] for r in rows))
def show(path):
    rows=[json.loads(l) for l in open(path,encoding="utf8") if l.strip()];print(f"\n{os.path.basename(path)}")
    if not rows: print("  empty");return
    if "shown" in rows[0]:
        for k in("old","new"):
            R=[r for r in rows if r["message"]==k];print(f"  {k} message  {len({(r['task'],r['run']) for r in R if r['verdict']=='pass'}):3} of {len({(r['task'],r['run']) for r in R})}")
        return
    if "step" in rows[0]:
        plans=collections.Counter((r["entry"],r["step"],not r["problem"]) for r in rows if r["step"] in("plan","move"))
        for (e,s,ok),n in sorted(plans.items()): print(f"  {e}: {n} {s}{'s' if n!=1 else ''} {'accepted' if ok else 'refused'}")
        print("  translated:",", ".join(tasks([r for r in rows if r["step"]=="translate" and r["verdict"]=="pass"])) or "nothing");return
    good=lambda r,k="verdict":r[k]=="pass"
    if "sample" in rows[0]:
        n=len({(r["task"],r["sample"]) for r in rows});line=lambda t,s:print(f"  {t:34}{len(s):4} of {n}")
        key=lambda r:(r["task"],r["sample"])
        if "help" in rows[0]:
            line("no help",{key(r) for r in rows if not r["help"] and good(r)});line("cheat sheet",{key(r) for r in rows if r["help"] and r["turn"]==0 and good(r)});line("+ compiler errors in a long chat",{key(r) for r in rows if r["help"] and good(r)})
        else:
            line("cheat sheet",{key(r) for r in rows if r["turn"]==0 and good(r,"raw_verdict")});line("+ habit fixes",{key(r) for r in rows if r["turn"]==0 and good(r)});line("+ fresh retries",{key(r) for r in rows if good(r)})
        return
    n=len(tasks(rows));solved={r["task"] for r in rows if good(r)}
    print(f"  first try, as written   {sum(r['turn']==0 and good(r,'raw_verdict') for r in rows):3} of {n}\n  first try, habit fixes  {sum(r['turn']==0 and good(r) for r in rows):3} of {n}\n  all tries (up to {max(r['turn'] for r in rows)+1})     {len(solved):3} of {n}")
    if len(solved)<n: print("  not solved:",", ".join(t for t in tasks(rows) if t not in solved))
here=os.path.dirname(os.path.abspath(__file__));files=sys.argv[1:] or sorted(glob.glob(here+"/*.jsonl"))
if not files: print("No results files here yet.")
for f in files: show(f)
