"""Rewrites habits from Rust and Python into Blood. These rules are about the language only; none knows about a task."""
import re

def _call(code, name, build):
    """Replaces every name(ARG) using build(ARG), matching brackets."""
    while True:
        m=re.search(name+r"\(",code)
        if not m: return code
        depth,i=1,m.end()
        while i<len(code) and depth: depth+={"(":1,")":-1}.get(code[i],0);i+=1
        if depth: return code
        code=code[:m.start()]+build(code[m.end():i-1].strip())+code[i:]

def fix(code):
    code=re.sub(r"\blet mut\b","let",code)
    code=re.sub(r";[ \t]*$","",code,flags=re.M)
    code=re.sub(r"vec!\[\s*([^;\]]+);\s*([^\]]+)\]",r"Vec.filled(\2, \1)",code).replace("vec![","[")
    code=code.replace("::<","<").replace("::",".")
    code=_call(code,r"\bVec(?:<\w+>)?\.(?:new|with_capacity)(?:<\w+>)?",lambda a:"[]")
    code=re.sub(r"(?<!&)&(?!&)(mut )?(?=[\[\w(])","",code)
    code=re.sub(r" as (f32|u64|u32)\b",r".to_\1()",code).replace(" as usize",".to_u64()")
    code=re.sub(r"\busize\b","u64",code)
    code=code.replace(".append(",".push(")
    for f in("exp","sqrt","abs"): code=_call(code,r"(?<![\w.])(?:std\.)?(?:math|f32)\."+f,lambda a,f=f:f"({a}).{f}()")
    code=_call(code,r"(?<![\w.])len",lambda a:f"{a}.len()")
    code=_call(code,r"(?<![\w.])range",lambda a:"..".join(x.strip() for x in a.split(",",1)) if "," in a else f"0..{a}")
    return code

HINTS=[("let mut","Delete the word `mut`. Write `let x = ...`."),("math","There is no `math`. Write `v.exp()` or `(-v).exp()` or `v.sqrt()`."),("append","Use `out.push(v)`."),("path uses dots","Never use `::`. For an empty list write `let out: Vec<f32> = []`."),("no function called","Keep the function name and first line exactly as given.")]

def hint(why): return next((h for k,h in HINTS if k in why),"")
