"""More habit fixes, added AFTER seeing the 1.5B model fail on rotate. Kept apart from habits.py, so scores that use them are reported separately.
They complete the same rule habits.py has for exp, sqrt and abs, and know nothing about any task."""
import re
from habits import fix,_call

def _split(args):
    depth=0
    for i,c in enumerate(args):
        depth+={"(":1,"[":1,")":-1,"]":-1}.get(c,0)
        if c=="," and depth==0: return args[:i].strip(),args[i+1:].strip()
    return args.strip(),None

def _pow(args):
    a,b=_split(args)
    return f"({a}).pow({b})" if b else f"({a}).pow()"

def fix_extra(code):
    code=re.sub(r" as f64\b",".to_f32()",code);code=re.sub(r" as (i32|i64|u8)\b",r".to_\1()",code)
    code=fix(code)
    where=r"(?<![\w.])(?:std\.)?(?:math|f32|f64)\."
    code=_call(code,r"(?<![\w.])(?:std\.)?(?:math|f64)\.powf?",_pow)
    for f in("cos","sin","tan","floor"): code=_call(code,where+f,lambda a,f=f:f"({a}).{f}()")
    code=code.replace(".powf(",".pow(")
    return re.sub(r"\bf64\b","f32",code)
