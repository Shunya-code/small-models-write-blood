"""Runs the model's Python in a separate, limited process: only plain maths on lists is allowed.
Reads {"source","entry","cases"} as JSON; answers what each call returned and, for every function, sample calls and value kinds."""
import ast,copy,json,math,sys
ALLOWED={"range","len","sum","min","max","abs","int","float","list","zip","enumerate","reversed","round","True","False","None"}
METHODS={"append","extend","copy"}

def check(source):
    tree=ast.parse(source);names=[]
    for n in tree.body:
        if isinstance(n,(ast.Import,ast.ImportFrom)):
            if isinstance(n,ast.Import) and all(a.name=="math" and a.asname is None for a in n.names): continue
            raise ValueError("Only `import math` is allowed.")
        if isinstance(n,ast.Expr) and isinstance(n.value,ast.Constant): continue
        if not isinstance(n,ast.FunctionDef): raise ValueError("Write only functions at the top level, no other code.")
        names.append(n.name)
        if n.decorator_list or n.args.defaults or n.args.vararg or n.args.kwarg or n.args.kwonlyargs: raise ValueError(f"{n.name}: use plain parameters, with no default values.")
    for n in ast.walk(tree):
        if isinstance(n,(ast.ClassDef,ast.Lambda,ast.Global,ast.Nonlocal,ast.With,ast.Try,ast.Raise,ast.Delete,ast.Yield,ast.YieldFrom,ast.Await,ast.AsyncFunctionDef)): raise ValueError(f"{type(n).__name__} is not allowed. Use only plain loops, ifs and lists.")
        if isinstance(n,ast.FunctionDef) and any(isinstance(m,ast.FunctionDef) for m in ast.walk(n) if m is not n): raise ValueError(f"{n.name}: do not write functions inside functions.")
        if isinstance(n,ast.Attribute):
            if isinstance(n.value,ast.Name) and n.value.id=="math" and not n.attr.startswith("_"): continue
            if n.attr not in METHODS: raise ValueError(f".{n.attr} is not allowed. Use only plain loops, ifs, lists and math functions.")
        if isinstance(n,ast.Name) and n.id.startswith("__"): raise ValueError("Names with double underscores are not allowed.")
        if isinstance(n,ast.Return) and isinstance(n.value,ast.Tuple): raise ValueError("Each function must return one value, not several.")
    return names

def kind(v):
    if v is None: return "none"
    if isinstance(v,bool): return "bool"
    if isinstance(v,int): return "int" if v>=0 else "neg"
    if isinstance(v,float): return "float"
    if isinstance(v,(bytes,bytearray)): return "bytes"
    if isinstance(v,list):
        k="empty"
        for x in v[:200]: k=join(k,kind(x))
        return "list:"+k
    return "other"

def join(a,b):
    if a==b or b=="empty": return a
    if a=="empty": return b
    if a.startswith("list:") and b.startswith("list:"): return "list:"+join(a[5:],b[5:])
    if {a,b}<={"int","neg","float"}: return "float" if "float" in(a,b) else "neg"
    return "other"

def size(v): return sum(size(x) for x in v) if isinstance(v,list) else len(v) if isinstance(v,bytes) else 1
def out(v): return {"bytes":list(v)} if isinstance(v,bytes) else v

def main():
    import resource
    resource.setrlimit(resource.RLIMIT_CPU,(20,20));resource.setrlimit(resource.RLIMIT_AS,(1<<30,1<<30));resource.setrlimit(resource.RLIMIT_FSIZE,(0,0))
    job=json.load(sys.stdin);names=check(job["source"])
    import builtins
    safe={n:getattr(builtins,n) for n in ALLOWED if hasattr(builtins,n)}
    safe["__import__"]=lambda n,*a,**k:math if n=="math" else (_ for _ in ()).throw(ImportError(n))
    env={"__builtins__":safe,"math":math};exec(compile(job["source"],"plan","exec"),env)
    seen={n:{"calls":[],"kinds":None,"ret":"empty","mut":[],"count":0} for n in names}
    def wrap(n,f):
        params=f.__code__.co_varnames[:f.__code__.co_argcount]
        def g(*a,**k):
            a=list(a)+[k[p] for p in params[len(a):] if p in k]
            before=copy.deepcopy(a);r=f(*a);s=seen[n];s["count"]+=1
            ks=[kind(v) for v in before];after=[kind(v) for v in a];s["kinds"]=[join(join(x,y),z) for x,y,z in zip(s["kinds"] or ks,ks,after)]
            s["ret"]=join(s["ret"],kind(r));changed=[i for i,(x,y) in enumerate(zip(before,a)) if x!=y];s["mut"]=sorted(set(s["mut"])|set(changed))
            if len(s["calls"])<40 and size(before)<900 and not any(c[0]==[out(v) for v in before] for c in s["calls"]): s["calls"].append(([out(v) for v in before],copy.deepcopy(r),[out(v) for v in copy.deepcopy(a)]))
            return r
        return g,list(params)
    params={}
    for n in names: env[n],params[n]=wrap(n,env[n])
    res=[]
    for case in job["cases"]:
        a=[bytes(v["bytes"]) if isinstance(v,dict) else v for v in case];r=env[job["entry"]](*a);res.append([r,[out(v) for v in a]])
    for n in names:
        c=seen[n]["calls"];seen[n]["calls"]=c if len(c)<=5 else [c[0],c[1],c[len(c)//2],c[-2],c[-1]];seen[n]["params"]=params[n]
    json.dump({"results":res,"seen":seen},sys.stdout)

if __name__=="__main__":
    try: main()
    except SyntaxError as e: json.dump({"error":f"Python syntax error on line {e.lineno}: {e.msg}"},sys.stdout)
    except RecursionError: json.dump({"error":"The functions call each other forever."},sys.stdout)
    except Exception as e: json.dump({"error":f"{type(e).__name__}: {e}"[:400]},sys.stdout)
