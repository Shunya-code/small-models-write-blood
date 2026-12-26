"""Can a small model translate Python to Blood, a language it was never trained on?

usage: run.py MODEL [--samples 5] [--fixes 3] [--smart] [--new] [--url http://localhost:11434/v1]   (Ollama or any OpenAI-style server)
       run.py FOLDER --local                                                      (a Hugging Face model folder)
"""
import argparse,inspect,json,os,re,time,urllib.error,urllib.request
import tasks
from judge import judge,extract
from habits import fix,hint
here=os.path.dirname(os.path.abspath(__file__))
SHEET=open(here+"/cheatsheet.md").read();EXAMPLES=json.load(open(here+"/examples.json"))
ASK="Translate this Python function to the Blood programming language. Use exactly this signature:\n{sig}\n\nPython:\n```python\n{py}\n```\n\nReply with only the Blood function in one code block."

def prompt(name,helped):
    msgs=[]
    if helped:
        msgs.append({"role":"system","content":SHEET})
        for e in EXAMPLES: msgs+=[{"role":"user","content":ASK.format(sig=e["signature"],py=e["python"])},{"role":"assistant","content":"```blood\n"+e["blood"]+"\n```"}]
    return msgs+[{"role":"user","content":ASK.format(sig=tasks.SIGNATURES[name],py=inspect.getsource(getattr(tasks,name)).strip())}]

def retry_prompt(name,code,why):
    """A fresh request instead of a long conversation, so the model is not led to copy its own mistakes."""
    msgs=prompt(name,True)
    msgs[-1]={"role":"user","content":msgs[-1]["content"]+f"\n\nAn earlier attempt was wrong:\n```\n{code}\n```\nProblem: {why.splitlines()[0][:300] if why else 'wrong result'}\n{hint(why)}\nWrite a corrected version."}
    return msgs

def smart(a,ask,names,log):
    """Cheat sheet, then automatic habit fixes, then retries in a fresh prompt."""
    t0=time.time();total=[0,0,0];solved=[0,0,0]
    for n in names:
        c=[0,0,0]
        for s in range(a.samples):
            msgs=prompt(n,True)
            for turn in range(1+a.fixes):
                raw=extract(re.sub(r"<think>.*?</think>","",ask(msgs,1000*s+turn),flags=re.S));code=fix(raw)
                v,why=judge(n,raw);first=v
                if v!="pass" and code!=raw: v,why=judge(n,code)
                log.write(json.dumps({"task":n,"sample":s,"turn":turn,"raw_verdict":first,"verdict":v,"raw":raw,"code":code,"message":why},ensure_ascii=False)+"\n");log.flush()
                if turn==0: c[0]+=first=="pass";c[1]+=v=="pass"
                if v=="pass": c[2]+=1;break
                msgs=retry_prompt(n,code,why)
        for i in range(3): total[i]+=c[i];solved[i]+=c[i]>0
        print(f"{n:11} cheat sheet {c[0]}/{a.samples}   + habit fixes {c[1]}/{a.samples}   + fresh retries {c[2]}/{a.samples}",flush=True)
    k=len(names)*a.samples;print(f"\n{a.model}, smart mode: correct answers out of {k}, and functions solved at least once out of {len(names)}")
    for i,l in enumerate(("Cheat sheet and 2 examples","Same, plus automatic habit fixes",f"Same, plus up to {a.fixes} fresh retries")): print(f"  {l:48}{total[i]:4}  ({100*total[i]//k}%){solved[i]:5} solved")
    print(f"  took {(time.time()-t0)/60:.1f} min; every attempt is in {log.name}")

def server(url,model,temp):
    def ask(msgs,seed):
        body=json.dumps({"model":model,"messages":msgs,"temperature":temp,"seed":seed,"max_tokens":2000}).encode()
        r=urllib.request.Request(url.rstrip("/")+"/chat/completions",body,{"Content-Type":"application/json","Authorization":"Bearer none"})
        try: return json.load(urllib.request.urlopen(r,timeout=600))["choices"][0]["message"]["content"] or ""
        except urllib.error.HTTPError as e: raise SystemExit(f"The model server refused the request: {e.read().decode(errors='replace')[:300]}\nIf the model is missing, run: ollama pull {model}")
        except urllib.error.URLError as e: raise SystemExit(f"Could not reach the model at {url}: {e.reason}. Is Ollama running?")
    return ask

def local(folder,temp):
    import torch
    from transformers import AutoModelForCausalLM,AutoTokenizer
    dev="cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    t=AutoTokenizer.from_pretrained(folder);m=AutoModelForCausalLM.from_pretrained(folder,dtype=torch.bfloat16).to(dev)
    def ask(msgs,seed):
        torch.manual_seed(seed);x=t.apply_chat_template(msgs,add_generation_prompt=True,return_tensors="pt",return_dict=True,enable_thinking=False).to(dev)
        o=m.generate(**x,max_new_tokens=700,do_sample=True,temperature=temp,pad_token_id=t.pad_token_id or t.eos_token_id)
        return t.decode(o[0,x["input_ids"].shape[1]:],skip_special_tokens=True)
    return ask

def main():
    p=argparse.ArgumentParser(usage=__doc__);p.add_argument("model");p.add_argument("--samples",type=int,default=5);p.add_argument("--fixes",type=int,default=3)
    p.add_argument("--url",default="http://localhost:11434/v1");p.add_argument("--local",action="store_true");p.add_argument("--new",action="store_true");p.add_argument("--smart",action="store_true");p.add_argument("--temp",type=float,default=0.6);p.add_argument("--tasks")
    a=p.parse_args()
    if a.new: tasks.use_new_set()
    a.tasks=a.tasks or ",".join(tasks.SIGNATURES);ask=local(a.model,a.temp) if a.local else server(a.url,a.model,a.temp);names=a.tasks.split(",")
    log=open(f"results-{re.sub(r'[^A-Za-z0-9.]+','_',a.model).strip('_')}{'-new' if a.new else ''}{'-smart' if a.smart else ''}.jsonl","w",encoding="utf8");t0=time.time()
    if a.smart: return smart(a,ask,names,log)
    score={n:{"bare":0,"compiled":0,"sheet":0,"fixed":0} for n in names}
    for n in names:
        for s in range(a.samples):
            for helped in (False,True):
                msgs=prompt(n,helped)
                for turn in range(1+(a.fixes if helped else 0)):
                    reply=re.sub(r"<think>.*?</think>","",ask(msgs,1000*s+turn),flags=re.S);code=extract(reply);v,why=judge(n,code)
                    log.write(json.dumps({"task":n,"sample":s,"help":helped,"turn":turn,"verdict":v,"code":code,"message":why},ensure_ascii=False)+"\n");log.flush()
                    if not helped: score[n]["bare"]+=v=="pass"
                    elif turn==0: score[n]["sheet"]+=v=="pass";score[n]["compiled"]+=v in("pass","wrong")
                    if v=="pass":
                        if helped: score[n]["fixed"]+=1
                        break
                    msgs=msgs+[{"role":"assistant","content":f"```blood\n{code}\n```"},{"role":"user","content":f"That is not right yet. The Blood tools say:\n{why[:900]}\n\nReply with only the corrected Blood function in one code block."}]
        c=score[n];print(f"{n:11} no help {c['bare']}/{a.samples}   cheat sheet {c['sheet']}/{a.samples} (compiled {c['compiled']})   + error feedback {c['fixed']}/{a.samples}",flush=True)
    k=len(names)*a.samples;T=lambda x:sum(c[x] for c in score.values());U=lambda x:sum(c[x]>0 for c in score.values())
    print(f"\n{a.model}: correct answers out of {k}, and functions solved at least once out of {len(names)}")
    for x,l in(("bare","No help"),("sheet","Cheat sheet and 2 examples"),("fixed",f"Same, plus up to {a.fixes} fixes from compiler errors")): print(f"  {l:48}{T(x):4}  ({100*T(x)//k}%){U(x):5} solved")
    print(f"  took {(time.time()-t0)/60:.1f} min; every attempt is in {log.name}")
if __name__=="__main__": main()
