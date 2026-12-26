"""Speed of the Blood engine and the official transformers code: one at a time, taking turns; medians.
usage: bench.py MODEL_DIR [ROUNDS]"""
import subprocess,sys,os,re,random,statistics as st,resource
d=sys.argv[1];rounds=int(sys.argv[2]) if len(sys.argv)>2 else 5;random.seed(3)
here=os.path.dirname(os.path.abspath(__file__));avx2={"MKL_ENABLE_INSTRUCTIONS":"AVX2","ONEDNN_MAX_CPU_ISA":"AVX2","ATEN_CPU_CAPABILITY":"avx2"}
def go(cmd,env):
    p=subprocess.Popen(cmd,stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,text=True,env={**os.environ,**env});o=p.stdout.read();_,s,ru=os.wait4(p.pid,0)
    assert s==0,o;f=lambda k:float(re.search(k+r" ([\d.]+)",o)[1]);return f("load_ms"),f("prompt_ms"),f("decode_ms_per_token"),ru.ru_maxrss/1024
print(f"{'':34}{'load s':>8}{'prompt tok/s':>14}{'gen tok/s':>11}{'peak MB':>9}")
for n in (128,512):
    ids=",".join(str(random.randrange(151643)) for _ in range(n));T=[sys.executable,here+"/bench_torch.py",d,ids,"32"]
    R={"Blood":([here+"/blood/qwen","ids",d,ids,"32"],{}),"PyTorch 32-bit":(T+["float32"],{}),"PyTorch 32-bit, AVX2 only":(T+["float32"],avx2),"PyTorch 16-bit":(T+["bfloat16"],{}),"PyTorch 16-bit, AVX2 only":(T+["bfloat16"],avx2)}
    res={k:[] for k in R}
    for _ in range(rounds):
        for k,(c,e) in R.items(): res[k].append(go(c,e))
    for k,v in res.items():
        l,p,q,m=(st.median(x) for x in zip(*v));print(f"{k+f', {n}-token prompt':34}{l/1e3:8.2f}{n/p*1e3:14.0f}{1e3/q:11.1f}{m:9.0f}",flush=True)
