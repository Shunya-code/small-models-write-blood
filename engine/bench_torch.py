"""Times the official transformers code: prompt reading and per-token generation, 2 threads."""
import torch,sys,time
from transformers import AutoModelForCausalLM
d,ids,n,dt=sys.argv[1],list(map(int,sys.argv[2].split(","))),int(sys.argv[3]),sys.argv[4]
t=time.perf_counter();m=AutoModelForCausalLM.from_pretrained(d,dtype=getattr(torch,dt)).eval();load=time.perf_counter()-t
x=torch.tensor([ids]);out=[]
def run(x,n):
    with torch.inference_mode():
        t0=time.perf_counter();r=m(x,use_cache=True,logits_to_keep=1);k=r.logits[0,-1].argmax().view(1,1);t1=time.perf_counter()
        o=[k.item()]
        for _ in range(n-1):
            r=m(k,past_key_values=r.past_key_values,use_cache=True);k=r.logits[0,-1].argmax().view(1,1);o.append(k.item())
        return t1-t0,(time.perf_counter()-t1)/(n-1),o
run(x[:,:8],3) # warm up
p,q,o=run(x,n)
import resource
print(f"torch {dt} threads {torch.get_num_threads()} load_ms {load*1e3:.0f} prompt_tokens {len(ids)} prompt_ms {p*1e3:.0f} decode_ms_per_token {q*1e3:.1f} peak_mb {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss//1024} first {o[:4]}")
