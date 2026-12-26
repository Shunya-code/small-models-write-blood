"""Compares the Blood engine's scores with the official transformers code, on the same weights.
usage: compare_random.py MODEL_DIR TOKENS"""
import torch,sys,subprocess,tempfile,numpy as np
OUT=tempfile.mkdtemp()+"/out.bin"
from transformers import AutoModelForCausalLM
d=sys.argv[1]; T=int(sys.argv[2]); torch.manual_seed(1)
m=AutoModelForCausalLM.from_pretrained(d,dtype=torch.float32)
ids=torch.randint(0,m.config.vocab_size,(1,T))
with torch.no_grad(): a=m(ids).logits[0].numpy()
s=",".join(map(str,ids[0].tolist()))
subprocess.run(["../blood/qwen","logits",d,s,OUT],check=True)
b=np.fromfile(OUT,dtype=np.float32).reshape(a.shape)
print("max abs diff",np.abs(a-b).max(),"score std",a.std(),"same top choice %d/%d"%((a.argmax(1)==b.argmax(1)).sum(),T))
with torch.no_grad(): g=m.generate(ids,attention_mask=torch.ones_like(ids),max_new_tokens=20,do_sample=False,eos_token_id=None,pad_token_id=0)[0,T:].tolist()
o=subprocess.run(["../blood/qwen","ids",d,s,"20"],check=True,capture_output=True,text=True).stdout
w=list(map(int,o.splitlines()[0].split()))
print("generated identical",g==w); print(o.splitlines()[1])
