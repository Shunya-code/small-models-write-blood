"""Checks the Blood engine against the official transformers code on the same weights.
usage: compare.py MODEL_DIR"""
import torch,sys,subprocess,os,tempfile,numpy as np
from transformers import AutoModelForCausalLM
from tokenizers import Tokenizer
d=sys.argv[1];exe=os.path.join(os.path.dirname(os.path.abspath(__file__)),"blood","qwen");tmp=tempfile.mkdtemp()
t=Tokenizer.from_file(d+"/tokenizer.json");m=AutoModelForCausalLM.from_pretrained(d,dtype=torch.float32).eval()
P=["What is the capital of France?","Explain photosynthesis in two sentences.","Write a Python function that reverses a string.","भारत की राजधानी क्या है?","If I have 3 apples and buy 5 more, then eat 2, how many are left?","Write a haiku about rain."]
run=lambda *a:subprocess.run([exe,*a],check=True,capture_output=True).stdout
same_tokens=same_top=positions=same_text=0;worst=0.0
for p in P:
    s=f"<|im_start|>user\n{p}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";ids=t.encode(s,add_special_tokens=False).ids
    f=tmp+"/t.txt";open(f,"w",encoding="utf8",newline="").write(s);same_tokens+=ids==list(map(int,run("encode",d,f).split()))
    x=torch.tensor([ids]);c=",".join(map(str,ids));run("logits",d,c,tmp+"/o.bin")
    with torch.inference_mode(): a=m(x).logits[0].numpy()
    b=np.fromfile(tmp+"/o.bin",np.float32).reshape(a.shape);worst=max(worst,float(np.abs(a-b).max()));same_top+=int((a.argmax(1)==b.argmax(1)).sum());positions+=len(ids)
    # generation_config.json asks for sampling; both sides take the likeliest token instead.
    m.generation_config.temperature=m.generation_config.top_p=m.generation_config.top_k=None
    g=m.generate(x,attention_mask=torch.ones_like(x),max_new_tokens=100,do_sample=False,eos_token_id=t.token_to_id("<|im_end|>"),pad_token_id=t.token_to_id("<|endoftext|>"))[0,len(ids):].tolist()
    g=[i for i in g if i!=t.token_to_id("<|im_end|>")];o=run("chat",d,p,"100")[:-1].decode("utf8","replace");w=t.decode(g,skip_special_tokens=False);same_text+=o==w
    print(f"\n> {p}\n{o}"+("" if o==w else f"\n[PyTorch said] {w}"))
print(f"\nprompts split into the same tokens: {same_tokens}/{len(P)}\nlargest score difference: {worst:.6f}\nsame top choice: {same_top}/{positions}\nanswers identical: {same_text}/{len(P)}")
