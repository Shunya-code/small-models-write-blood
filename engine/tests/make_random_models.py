"""Makes random-weight Qwen3 models in the official file format: a tiny one and a full 0.6B-size one."""
import torch, sys, os
from transformers import Qwen3Config, Qwen3ForCausalLM
big=dict(hidden_size=1024,intermediate_size=3072,num_hidden_layers=28,num_attention_heads=16,num_key_value_heads=8,head_dim=128,vocab_size=151936,max_position_embeddings=40960)
tiny=dict(hidden_size=64,intermediate_size=192,num_hidden_layers=3,num_attention_heads=4,num_key_value_heads=2,head_dim=32,vocab_size=1000,max_position_embeddings=40960)
for name,kw in (("tiny",tiny),("big",big)):
    torch.manual_seed(7)
    c=Qwen3Config(rms_norm_eps=1e-6,tie_word_embeddings=True,rope_parameters={"rope_type":"default","rope_theta":1000000.0},**kw)
    with torch.device("cpu"): m=Qwen3ForCausalLM._from_config(c,dtype=torch.bfloat16)
    # Make norm scales non-trivial, so an unused or swapped one would show.
    for n,p in m.named_parameters():
        if "norm" in n: p.data=(1+0.3*torch.randn_like(p.float())).to(torch.bfloat16)
    m.save_pretrained(name); print(name,sum(p.numel() for p in m.parameters())/1e6,"M",os.listdir(name)); del m
