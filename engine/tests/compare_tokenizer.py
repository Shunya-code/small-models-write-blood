"""Compares the Blood tokenizer with Hugging Face's on real files and random text.
usage: compare_tokenizer.py BLOOD_REPO"""
import sys,random,subprocess,unicodedata,glob,tempfile,os
T=tempfile.mkdtemp()+"/t.txt"
from tokenizers import Tokenizer
d="tiny";t=Tokenizer.from_file(d+"/tokenizer.json");random.seed(5)
R=sys.argv[1].rstrip("/")+"/"
S=[open(f,encoding="utf8").read() for f in ["README.md","README.zh.md","docs/guide/language.md","std/unicode.blood","compiler/README.md"] for f in glob.glob(R+f)]
bits=["'s","'LL","'Re"," ","  ","\n","\r\n","\t","\u00a0","\u3000","a","Word","é","ß","中文","12","½","Ⅷ","!","...","’","😀","👩‍👩‍👧","नमस्ते","சொல்","مرحبا","привет","<|im_end|>","<think>","_","-","'","ſ","\u0085","ก็","\x00","$","the "," x"]
for _ in range(400): S.append("".join(random.choice(bits) for _ in range(random.randint(1,60))))
for _ in range(200): S.append("".join(chr(random.choice([random.randrange(1,0x3000),random.randrange(0x3000,0xd800),random.randrange(0xe000,0x20000)])) for _ in range(80)))
bad=0;n=0
for s in S:
    s=unicodedata.normalize("NFC",s);open(T,"w",encoding="utf8",newline="").write(s)
    a=t.encode(s,add_special_tokens=False).ids;r=subprocess.run(["../blood/qwen","encode",d,T],capture_output=True,text=True)
    b=list(map(int,r.stdout.split())) if r.returncode==0 else r.stderr;n+=len(a)
    if a!=b:
        bad+=1
        if bad<4: print(repr(s[:120]),a[:20],b[:20] if isinstance(b,list) else b[:300])
print(f"{len(S)} texts, {n} tokens, {bad} different")
