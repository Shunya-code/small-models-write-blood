"""Trains a small stand-in tokenizer with the same settings as Qwen's, to test the Blood tokenizer.
usage: make_tokenizer.py BLOOD_REPO"""
from tokenizers import Tokenizer,models,pre_tokenizers,normalizers,decoders,trainers,Regex
import glob,os,sys
pat=r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
t=Tokenizer(models.BPE());t.normalizer=normalizers.NFC()
t.pre_tokenizer=pre_tokenizers.Sequence([pre_tokenizers.Split(Regex(pat),"isolated"),pre_tokenizers.ByteLevel(add_prefix_space=False,use_regex=False)])
t.decoder=decoders.ByteLevel()
R=sys.argv[1].rstrip("/")+"/"
t.train([R+"README.md",R+"README.zh.md",R+"README.zht.md"]+glob.glob(R+"docs/**/*.md",recursive=True),trainers.BpeTrainer(vocab_size=20000,initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),special_tokens=[]))
t.add_special_tokens(["<|endoftext|>","<|im_start|>","<|im_end|>"]);t.add_tokens(["<think>","</think>"])
os.makedirs("tiny",exist_ok=True);t.save("tiny/tokenizer.json");print(t.get_vocab_size())
