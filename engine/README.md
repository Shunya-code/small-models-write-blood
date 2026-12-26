# A faster Qwen3 engine in Blood

This engine was written before the experiment. It uses SIMD and several CPU cores, and needs nothing beyond Blood's standard library. It reads the official Hugging Face files unchanged.

**It has not been run on Qwen's real weights yet.** All checks used random weights in the same format.

```sh
pip install -U huggingface_hub torch transformers numpy
hf download Qwen/Qwen3-0.6B --local-dir Qwen3-0.6B
(cd blood && blood build -o qwen)
blood/qwen chat Qwen3-0.6B "What is the capital of France?"
python3 compare.py Qwen3-0.6B   # same tokens, scores and answers as PyTorch?
python3 bench.py Qwen3-0.6B     # speed and memory against PyTorch
```

## Check it without the real weights

```sh
cd tests
python3 make_random_models.py             # a tiny model and a full-size one, about 1.2 GB
python3 compare_random.py tiny 50
python3 compare_random.py big 512
python3 make_tokenizer.py PATH_TO_BLOOD_REPO
python3 compare_tokenizer.py PATH_TO_BLOOD_REPO
```

The tokenizer test uses a checkout of the Blood repository as sample text.

## The C version

`c/qwen.c` follows the same algorithm. It is fixed to the 0.6B size, takes token numbers instead of text, and leaves out bounds and overflow checks.

```sh
gcc -O3 -march=x86-64-v3 -ffp-contract=off -fopenmp c/qwen.c -o c/qwen_c -lm
c/qwen_c ids Qwen3-0.6B 1,2,3 20
```

For AVX-512, use `-march=native -DWIDE`.

## Limits

- It always picks the likeliest token, handles one message at a time and has thinking turned off.
- It needs bfloat16 weights in a single `model.safetensors` file.
- Text is not normalised to Unicode NFC first.
