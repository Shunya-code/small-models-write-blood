"""Qwen3 in plain Python: no PyTorch, no numpy, one token at a time. PIECES lists the functions a model must translate."""
import json,math,struct

def read_u16(data, at):
    return data[at] + data[at + 1] * 256

def widen(bits):
    # turns the 16 bits of a bfloat16 number into its value
    sign = 1.0
    rest = bits
    if rest >= 32768:
        sign = -1.0
        rest -= 32768
    exponent = rest // 128
    if exponent == 0:
        return 0.0
    value = 1.0 + (rest % 128) / 128.0
    while exponent > 127:
        value *= 2.0
        exponent -= 1
    while exponent < 127:
        value /= 2.0
        exponent += 1
    return sign * value

def decode_weights(data, start, count):
    out = []
    for i in range(count):
        out.append(widen(read_u16(data, start + 2 * i)))
    return out

def add(a, b):
    out = []
    for i in range(len(a)):
        out.append(a[i] + b[i])
    return out

def take(x, start, count):
    out = []
    for i in range(count):
        out.append(x[start + i])
    return out

def matmul(w, x, rows, cols):
    # w holds rows * cols numbers, one row after another
    out = []
    for r in range(rows):
        total = 0.0
        for c in range(cols):
            total += w[r * cols + c] * x[c]
        out.append(total)
    return out

def softmax(x):
    top = x[0]
    for v in x:
        if v > top:
            top = v
    out = []
    total = 0.0
    for v in x:
        e = math.exp(v - top)
        out.append(e)
        total += e
    for i in range(len(out)):
        out[i] = out[i] / total
    return out

def argmax(x):
    best = 0
    for i in range(len(x)):
        if x[i] > x[best]:
            best = i
    return best

def rms_norm(x, scale, eps):
    total = 0.0
    for v in x:
        total += v * v
    k = 1.0 / math.sqrt(total / len(x) + eps)
    out = []
    for i in range(len(x)):
        out.append(x[i] * k * scale[i])
    return out

def norm_heads(x, scale, heads, d, eps):
    # x holds one row of d numbers per head
    out = []
    for h in range(heads):
        row = rms_norm(take(x, h * d, d), scale, eps)
        for v in row:
            out.append(v)
    return out

def rotate(x, pos, theta):
    half = len(x) // 2
    out = [0.0] * len(x)
    for i in range(half):
        angle = pos / math.pow(theta, i / half)
        c = math.cos(angle)
        s = math.sin(angle)
        out[i] = x[i] * c - x[half + i] * s
        out[half + i] = x[half + i] * c + x[i] * s
    return out

def rotate_heads(x, heads, d, pos, theta):
    out = []
    for h in range(heads):
        row = rotate(take(x, h * d, d), pos, theta)
        for v in row:
            out.append(v)
    return out

def head_rows(history, count, width, start, d):
    # history holds count rows of width numbers; keep d numbers of each row, from start
    out = []
    for p in range(count):
        for i in range(d):
            out.append(history[p * width + start + i])
    return out

def attend(query, keys, values, count):
    # keys and values each hold count rows of len(query) numbers
    d = len(query)
    scores = matmul(keys, query, count, d)
    for p in range(count):
        scores[p] = scores[p] / math.sqrt(d)
    weights = softmax(scores)
    out = [0.0] * d
    for p in range(count):
        for i in range(d):
            out[i] += weights[p] * values[p * d + i]
    return out

def attention_heads(q, keys, values, count, heads, kv_heads, d):
    out = []
    share = heads // kv_heads
    for h in range(heads):
        start = (h // share) * d
        head_keys = head_rows(keys, count, kv_heads * d, start, d)
        head_values = head_rows(values, count, kv_heads * d, start, d)
        mixed = attend(take(q, h * d, d), head_keys, head_values, count)
        for v in mixed:
            out.append(v)
    return out

def silu_gate(gate, up):
    out = []
    for i in range(len(gate)):
        out.append(gate[i] / (1.0 + math.exp(-gate[i])) * up[i])
    return out

def feed_forward(x, gate_w, up_w, down_w, hidden, ffn):
    gate = matmul(gate_w, x, ffn, hidden)
    up = matmul(up_w, x, ffn, hidden)
    return matmul(down_w, silu_gate(gate, up), hidden, ffn)

def layer(x, w, keys, values, pos, hidden, ffn, heads, kv_heads, d, eps, theta):
    # w is the list of this layer's weights; keys and values grow by one row
    h = rms_norm(x, w[0], eps)
    q = matmul(w[1], h, heads * d, hidden)
    k = matmul(w[2], h, kv_heads * d, hidden)
    v = matmul(w[3], h, kv_heads * d, hidden)
    q2 = rotate_heads(norm_heads(q, w[5], heads, d, eps), heads, d, pos, theta)
    k2 = rotate_heads(norm_heads(k, w[6], kv_heads, d, eps), kv_heads, d, pos, theta)
    for n in k2:
        keys.append(n)
    for n in v:
        values.append(n)
    mixed = attention_heads(q2, keys, values, pos + 1, heads, kv_heads, d)
    y = add(x, matmul(w[4], mixed, hidden, heads * d))
    h2 = rms_norm(y, w[7], eps)
    return add(y, feed_forward(h2, w[8], w[9], w[10], hidden, ffn))

# In building order. Each piece may call the ones named beside it.
PIECES = {
    "read_u16": ("pub fn read_u16(data: [u8], at: u64) -> u32", []),
    "widen": ("pub fn widen(bits: u32) -> f32", []),
    "decode_weights": ("pub fn decode_weights(data: [u8], start: u64, count: u64) -> Vec<f32>", ["read_u16", "widen"]),
    "add": ("pub fn add(a: [f32], b: [f32]) -> Vec<f32>", []),
    "take": ("pub fn take(x: [f32], start: u64, count: u64) -> Vec<f32>", []),
    "matmul": ("pub fn matmul(w: [f32], x: [f32], rows: u64, cols: u64) -> Vec<f32>", []),
    "softmax": ("pub fn softmax(x: [f32]) -> Vec<f32>", []),
    "argmax": ("pub fn argmax(x: [f32]) -> u64", []),
    "rms_norm": ("pub fn rms_norm(x: [f32], scale: [f32], eps: f32) -> Vec<f32>", []),
    "norm_heads": ("pub fn norm_heads(x: [f32], scale: [f32], heads: u64, d: u64, eps: f32) -> Vec<f32>", ["take", "rms_norm"]),
    "rotate": ("pub fn rotate(x: [f32], pos: u64, theta: f32) -> Vec<f32>", []),
    "rotate_heads": ("pub fn rotate_heads(x: [f32], heads: u64, d: u64, pos: u64, theta: f32) -> Vec<f32>", ["take", "rotate"]),
    "head_rows": ("pub fn head_rows(history: [f32], count: u64, width: u64, start: u64, d: u64) -> Vec<f32>", []),
    "attend": ("pub fn attend(query: [f32], keys: [f32], values: [f32], count: u64) -> Vec<f32>", ["matmul", "softmax"]),
    "attention_heads": ("pub fn attention_heads(q: [f32], keys: [f32], values: [f32], count: u64, heads: u64, kv_heads: u64, d: u64) -> Vec<f32>", ["take", "head_rows", "attend"]),
    "silu_gate": ("pub fn silu_gate(gate: [f32], up: [f32]) -> Vec<f32>", []),
    "feed_forward": ("pub fn feed_forward(x: [f32], gate_w: [f32], up_w: [f32], down_w: [f32], hidden: u64, ffn: u64) -> Vec<f32>", ["matmul", "silu_gate"]),
    "layer": ("pub fn layer(x: [f32], w: [Vec<f32>], mut keys: Vec<f32>, mut values: Vec<f32>, pos: u64, hidden: u64, ffn: u64, heads: u64, kv_heads: u64, d: u64, eps: f32, theta: f32) -> Vec<f32>", ["rms_norm", "matmul", "rotate_heads", "norm_heads", "attention_heads", "add", "feed_forward"]),
}

NAMES = ["input_layernorm", "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj", "self_attn.q_norm", "self_attn.k_norm", "post_attention_layernorm", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"]

def generate(folder, prompt, count):
    """Returns the likeliest tokens after prompt, and the narrowest lead a chosen token had over the runner-up."""
    c = json.load(open(folder + "/config.json"));data = open(folder + "/model.safetensors", "rb").read()
    n = struct.unpack("<Q", data[:8])[0];header = json.loads(data[8:8 + n])
    def tensor(name):
        a, b = header[name + ".weight"]["data_offsets"]
        return decode_weights(data, 8 + n + a, (b - a) // 2)
    hidden, heads, kv, d = c["hidden_size"], c["num_attention_heads"], c["num_key_value_heads"], c["head_dim"]
    embed = tensor("model.embed_tokens");norm = tensor("model.norm");head = embed if c["tie_word_embeddings"] else tensor("lm_head")
    layers = [[tensor(f"model.layers.{i}.{x}") for x in NAMES] for i in range(c["num_hidden_layers"])]
    keys = [[] for _ in layers];values = [[] for _ in layers];made = [];lead = 1e9;tokens = list(prompt);pos = 0
    while len(made) < count:
        x = take(embed, tokens[pos] * hidden, hidden)
        for i, w in enumerate(layers): x = layer(x, w, keys[i], values[i], pos, hidden, c["intermediate_size"], heads, kv, d, c["rms_norm_eps"], c["rope_theta"])
        pos += 1
        if pos == len(tokens):
            s = matmul(head, rms_norm(x, norm, c["rms_norm_eps"]), c["vocab_size"], hidden);b = argmax(s)
            lead = min(lead, s[b] - max(v for i, v in enumerate(s) if i != b));tokens.append(b);made.append(b)
    return made, lead

def make_tiny(folder, seed=4):
    """Writes a tiny random Qwen3 model in the official file format."""
    import os,random
    r = random.Random(seed);os.makedirs(folder, exist_ok=True)
    c = dict(model_type="qwen3", architectures=["Qwen3ForCausalLM"], hidden_size=32, intermediate_size=48, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2, head_dim=8, vocab_size=200, rms_norm_eps=1e-6, rope_theta=1000000.0, tie_word_embeddings=True, max_position_embeddings=4096, hidden_act="silu", attention_bias=False)
    json.dump(c, open(folder + "/config.json", "w"))
    H, F, Q, K, D = 32, 48, 32, 16, 8;shapes = [[H], [Q, H], [K, H], [K, H], [H, Q], [D], [D], [H], [F, H], [F, H], [H, F]]
    T = {"model.embed_tokens": [200, H], "model.norm": [H]}
    for i in range(2): T.update({f"model.layers.{i}.{n}": s for n, s in zip(NAMES, shapes)})
    head = {"__metadata__": {"format": "pt"}};body = b""
    for name, s in T.items():
        n = math.prod(s);v = [(1 + 0.3 * r.gauss(0, 1)) if "norm" in name else r.gauss(0, 0.35) for _ in range(n)]
        raw = b"".join(struct.pack("<f", x)[2:] for x in v);head[name + ".weight"] = {"dtype": "BF16", "shape": s, "data_offsets": [len(body), len(body) + len(raw)]};body += raw
    h = json.dumps(head).encode();h += b" " * (-len(h) % 8);open(folder + "/model.safetensors", "wb").write(struct.pack("<Q", len(h)) + h + body)

PROMPTS = [[5, 17, 42, 100, 3], [199, 0, 7], [11, 11, 12, 150, 77, 60, 31, 8]]
