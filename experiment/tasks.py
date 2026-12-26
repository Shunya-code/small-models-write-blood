"""Ten functions from the Qwen engine in plain Python, each with the Blood signature to fill in and its test inputs."""
import math,random

def add(a, b):
    out = []
    for i in range(len(a)):
        out.append(a[i] + b[i])
    return out

def dot(a, b):
    total = 0.0
    for i in range(len(a)):
        total += a[i] * b[i]
    return total

def argmax(x):
    best = 0
    for i in range(len(x)):
        if x[i] > x[best]:
            best = i
    return best

def silu(x):
    out = []
    for v in x:
        out.append(v / (1.0 + math.exp(-v)))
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

def rms_norm(x, scale, eps):
    total = 0.0
    for v in x:
        total += v * v
    k = 1.0 / math.sqrt(total / len(x) + eps)
    out = []
    for i in range(len(x)):
        out.append(x[i] * k * scale[i])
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

def rotate(x, cos, sin):
    half = len(cos)
    out = []
    for i in range(half):
        out.append(x[i] * cos[i] - x[half + i] * sin[i])
    for i in range(half):
        out.append(x[half + i] * cos[i] + x[i] * sin[i])
    return out

def attend(query, keys, values, count):
    # keys and values each hold count rows of len(query) numbers
    d = len(query)
    scores = []
    for p in range(count):
        total = 0.0
        for i in range(d):
            total += query[i] * keys[p * d + i]
        scores.append(total / math.sqrt(d))
    top = scores[0]
    for s in scores:
        if s > top:
            top = s
    total = 0.0
    for p in range(count):
        scores[p] = math.exp(scores[p] - top)
        total += scores[p]
    out = [0.0] * d
    for p in range(count):
        for i in range(d):
            out[i] += scores[p] / total * values[p * d + i]
    return out

def merge_pair(ids, left, right, merged):
    out = []
    i = 0
    while i < len(ids):
        if i + 1 < len(ids) and ids[i] == left and ids[i + 1] == right:
            out.append(merged)
            i += 2
        else:
            out.append(ids[i])
            i += 1
    return out

SIGNATURES = {
    "add": "pub fn add(a: [f32], b: [f32]) -> Vec<f32>",
    "dot": "pub fn dot(a: [f32], b: [f32]) -> f32",
    "argmax": "pub fn argmax(x: [f32]) -> u64",
    "silu": "pub fn silu(x: [f32]) -> Vec<f32>",
    "softmax": "pub fn softmax(x: [f32]) -> Vec<f32>",
    "rms_norm": "pub fn rms_norm(x: [f32], scale: [f32], eps: f32) -> Vec<f32>",
    "matmul": "pub fn matmul(w: [f32], x: [f32], rows: u64, cols: u64) -> Vec<f32>",
    "rotate": "pub fn rotate(x: [f32], cos: [f32], sin: [f32]) -> Vec<f32>",
    "attend": "pub fn attend(query: [f32], keys: [f32], values: [f32], count: u64) -> Vec<f32>",
    "merge_pair": "pub fn merge_pair(ids: [u32], left: u32, right: u32, merged: u32) -> Vec<u32>",
}

def _cases():
    r = random.Random(11)
    f = lambda n, s=3.0: [round(r.uniform(-s, s), 3) for _ in range(n)]
    ang = f(4)
    return {
        "add": [(f(5), f(5)), (f(1), f(1)), ([], [])],
        "dot": [(f(7), f(7)), (f(1), f(1)), ([], [])],
        "argmax": [(f(9),), ([1.0, 4.0, 4.0, 2.0],), ([-5.0, -2.0, -9.0],), ([3.0],)],
        "silu": [(f(6),), ([0.0, 20.0, -20.0],), ([],)],
        "softmax": [(f(6),), ([1000.0, 1001.0, 999.0],), ([-7.0],)],
        "rms_norm": [(f(8), f(8), 1e-6), ([0.0, 0.0], [1.0, 1.0], 0.25), (f(3), f(3), 0.5)],
        "matmul": [(f(12), f(4), 3, 4), (f(10), f(2), 5, 2), (f(1), f(1), 1, 1)],
        "rotate": [(f(8), [round(math.cos(a), 4) for a in ang], [round(math.sin(a), 4) for a in ang]), (f(2), [0.6], [0.8])],
        "attend": [(f(4), f(12), f(12), 3), (f(2), f(2), f(2), 1), ([40.0, 40.0], [30.0, 30.0, -30.0, 5.0], f(4), 2)],
        "merge_pair": [([1, 2, 3, 1, 2], 1, 2, 9), ([7, 7, 7], 7, 7, 8), ([5], 5, 5, 6), ([1, 2, 2], 2, 1, 4), ([], 1, 2, 3)],
    }

CASES = _cases()

def expected(name, case):
    return globals()[name](*[list(a) if isinstance(a, list) else a for a in case])

def use_new_set():
    """Swaps in the ten functions of tasks_new.py, in place, for every module that uses this one."""
    import tasks_new
    SIGNATURES.clear();SIGNATURES.update(tasks_new.SIGNATURES);CASES.clear();CASES.update(tasks_new.CASES)
    for name in SIGNATURES: globals()[name]=getattr(tasks_new,name)
