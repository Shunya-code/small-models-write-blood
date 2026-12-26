"""Qwen3's maths as three long functions, with nothing split up. The model decides how to break them into pieces."""
import math

def next_token(x, norm, head, vocab, hidden, eps):
    total = 0.0
    for i in range(hidden):
        total += x[i] * x[i]
    k = 1.0 / math.sqrt(total / hidden + eps)
    y = []
    for i in range(hidden):
        y.append(x[i] * k * norm[i])
    best = 0
    best_score = 0.0
    for r in range(vocab):
        score = 0.0
        for c in range(hidden):
            score += head[r * hidden + c] * y[c]
        if r == 0 or score > best_score:
            best = r
            best_score = score
    return best

def decode_weights(data, start, count):
    # each number is a bfloat16: two bytes, low byte first
    out = []
    for i in range(count):
        rest = data[start + 2 * i] + data[start + 2 * i + 1] * 256
        sign = 1.0
        if rest >= 32768:
            sign = -1.0
            rest -= 32768
        exponent = rest // 128
        value = 0.0
        if exponent > 0:
            value = 1.0 + (rest % 128) / 128.0
            while exponent > 127:
                value *= 2.0
                exponent -= 1
            while exponent < 127:
                value /= 2.0
                exponent += 1
        out.append(sign * value)
    return out

def layer(x, w, keys, values, pos, hidden, ffn, heads, kv_heads, d, eps, theta):
    # one transformer layer; w is its list of weights; keys and values each grow by one row
    total = 0.0
    for i in range(hidden):
        total += x[i] * x[i]
    k = 1.0 / math.sqrt(total / hidden + eps)
    h = []
    for i in range(hidden):
        h.append(x[i] * k * w[0][i])
    q = []
    for r in range(heads * d):
        total = 0.0
        for c in range(hidden):
            total += w[1][r * hidden + c] * h[c]
        q.append(total)
    key = []
    for r in range(kv_heads * d):
        total = 0.0
        for c in range(hidden):
            total += w[2][r * hidden + c] * h[c]
        key.append(total)
    for r in range(kv_heads * d):
        total = 0.0
        for c in range(hidden):
            total += w[3][r * hidden + c] * h[c]
        values.append(total)
    half = d // 2
    for a in range(heads):
        total = 0.0
        for i in range(d):
            total += q[a * d + i] * q[a * d + i]
        k = 1.0 / math.sqrt(total / d + eps)
        for i in range(d):
            q[a * d + i] = q[a * d + i] * k * w[5][i]
        for i in range(half):
            angle = pos / math.pow(theta, i / half)
            one = q[a * d + i]
            two = q[a * d + half + i]
            q[a * d + i] = one * math.cos(angle) - two * math.sin(angle)
            q[a * d + half + i] = two * math.cos(angle) + one * math.sin(angle)
    for a in range(kv_heads):
        total = 0.0
        for i in range(d):
            total += key[a * d + i] * key[a * d + i]
        k = 1.0 / math.sqrt(total / d + eps)
        for i in range(d):
            key[a * d + i] = key[a * d + i] * k * w[6][i]
        for i in range(half):
            angle = pos / math.pow(theta, i / half)
            one = key[a * d + i]
            two = key[a * d + half + i]
            key[a * d + i] = one * math.cos(angle) - two * math.sin(angle)
            key[a * d + half + i] = two * math.cos(angle) + one * math.sin(angle)
    for v in key:
        keys.append(v)
    mixed = []
    width = kv_heads * d
    for a in range(heads):
        start = (a // (heads // kv_heads)) * d
        scores = []
        for p in range(pos + 1):
            total = 0.0
            for i in range(d):
                total += q[a * d + i] * keys[p * width + start + i]
            scores.append(total / math.sqrt(d))
        top = scores[0]
        for s in scores:
            if s > top:
                top = s
        total = 0.0
        for p in range(pos + 1):
            scores[p] = math.exp(scores[p] - top)
            total += scores[p]
        for i in range(d):
            value = 0.0
            for p in range(pos + 1):
                value += scores[p] / total * values[p * width + start + i]
            mixed.append(value)
    y = []
    for r in range(hidden):
        total = 0.0
        for c in range(heads * d):
            total += w[4][r * heads * d + c] * mixed[c]
        y.append(x[r] + total)
    total = 0.0
    for i in range(hidden):
        total += y[i] * y[i]
    k = 1.0 / math.sqrt(total / hidden + eps)
    h = []
    for i in range(hidden):
        h.append(y[i] * k * w[7][i])
    gated = []
    for r in range(ffn):
        gate = 0.0
        up = 0.0
        for c in range(hidden):
            gate += w[8][r * hidden + c] * h[c]
            up += w[9][r * hidden + c] * h[c]
        gated.append(gate / (1.0 + math.exp(-gate)) * up)
    out = []
    for r in range(hidden):
        total = 0.0
        for c in range(ffn):
            total += w[10][r * ffn + c] * gated[c]
        out.append(y[r] + total)
    return out

SIGNATURES = {
    "next_token": "pub fn next_token(x: [f32], norm: [f32], head: [f32], vocab: u64, hidden: u64, eps: f32) -> u64",
    "decode_weights": "pub fn decode_weights(data: [u8], start: u64, count: u64) -> Vec<f32>",
    "layer": "pub fn layer(x: [f32], w: [Vec<f32>], mut keys: Vec<f32>, mut values: Vec<f32>, pos: u64, hidden: u64, ffn: u64, heads: u64, kv_heads: u64, d: u64, eps: f32, theta: f32) -> Vec<f32>",
}
