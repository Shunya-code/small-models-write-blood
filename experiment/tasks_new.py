"""Ten functions chosen after habits.py, the cheat sheet and the examples were frozen: the fair test."""
import math,random

def reverse(x):
    out = []
    for i in range(len(x)):
        out.append(x[len(x) - 1 - i])
    return out

def is_sorted(x):
    for i in range(1, len(x)):
        if x[i] < x[i - 1]:
            return False
    return True

def count_above(x, limit):
    count = 0
    for v in x:
        if v > limit:
            count += 1
    return count

def clamp_all(x, low, high):
    out = []
    for v in x:
        if v < low:
            out.append(low)
        elif v > high:
            out.append(high)
        else:
            out.append(v)
    return out

def cosine(a, b):
    ab = 0.0
    aa = 0.0
    bb = 0.0
    for i in range(len(a)):
        ab += a[i] * b[i]
        aa += a[i] * a[i]
        bb += b[i] * b[i]
    return ab / (math.sqrt(aa) * math.sqrt(bb))

def transpose(x, rows, cols):
    # x holds rows * cols numbers, one row after another
    out = []
    for c in range(cols):
        for r in range(rows):
            out.append(x[r * cols + c])
    return out

def moving_average(x, size):
    out = []
    i = 0
    while i + size <= len(x):
        total = 0.0
        for j in range(size):
            total += x[i + j]
        out.append(total / size)
        i += 1
    return out

def convolve(x, kernel):
    out = [0.0] * (len(x) + len(kernel) - 1)
    for i in range(len(x)):
        for j in range(len(kernel)):
            out[i + j] += x[i] * kernel[j]
    return out

def remove_repeats(ids):
    out = []
    for i in range(len(ids)):
        if i == 0 or ids[i] != ids[i - 1]:
            out.append(ids[i])
    return out

def sort_values(x):
    out = []
    for v in x:
        out.append(v)
    for i in range(len(out)):
        for j in range(i + 1, len(out)):
            if out[j] < out[i]:
                temp = out[i]
                out[i] = out[j]
                out[j] = temp
    return out

SIGNATURES = {
    "reverse": "pub fn reverse(x: [f32]) -> Vec<f32>",
    "is_sorted": "pub fn is_sorted(x: [f32]) -> bool",
    "count_above": "pub fn count_above(x: [f32], limit: f32) -> u64",
    "clamp_all": "pub fn clamp_all(x: [f32], low: f32, high: f32) -> Vec<f32>",
    "cosine": "pub fn cosine(a: [f32], b: [f32]) -> f32",
    "transpose": "pub fn transpose(x: [f32], rows: u64, cols: u64) -> Vec<f32>",
    "moving_average": "pub fn moving_average(x: [f32], size: u64) -> Vec<f32>",
    "convolve": "pub fn convolve(x: [f32], kernel: [f32]) -> Vec<f32>",
    "remove_repeats": "pub fn remove_repeats(ids: [u32]) -> Vec<u32>",
    "sort_values": "pub fn sort_values(x: [f32]) -> Vec<f32>",
}

def _cases():
    r = random.Random(23)
    f = lambda n, s=3.0: [round(r.uniform(-s, s), 3) for _ in range(n)]
    return {
        "reverse": [(f(5),), (f(1),), ([],)],
        "is_sorted": [([1.0, 2.0, 2.0, 5.0],), ([1.0, 3.0, 2.0],), ([],), ([2.0, 1.0],)],
        "count_above": [(f(9), 0.5), ([1.0, 1.0, 2.0], 1.0), ([], 0.0)],
        "clamp_all": [(f(8), -1.0, 1.5), ([-4.0, 0.0, 4.0], -4.0, 0.5), ([], 0.0, 1.0)],
        "cosine": [(f(6), f(6)), ([1.0, 0.0], [0.0, 1.0]), ([2.0, 1.0], [-2.0, -1.0])],
        "transpose": [(f(6), 2, 3), (f(12), 4, 3), (f(1), 1, 1)],
        "moving_average": [(f(8), 3), (f(4), 4), (f(2), 3), (f(3), 1)],
        "convolve": [(f(5), f(3)), (f(1), f(4)), (f(4), f(1))],
        "remove_repeats": [([1, 1, 2, 2, 2, 3, 1],), ([7],), ([],), ([0, 0, 0],)],
        "sort_values": [(f(8),), ([3.0, 1.0, 3.0, 0.0],), ([2.0],), ([],)],
    }

CASES = _cases()
