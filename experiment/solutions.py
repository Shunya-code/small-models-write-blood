"""Known-good translations, used only to prove the judge works. The model never sees these."""
S={
"add":"{\n    let out: Vec<f32> = []\n    for i in 0..a.len() { out.push(a[i] + b[i]) }\n    out\n}",
"dot":"{\n    let total: f32 = 0.0\n    for i in 0..a.len() { total += a[i] * b[i] }\n    total\n}",
"argmax":"{\n    let best: u64 = 0\n    for i in 0..x.len() { if x[i] > x[best] { best = i } }\n    best\n}",
"silu":"{\n    let out: Vec<f32> = []\n    for v in x { out.push(v / (1.0 + (-v).exp())) }\n    out\n}",
"softmax":"{\n    let top = x[0]\n    for v in x { if v > top { top = v } }\n    let out: Vec<f32> = []\n    let total: f32 = 0.0\n    for v in x {\n        let e = (v - top).exp()\n        out.push(e)\n        total += e\n    }\n    for i in 0..out.len() { out[i] = out[i] / total }\n    out\n}",
"rms_norm":"{\n    let total: f32 = 0.0\n    for v in x { total += v * v }\n    let k = 1.0 / (total / x.len().to_f32() + eps).sqrt()\n    let out: Vec<f32> = []\n    for i in 0..x.len() { out.push(x[i] * k * scale[i]) }\n    out\n}",
"matmul":"{\n    let out: Vec<f32> = []\n    for r in 0..rows {\n        let total: f32 = 0.0\n        for c in 0..cols { total += w[r * cols + c] * x[c] }\n        out.push(total)\n    }\n    out\n}",
"rotate":"{\n    let half = cos.len()\n    let out: Vec<f32> = []\n    for i in 0..half { out.push(x[i] * cos[i] - x[half + i] * sin[i]) }\n    for i in 0..half { out.push(x[half + i] * cos[i] + x[i] * sin[i]) }\n    out\n}",
"attend":"{\n    let d = query.len()\n    let scores: Vec<f32> = []\n    for p in 0..count {\n        let total: f32 = 0.0\n        for i in 0..d { total += query[i] * keys[p * d + i] }\n        scores.push(total / d.to_f32().sqrt())\n    }\n    let top = scores[0]\n    for s in scores { if s > top { top = s } }\n    let total: f32 = 0.0\n    for p in 0..count {\n        scores[p] = (scores[p] - top).exp()\n        total += scores[p]\n    }\n    let out: Vec<f32> = Vec.filled<f32>(d, 0.0)\n    for p in 0..count {\n        for i in 0..d { out[i] += scores[p] / total * values[p * d + i] }\n    }\n    out\n}",
"merge_pair":"{\n    let out: Vec<u32> = []\n    let i: u64 = 0\n    while i < ids.len() {\n        if i + 1 < ids.len() && ids[i] == left && ids[i + 1] == right {\n            out.push(merged)\n            i += 2\n        } else {\n            out.push(ids[i])\n            i += 1\n        }\n    }\n    out\n}",
}
# One deliberate mistake each: these must be caught.
BREAK={"add":("+","-"),"dot":("+= a","= a"),"argmax":("> x","< x"),"silu":("(-v)","(v)"),"softmax":("(v - top)","(v)"),"rms_norm":(" + eps",""),"matmul":("r * cols","r * rows"),"rotate":("+ x[i] * sin","- x[i] * sin"),"attend":(".to_f32().sqrt()",".to_f32()"),"merge_pair":("i += 2","i += 1")}
