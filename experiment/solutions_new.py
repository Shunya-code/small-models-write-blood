"""Known-good translations of tasks_new.py, used only to prove the judge works. The model never sees these."""
S={
"reverse":"{\n    let out: Vec<f32> = []\n    for i in 0..x.len() { out.push(x[x.len() - 1 - i]) }\n    out\n}",
"is_sorted":"{\n    for i in 1..x.len() { if x[i] < x[i - 1] { return false } }\n    true\n}",
"count_above":"{\n    let count: u64 = 0\n    for v in x { if v > limit { count += 1 } }\n    count\n}",
"clamp_all":"{\n    let out: Vec<f32> = []\n    for v in x {\n        if v < low { out.push(low) } else if v > high { out.push(high) } else { out.push(v) }\n    }\n    out\n}",
"cosine":"{\n    let ab: f32 = 0.0\n    let aa: f32 = 0.0\n    let bb: f32 = 0.0\n    for i in 0..a.len() {\n        ab += a[i] * b[i]\n        aa += a[i] * a[i]\n        bb += b[i] * b[i]\n    }\n    ab / (aa.sqrt() * bb.sqrt())\n}",
"transpose":"{\n    let out: Vec<f32> = []\n    for c in 0..cols { for r in 0..rows { out.push(x[r * cols + c]) } }\n    out\n}",
"moving_average":"{\n    let out: Vec<f32> = []\n    let i: u64 = 0\n    while i + size <= x.len() {\n        let total: f32 = 0.0\n        for j in 0..size { total += x[i + j] }\n        out.push(total / size.to_f32())\n        i += 1\n    }\n    out\n}",
"convolve":"{\n    let out: Vec<f32> = Vec.filled<f32>(x.len() + kernel.len() - 1, 0.0)\n    for i in 0..x.len() { for j in 0..kernel.len() { out[i + j] += x[i] * kernel[j] } }\n    out\n}",
"remove_repeats":"{\n    let out: Vec<u32> = []\n    for i in 0..ids.len() { if i == 0 || ids[i] != ids[i - 1] { out.push(ids[i]) } }\n    out\n}",
"sort_values":"{\n    let out: Vec<f32> = []\n    for v in x { out.push(v) }\n    for i in 0..out.len() {\n        for j in i + 1..out.len() {\n            if out[j] < out[i] {\n                let temp = out[i]\n                out[i] = out[j]\n                out[j] = temp\n            }\n        }\n    }\n    out\n}",
}
BREAK={"reverse":("- 1 - i","- 1"),"is_sorted":("x[i] <","x[i] <="),"count_above":("> limit",">= limit"),"clamp_all":("push(high)","push(low)"),"cosine":("aa.sqrt()","aa"),"transpose":("r * cols + c","c * rows + r"),"moving_average":("/ size.to_f32()",""),"convolve":("+= x","= x"),"remove_repeats":("i == 0 || ids[i] !=","i == 0 || ids[i] =="),"sort_values":("out[j] < out[i]","out[j] > out[i]")}
