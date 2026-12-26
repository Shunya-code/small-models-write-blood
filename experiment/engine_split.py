"""The last test: rotate cut into two smaller functions. This is extra help, so it is reported separately from the 18-piece score."""
import math
import engine,engine_judge,engine_solutions

def rope_angle(pos, i, half, theta):
    power = i / half
    return pos / math.pow(theta, power)

def rotate(x, pos, theta):
    half = len(x) // 2
    out = [0.0] * len(x)
    for i in range(half):
        angle = rope_angle(pos, i, half, theta)
        c = math.cos(angle)
        s = math.sin(angle)
        out[i] = x[i] * c - x[half + i] * s
        out[half + i] = x[half + i] * c + x[i] * s
    return out

def use_split():
    P=dict(engine.PIECES);engine.PIECES.clear()
    for n,v in P.items():
        if n=="rotate":
            engine.PIECES["rope_angle"]=("pub fn rope_angle(pos: u64, i: u64, half: u64, theta: f32) -> f32",[])
            v=(v[0],["rope_angle"])
        engine.PIECES[n]=v
    engine.rope_angle=rope_angle;engine.rotate=rotate;S=engine_solutions.S
    S["rope_angle"]=engine.PIECES["rope_angle"][0]+" {\n    let power = i.to_f32() / half.to_f32()\n    pos.to_f32() / theta.pow(power)\n}"
    S["rotate"]=S["rotate"].replace("pos.to_f32() / theta.pow(i.to_f32() / half.to_f32())","rope_angle(pos, i, half, theta)")
    engine_judge.CASES["rope_angle"]=[(5,1,4,10000.0),(0,2,4,100.0),(3,0,2,1000000.0),(7,3,4,1000000.0)]
