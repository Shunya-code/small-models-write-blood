# Results

All model runs took place on 26 December 2026 on a home PC (Ubuntu 24.04 under Windows, Blood 0.0.23, Ollama). "Predicted" is what we guessed before each run. Blank predictions were not made.

## 1. First ten functions

These come from the Qwen engine. Each was tried five times by `qwen2.5-coder:1.5b`.

| Setup | Predicted | Correct |
| --- | --- | --- |
| No help | 0–5% | 0 of 50 (0%) |
| Cheat sheet and two examples | 20–40% | 13 of 50 (26%) |
| + compiler errors in one long chat, up to 3 fixes | 30–50% | 17 of 50 (34%) |
| Cheat sheet + habit fixes | 50–70% | 42 of 50 (84%) |
| + up to 3 fresh retries | 60–80% | 46 of 50 (92%) |

**The 92% is flattering.** The habit fixes were written after a first trial on these same functions.

| Function | Cheat sheet | + long chat | + habit fixes | + fresh retries |
| --- | --- | --- | --- | --- |
| `add` | 5 | 5 | 5 | 5 |
| `dot` | 5 | 5 | 5 | 5 |
| `argmax` | 0 | 0 | 5 | 5 |
| `silu` | 0 | 1 | 3 | 4 |
| `softmax` | 0 | 1 | 5 | 5 |
| `rms_norm` | 3 | 4 | 5 | 5 |
| `matmul` | 0 | 0 | 5 | 5 |
| `rotate` | 0 | 1 | 2 | 5 |
| `attend` | 0 | 0 | 2 | 2 |
| `merge_pair` | 0 | 0 | 5 | 5 |

Scores are out of 5. "Long chat" and "habit fixes" are two separate routes from the cheat sheet, not one after the other.

The habits that caused most failures in the first trial:

| The model wrote | Habit from | Blood version |
| --- | --- | --- |
| `let mut x` | Rust | `let x` |
| `Vec::new()` | Rust | `[]` |
| `math.exp(v)` | Python | `v.exp()` |
| `out.append(v)` | Python | `out.push(v)` |

The cheat sheet already said never to write `let mut`. The model wrote it anyway.

## 2. Ten new functions: the fair test

These were chosen after the cheat sheet, examples and habit fixes were frozen.

| Setup | 1.5B predicted | 1.5B | 7B predicted | 7B |
| --- | --- | --- | --- | --- |
| Cheat sheet | 20–35% | 11 of 50 (22%) | 40–60% | 45 of 50 (90%) |
| + habit fixes | 60–75% | 32 of 50 (64%) | 75–90% | 49 of 50 (98%) |
| + fresh retries | 70–85% | 37 of 50 (74%) | 85–95% | 49 of 50 (98%) |

Each cell below shows cheat sheet / habit fixes / fresh retries, out of 5.

| Function | 1.5B | 7B |
| --- | --- | --- |
| `reverse` | 1 / 5 / 5 | 5 / 5 / 5 |
| `is_sorted` | 1 / 2 / 4 | 5 / 5 / 5 |
| `count_above` | 4 / 5 / 5 | 5 / 5 / 5 |
| `clamp_all` | 3 / 5 / 5 | 5 / 5 / 5 |
| `cosine` | 0 / 3 / 4 | 5 / 5 / 5 |
| `transpose` | 2 / 4 / 5 | 5 / 5 / 5 |
| `moving_average` | 0 / 0 / 0 | 1 / 5 / 5 |
| `convolve` | 0 / 4 / 5 | 4 / 4 / 4 |
| `remove_repeats` | 0 / 4 / 4 | 5 / 5 / 5 |
| `sort_values` | 0 / 0 / 0 | 5 / 5 / 5 |

The 1.5B model failed two functions every time, each because of one line. The logic was right in both answers we examined:

| Function | It wrote | Blood needs |
| --- | --- | --- |
| `moving_average` | `total / size` | `total / size.to_f32()` |
| `sort_values` | `x.clone()` | `x.to_vec()` |

The cheat sheet covers number conversion but not copying a list, so the second failure is partly the cheat sheet's.

## 3. The full engine

The engine is 18 connected functions, from reading raw weights to a full transformer layer. Each piece is tested alone. Then all are joined and must generate the same tokens as the Python engine on three prompts, using a tiny model with random weights.

| Measure | 1.5B predicted | 1.5B | 7B predicted | 7B |
| --- | --- | --- | --- | --- |
| First try, as written | | 4 of 18 | | 13 of 18 |
| First try, with habit fixes | 8–11 | 14 of 18 | 11–14 | 14 of 18 |
| Within 6 tries | 12–15 | 15 of 18 | 15–17 | 18 of 18 |
| Within 15 tries (separate run) | | 16 of 18 | | not needed |
| Within 30 tries (separate run) | 16–17 | 17 of 18 | | not needed |

- **7B:** the joined engine matched the Python on 3 of 3 prompts. It then ran the official Qwen3-0.6B weights and answered "The capital of France is **Paris**."
- **1.5B:** its engine matched on 3 of 3 prompts only with our reference version of the missing pieces.

The runs vary. In the 1.5B model's three runs, `feed_forward` failed six times, then passed on try 10, then on try 1.

### The piece the 1.5B model never solved

`rotate` tells Qwen where each word sits in the text. It needs `cos`, `sin` and `pow`, which the habit fixes do not cover.

- **More syntax rules did not help.** None of the 30 saved answers became correct with [`habits_extra.py`](../experiment/habits_extra.py). The answer we examined also had two mistakes in the maths: a list half the right length and a misplaced bracket.
- **Splitting it in two helped partly.** The model solved the rotation on try 20. It failed all 30 tries at the other half, whose Python has only two lines:

```python
power = i / half
return pos / math.pow(theta, power)
```

**The compiler's hints made this harder.** In 21 of the 30 tries, Blood's error message suggested `.to_u64()`, but the correct answer converts to `f32`. For example, the first try was one conversion away:

Three of those 21 answers needed only this change. The other 18 also needed `i.to_f32()` or had further mistakes. After a `.to_u64()` hint, the model's next answer used it 8 times. So this failure is partly the model's and partly the error message's. The hint was reported separately as [Blood issue #4990](https://github.com/anomalyco/blood/issues/4990) and has been corrected in Blood's source since 0.0.23, the version used here.

These tests gave extra help, so 17 of 18 remains the official score.

## 4. Planning the split

Here the 7B model received the maths as three long functions and had to design the pieces itself. Nothing was filled in for it.

| Function | Length | Predicted | Planned | Translated |
| --- | --- | --- | --- | --- |
| `next_token` | 18 lines | 90% | Yes, on try 1 | All 4 pieces |
| `decode_weights` | 20 lines | 80% | Yes, on try 6 | All 3 pieces |
| `layer` | 105 lines | 35%, then 50% with the easier method | No | Not reached |

`layer` was tried in two ways:

- **All at once:** 25 plans were refused before we stopped the run. **At least nine of those were our fault:** the checker refused a plan if the model repeated a function it had been shown.
- **One step at a time:** the model chose some lines to move into a new function, and each move was checked. It made 36 attempts and none was accepted. We checked all 36 again with a more forgiving checker, and none passed.

In the one attempt we examined closely, the new function was correct. The model gave the wrong line numbers (29–63 instead of 27–53) and returned two values where one was allowed.

## 5. Does a clearer error message help?

Yes, on this small test. The 1.5B model solved 28 of 40 runs with a clearer message, against 12 of 40 with the old one. The model, compiler, prompts and random seeds were the same. Only the wording of one hint changed.

| | Message when a `u64` meets an `f32` |
| --- | --- |
| Old (Blood 0.0.23) | convert it with `.to_u64()` |
| New (Blood's later source) | convert the `u64` with `.to_f32()` to keep the fraction, or use `.to_u64()` to truncate |

Each function was tried 10 times with each message, with up to 8 tries per run:

| Function | Old message | New message |
| --- | --- | --- |
| `rope_angle` | 0 of 10 | 0 of 10 |
| `decay` | 2 of 10 | 8 of 10 |
| `scaled_bias` | 0 of 10 | 10 of 10 |
| `weighted_share` | 10 of 10 | 10 of 10 |
| **Total** | **12 of 40** | **28 of 40** |

We predicted a gain of about 6 and decided before the run that 8 or more would count as an effect. The gain was 16.

- **All of the gain comes from two functions.** `weighted_share` was already solved every time, and the new message did not help with `rope_angle`, the function that led to this test.
- **It is a narrow test:** one model, one hint and four short functions, written to mix whole numbers and decimals.
- The new wording was put in by the test script. The compiler itself was still 0.0.23.

To repeat it, run `python3 hint_test.py qwen2.5-coder:1.5b` in `experiment/`.

## 6. The hand-tuned engine

This engine is separate from the experiment. It was tested only with random weights, on a cloud machine with 2 CPU cores.

| Check against the official Python code | Result |
| --- | --- |
| Scores at full 0.6B size, 512 tokens | Largest difference 0.000006; same top choice 512 of 512 |
| Chat replies, small random model | 30 of 30 identical |
| Tokenizer, with a stand-in vocabulary | 605 texts, 0 differences |

Speed with a 512-token prompt. The PyTorch and C comparisons were separate runs.

| Engine | Generating (tokens/s) | Reading the prompt (tokens/s) | Peak memory (MB) |
| --- | --- | --- | --- |
| Blood | 9.5 | 103–104 | 2,277 |
| C, same algorithm and vector width | 10.2 | 115 | 2,277 |
| C, wider vectors (AVX-512) | 11.4 | 114 | 2,277 |
| PyTorch, 32-bit | 7.4 | 214 | 4,154 |
| PyTorch, 16-bit | 10.3 | 746 | 2,116 |

The C version is our own and is not a tuned engine such as llama.cpp, which we did not test.

## Limits

- **Outside help.** We split the engine, wrote each function's first line, the cheat sheet, the judge, and the code around the maths.
- **Training data.** We assume the models never saw Blood. We have not checked.
- **Small samples.** The engine test ran once for the 7B model. The 1.5B model had three runs, each with a different limit on tries.
- **Two models from one family.** Other models may behave differently.
- **Overlap.** Several engine pieces also appear in the first ten functions, which the habit fixes were tuned on.
- **Real weights.** The 7B model's engine answered one question. It was not compared token by token with the official code on the real weights.
- **Speed.** The translated engine is simple and slow. Speed was not part of the test.
