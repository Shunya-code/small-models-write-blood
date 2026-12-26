# Saved results

Each `.jsonl` file holds one run, with one line per answer: the task, the try, the verdict, the code and the judge's message.

| File | Run |
| --- | --- |
| `results-qwen2.5_coder_1.5b.jsonl` | First ten functions, no habit fixes |
| `results-qwen2.5_coder_1.5b-smart.jsonl` | First ten functions, with habit fixes and fresh retries |
| `results-qwen2.5_coder_1.5b-new-smart.jsonl` | Ten new functions, 1.5B |
| `results-qwen2.5_coder_7b-new-smart.jsonl` | Ten new functions, 7B |
| `results-qwen2.5_coder_7b-engine.jsonl` | Full engine, 7B |
| `trial-6-tries.jsonl`, `trial-15-tries.jsonl`, `trial-30-tries.jsonl` | Full engine, 1.5B |
| `results-qwen2.5_coder_1.5b_extra_split-engine.jsonl` | `rotate` cut in two, 1.5B |
| `first-plan-run.jsonl` | Planning, all at once, 7B |
| `second-plan-run.jsonl` | Planning, one step at a time, 7B |
| `hint-test.jsonl` | Old against new compiler message, 1.5B |

`engine-7b/` is the engine made from the 7B model's 18 pieces. The first line of each `piece_*.blood` file says who wrote it.

To recompute the scores:

```sh
python3 summarize.py
```

The very first trial, with one try per function, is not included because a later run replaced its file.
