# Running the experiment

You need Python 3.9+, [Blood](https://github.com/anomalyco/blood) 0.0.23, Clang 16+ and [Ollama](https://ollama.com). The scripts use no other Python packages.

```sh
python3 selftest.py          # first ten functions: correct answers pass, broken ones fail
python3 selftest.py --new    # the same for the ten new functions
ollama pull qwen2.5-coder:1.5b
ollama pull qwen2.5-coder:7b
```

These scripts run code written by a model. The judge refuses anything that asks for files, network or system access, but it is a simple filter, not a full sandbox.

## Small functions

```sh
python3 run.py qwen2.5-coder:1.5b                 # no help, cheat sheet, compiler errors in a long chat
python3 run.py qwen2.5-coder:1.5b --smart         # cheat sheet, habit fixes, fresh retries
python3 run.py qwen2.5-coder:1.5b --new --smart   # the fair test, on ten new functions
```

Add `--samples 1` for a quick trial.

## The full engine

```sh
python3 engine_run.py qwen2.5-coder:7b
python3 engine_run.py qwen2.5-coder:1.5b --tries 30
```

The engine is saved in `engine-MODEL/`. The first line of each `piece_*.blood` file says who wrote it.

### Run it on the real Qwen3-0.6B

This is a 1.5 GB download and needs about 5 GB of free memory. The engine is simple and slow: at full size it took about 0.8 seconds per token on our cloud machine.

```sh
python3 -m venv ~/hf && ~/hf/bin/pip install -U huggingface_hub
~/hf/bin/hf download Qwen/Qwen3-0.6B --local-dir ~/Qwen3-0.6B
ollama stop qwen2.5-coder:7b
engine-qwen2.5_coder_7b/engine chat ~/Qwen3-0.6B "What is the capital of France?" 30
```

### Extra help, reported separately

```sh
cp results-qwen2.5_coder_1.5b-engine.jsonl trial-30-tries.jsonl
python3 replay.py trial-30-tries.jsonl rotate     # more habit fixes on saved answers, without running the model
python3 engine_run.py qwen2.5-coder:1.5b --tries 30 --extra --split --reuse trial-30-tries.jsonl
```

## Does the error message matter?

```sh
python3 hint_test.py qwen2.5-coder:1.5b
```

This compares two wordings of one compiler hint, with everything else the same.

## Planning

```sh
python3 plan_run.py qwen2.5-coder:7b
python3 recheck.py results-qwen2.5_coder_7b-planned.jsonl   # checks refused moves on `layer` again
```

This run is long and can heat up a laptop. Press `Ctrl+Z` to pause and type `fg` to continue. To keep functions finished in an earlier run, copy its results file and add `--resume THAT_FILE.jsonl`.

## Results files

Every answer is saved in a `results-*.jsonl` file. Running the same test again replaces its file, so copy the ones you want to keep.

## Files

| File | Purpose |
| --- | --- |
| `tasks.py`, `tasks_new.py` | The two sets of ten functions |
| `cheatsheet.md`, `examples.json`, `habits.py` | The frozen help |
| `judge.py` | Compiles and tests an answer |
| `run.py` | Small functions |
| `engine.py` | Qwen3 in plain Python, as 18 pieces |
| `engine_judge.py`, `engine_run.py`, `engine_glue/` | The full engine test, and the Blood code around the maths |
| `whole.py`, `plan_run.py`, `sandbox.py`, `plan_glue/` | The planning test |
| `habits_extra.py`, `engine_split.py`, `replay.py`, `recheck.py` | Follow-up checks |
| `solutions.py`, `solutions_new.py`, `engine_solutions.py` | Correct answers for testing the judge; the models never see them |
