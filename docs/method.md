# How the experiment works

## The question

Blood became public in December 2026, after `qwen2.5-coder` was released. If a model can still write it from a short guide, it is applying what it knows about programming to something new, not repeating what it memorised.

## One task

1. The model receives a plain Python function and the first line of the Blood version.
2. It replies with Blood code.
3. The judge compiles the code and runs it on fixed inputs. The results must match the Python, apart from tiny rounding differences.

The judge has five verdicts: `pass`, `wrong` (it compiled but gave wrong results or ran too long), `refused` (it did not compile), `banned` (it asked for files, network or system access) and, in the planner, a refused plan.

## The help

| Help | What it is | File |
| --- | --- | --- |
| Cheat sheet | One page about Blood's syntax | `cheatsheet.md` |
| Examples | Two worked translations, unrelated to the tasks | `examples.json` |
| Habit fixes | Find-and-replace rules for Rust and Python syntax | `habits.py` |
| Fresh retries | A new prompt, usually with the failed answer, the error and one hint | `run.py`, `engine_run.py` |

The habit fixes know nothing about the tasks. They turn `let mut` into `let`, for example, but cannot repair a wrong formula.

## Keeping it fair

- **Frozen setup.** The cheat sheet, examples and `habits.py` were frozen before the second set of functions was chosen, and stayed unchanged in every later test.
- **Extra help is reported separately.** `habits_extra.py` and `engine_split.py` were written after seeing failures, so they do not count towards the main scores.
- **The judge was tested first.** For every function, a correct answer must pass and an answer with one deliberate mistake must fail.
- **Predictions came first.** They are in [results.md](results.md), including the wrong ones.

## The engine test

`engine.py` is Qwen3 in plain Python, with no PyTorch or numpy. It generated the same tokens as the official transformers code on three prompts, using a tiny random model.

The model translates its 18 functions one at a time. Each prompt lists the first lines of the functions it may call. While testing a piece, the judge uses known-good versions of its neighbours. At the end, only the model's own pieces are joined. If any are missing, the script says so and fills in the reference version, and the result is not counted as the model's own engine.

## The planning test

`whole.py` holds the same maths as three long functions. The model decides how to split them.

- Its Python runs in a separate process that allows only plain maths on lists.
- Types and test values are recorded while its Python runs, so nobody writes them by hand.
- A plan is accepted only if the results stay the same.
- Nothing is filled in if it fails.

## Mistakes we made

- The first planning checker refused at least nine plans unfairly. It was fixed, and the results say so.
- A later checker refused some harmless indentation. Rechecking all 36 saved answers showed that it had not changed any result.
- One early test told PyTorch to ignore the `!` character, which looked like a bug in the Blood engine. It was a bug in the test.
