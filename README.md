# Can a small AI model write in a language it never saw?

We asked two small coding models to translate the [Qwen3](https://huggingface.co/Qwen/Qwen3-0.6B) language model from Python into [Blood](https://github.com/anomalyco/blood), a programming language that became public in December 2026. We gave neither model any training on it, and it became public after both were released.

**The 7B model translated all 18 pieces of maths in a Qwen3 engine. That engine then loaded the real Qwen3-0.6B weights and answered a question:**

```
$ engine chat Qwen3-0.6B "What is the capital of France?"
The capital of France is **Paris**.
```

## Results

| Test | qwen2.5-coder 1.5B | qwen2.5-coder 7B |
| --- | --- | --- |
| Ten new small functions, five tries each | 37 of 50 (74%) | 49 of 50 (98%) |
| 18 engine pieces, up to 6 tries each | 15 of 18 | **18 of 18** |
| 18 engine pieces, up to 30 tries each | 17 of 18 | not needed |
| Working engine using only its own pieces | No | **Yes** |
| Plan the split of a 20-line function | not tested | Yes |
| Plan the split of a 105-line function | not tested | No |

What we learned:

- **Syntax was the main obstacle, not logic.** The 1.5B model kept writing Rust and Python habits such as `let mut` and `math.exp(x)`. Rewriting those with ordinary code raised its score from 22% to 64% on new functions.
- **The 7B model could learn from one page.** With only a cheat sheet and two examples, it scored 90% on new functions. The 1.5B model scored 22%.
- **The 1.5B model struggled with number types.** It never solved a two-line formula that mixes whole numbers and decimals.
- **A clearer error message helped a lot.** Changing the wording of one compiler hint took the 1.5B model from 12 to 28 of 40 runs on four short functions, with no other change.
- **Planning is harder than translating.** The 7B model could not split a 105-line function into pieces by itself.

Every table, including our wrong predictions, is in [docs/results.md](docs/results.md).

## What the models did not do

This is not "a 7B model wrote Qwen by itself". The models had this help:

- We split the engine into 18 pieces and wrote the first line of each.
- A cheat sheet, two worked examples and automatic syntax fixes.
- A judge that compiled and tested every answer, and allowed more tries.
- Our own code for opening files, handling text and running the main loop.

We also assume, but have not checked, that Blood was missing from the models' training data. It became public after they were released. See [the limits](docs/results.md#limits).

## Try it

You need [Blood](https://github.com/anomalyco/blood) 0.0.23, Clang 16 or newer, Python 3.9 or newer and [Ollama](https://ollama.com). We used Ubuntu 24.04 on Windows (WSL).

**New to Blood? Follow the [setup guide](docs/setup.md)**, which covers Windows, Linux and Mac step by step.

```sh
cd experiment
python3 selftest.py                      # checks that the judge works
ollama pull qwen2.5-coder:7b             # about 5 GB
python3 engine_run.py qwen2.5-coder:7b   # took us 2.4 minutes
```

The finished engine is saved in `engine-qwen2.5_coder_7b/`. [experiment/README.md](experiment/README.md) has the other tests and explains how to run the engine on the real Qwen weights.

> [!WARNING]
> These scripts run code written by an AI model on your computer. The checks block obvious file and network access, but they are not a full sandbox.

## What is in here

| Folder | Contents |
| --- | --- |
| [`experiment/`](experiment) | The tests: tasks, judge, habit fixes, planner |
| [`results/`](results) | Every saved answer from our runs, and the 7B model's engine |
| [`engine/`](engine) | A separate, faster Qwen3 engine in Blood, with C and PyTorch comparisons |
| [`docs/`](docs) | [Setup guide](docs/setup.md), [full results](docs/results.md) and [how the experiment works](docs/method.md) |

## Dataset

The saved answers are also a [dataset on Hugging Face](https://huggingface.co/datasets/Viperxs/small-models-write-blood), with the task, the model's code and the verdict in each row.

## Author

Ankit ([@Shunya-code](https://github.com/Shunya-code))

## License

The code is under the [MIT license](LICENSE). Blood, Qwen and qwen2.5-coder belong to their own authors and have their own licenses. No model weights are included.
