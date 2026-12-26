# Setting up Blood and Ollama

These are the steps we used on Windows with Ubuntu (WSL), plus the differences for Linux and Mac. The Mac steps come from Blood's documentation and we have not tested them.

## What you need

| System | Requirements |
| --- | --- |
| Windows 10 or 11 | Ubuntu 24.04 inside WSL, then the Linux steps |
| Linux (x86-64) | Clang 16 or newer, and an Intel Haswell, AMD Zen or newer processor |
| Linux (arm64) | Clang 16 or newer, and a Graviton2, Raspberry Pi 5 or newer processor |
| Mac | Apple Silicon with macOS 15 or newer |

Blood also has an experimental Windows version, which we did not use.

## 1. Windows only: install Ubuntu

Open PowerShell as administrator:

```powershell
wsl --install -d Ubuntu-24.04
```

Restart if asked, then open Ubuntu and create a username and password. Run everything below in the Ubuntu window. To open it again later, use `wsl -d Ubuntu-24.04`.

## 2. Install the tools

Ubuntu or Debian:

```sh
cd ~
sudo apt update && sudo apt install -y clang curl unzip zstd git python3
clang --version
```

Mac:

```sh
xcode-select --install
```

On an Intel or AMD PC, check the processor too. This should print `OK`:

```sh
grep -q avx2 /proc/cpuinfo && echo OK || echo "Not supported"
```

## 3. Install Blood

We used version 0.0.23. Blood is early and changes quickly, so a newer version may need changes to this code.

```sh
curl -fsSLO https://raw.githubusercontent.com/anomalyco/blood/HEAD/tools/install/install.sh
sh install.sh --version 0.0.23
echo 'export PATH="$HOME/.blood/bin:$PATH"' >> ~/.bashrc
source ~/.bashrc
```

On a Mac, use `~/.zshrc` instead of `~/.bashrc`.

Check that it works:

```sh
blood --version
blood new hello && cd hello && blood test
```

You should see `blood 0.0.23` and `1 passed`.

## 4. Install Ollama and the models

On Linux or WSL:

```sh
curl -fsSL https://ollama.com/install.sh | sh
```

On a Mac, download it from [ollama.com](https://ollama.com). Then:

```sh
ollama pull qwen2.5-coder:1.5b   # about 1 GB
ollama pull qwen2.5-coder:7b     # about 5 GB
```

## 5. Get this repository and test it

```sh
cd ~
git clone https://github.com/Shunya-code/small-models-write-blood.git
cd small-models-write-blood/experiment
python3 selftest.py
```

It should say `judge correct on 10 of 10`. It pauses for about 30 seconds on an endless loop test. Then follow [experiment/README.md](../experiment/README.md).

## If something goes wrong

| Problem | Fix |
| --- | --- |
| `wsl --install` says the file already exists | Ubuntu is already installed. Open it with `wsl -d Ubuntu-24.04`. |
| `WSL_E_DISTRO_NOT_FOUND` | Check the name with `wsl -l -v`. |
| `blood: command not found` | Close the terminal and open it again, or repeat the `export PATH` step. |
| `no prebuilt Blood toolchain for ...` | Blood has no ready-made version for your system. Intel Macs are not supported. |
| `bind: address already in use` from `ollama serve` | Ollama is already running, so you do not need that command. |
| `Connection refused` or "could not reach the model" | Start Ollama with `sudo systemctl start ollama`, or `ollama serve` in a second window. |
| The computer gets hot | Pause a run with `Ctrl+Z` and continue with `fg`. Stop the model with `ollama stop qwen2.5-coder:7b`. |
