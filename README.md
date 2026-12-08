# Independent AI Foundation — Milestone 0

A dependency-free, CPU-first language-model project. The initial implementation is intentionally small:
- Native C++17 engine (no AI APIs, frameworks, model servers, or third-party runtime libraries)
- UTF-8 code-point tokenizer built from the training corpus
- Trainable neural bigram language model with softmax cross-entropy
- Native binary model format
- Command-line generation
- PowerShell build/train/run scripts for Windows
- Dependency-free tensor/autodiff, causal attention, and trainable decoder foundation

## Important scope

This is a foundation and engineering baseline, not a ChatGPT replacement. The first model predicts the next character from the previous character. It can learn local spelling and character patterns, but it cannot reliably follow instructions, reason, or maintain conversations. The next milestones replace the bigram network with a small decoder-only Transformer while retaining the tokenizer, corpus pipeline, model-format discipline, and test strategy.

## Requirements

- Windows 10/11
- A C++17 compiler. Recommended: Visual Studio Build Tools (Desktop development with C++) or MinGW-w64.
- 16 GB RAM is sufficient for this baseline.
- No Python, Node.js, internet connection, CUDA, Ollama, or external AI service is required to build/train/run this milestone.

## Build with Visual Studio Developer PowerShell

From this directory:

```powershell
.\scripts\build.ps1
```

Or compile manually:

```powershell
cl /std:c++17 /O2 /EHsc /W4 /D_CRT_SECURE_NO_WARNINGS engine\main.cpp /Fe:nova.exe
```

## Build with MinGW-w64

```powershell
g++ -std=c++17 -O2 -Wall -Wextra -pedantic engine/main.cpp -o nova.exe
```

## Train

The included sample corpus is only a smoke-test dataset. Add your own legally usable plain-text material to `data\train.txt`.

```powershell
.\scripts\train.ps1 -Epochs 20
```

Or directly:

```powershell
.\nova.exe train data\train.txt models\nova-small.nvm 20 0.08
```

Arguments: `train <text-file> <model-file> [epochs] [learning-rate]`

Training reserves the final 10% of character pairs for validation and reports both losses. It also writes a human-readable `<model-file>.meta` checkpoint manifest containing the corpus hash, vocabulary, hyperparameters, split sizes, and final validation loss.

## Generate

```powershell
.\scripts\generate.ps1 -Prompt "The future of independent AI"
```

Or directly:

```powershell
.\nova.exe generate models\nova-small.nvm "The future" 300 0.8 1234
```

Arguments: `generate <model-file> [prompt] [new-tokens] [temperature] [seed]`

The optional seed makes sampling reproducible; omit it for random sampling.

The decoder foundation is exercised by `scripts\test.ps1`, including differentiable embedding lookup, layer normalization, cross-entropy, causal masking, and a training-loss decrease check. The existing character bigram CLI model remains the stable production path while decoder training integration is developed.

## Model and data safety

- The `.nvm` file is a project-specific binary format. Do not load model files from untrusted sources.
- Only train on text you have the right to use.
- Do not put secrets, passwords, customer data, or private records into the training corpus.
- The included corpus is synthetic and intended only to verify the pipeline.
- Keep training data separate from source control if it contains private or licensed material.

## Current limitations

- Character-level vocabulary; no subword/BPE tokenizer yet.
- One-character context; no attention, long-range context, or reasoning.
- CPU-only, single-process trainer.
- No web interface, accounts, API, file uploads, memory, or agent tools yet.
- The model quality depends heavily on corpus size and quality.

## Roadmap

1. **Milestone 0 (this project):** tokenizer, baseline model, training, save/load, generation.
2. **Milestone 1:** unit tests, deterministic runs, validation split, checkpoint metadata, corpus cleaning.
3. **Milestone 2:** tensor and automatic-differentiation core written in C++.
4. **Milestone 3:** decoder-only Transformer (causal self-attention, MLP, normalization, residuals).
5. **Milestone 4:** subword tokenizer, batching, optimizer improvements, checkpoint/resume.
6. **Milestone 5:** instruction dataset format, supervised fine-tuning, evaluation harness.
7. **Milestone 6:** our own chat runtime, conversation state, safety layer, local UI.
8. **Milestone 7:** controlled deployment on hardware we own or explicitly provision.

We will not claim a model is capable until it passes reproducible evaluations.
