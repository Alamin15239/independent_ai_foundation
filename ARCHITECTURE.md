# Architecture decisions

## Ownership boundary

All AI-specific runtime and learning code in this milestone is authored in this repository. There are no remote AI calls and no external model-serving products.

## Current data path

Plain UTF-8 corpus
  -> UTF-8 code-point decoder
  -> corpus vocabulary / tokenizer
  -> token ID stream with BOS/EOS
  -> next-character softmax training
  -> NOVA NVM binary checkpoint
  -> local CPU sampling / text output

## Current model

For vocabulary size V, the model stores:
- W: V x V transition logits
- b: V output biases

Given previous token i:
- logits[j] = W[i,j] + b[j]
- p = softmax(logits)
- loss = -log(p[target])
- update the selected row and shared bias with SGD

This is a deliberately transparent trainable neural baseline. It has one-token context and no attention or hidden layers.

## Memory estimate

At the hard vocabulary cap V=4096, W contains 16,777,216 float32 values (~64 MiB), plus small tokenizer/bias overhead. Actual memory use is modest relative to 16 GB RAM. Training time is driven by corpus length x vocabulary size x epochs.

## Next architecture

The next major model milestone should be a decoder-only Transformer with:
- token embeddings and positional embeddings
- causal multi-head self-attention
- feed-forward blocks
- residual connections and normalization
- cross-entropy objective and backpropagation
- mini-batches, validation, checkpoints, and deterministic evaluation

We should not describe the current bigram baseline as a reasoning model or assistant.
