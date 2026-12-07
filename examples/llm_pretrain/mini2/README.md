# mini2-1.5B-16k

Pretraining recipe for a dense, text-only causal language model with the decoder shape of Inkling 2 Mini
(`nemo_automodel.components.models.inkling2_dense`): the mixture of experts is replaced by one dense
feed-forward per layer and the output head is tied to the embedding.

| | |
|---|---|
| Parameters | 1,540,314,112 |
| Hidden size / feed-forward | 2,048 / 6,144 |
| Layers | 24: 20 with a 1,024-token attention window, 4 with full attention (layers 5, 11, 17, 23) |
| Attention heads | 24 query, 8 key-value, width 128, with learned relative logits over 1,024 distances |
| Loop | layers 6 to 17 run 3 times; later passes read the previous pass through gated messages |
| Vocabulary / context | 16,384 / 8,192 |
| Precision | BF16 weights and activations; FP32 optimizer state |

## Files

- `mini2_1.5b_16k.yaml`: the recipe.
- `steady.py`: `SteadyRecipe`, the standard next-token recipe with the garbage collector frozen once
  training has warmed up. With many ranks the collector's pauses otherwise slow a large share of the
  updates.

## Data

`DATA_DIR` holds token IDs in Megatron format and the tokenizer:

```text
DATA_DIR/
  tokenizer/                     Hugging Face tokenizer with 16,384 IDs
  train/*.bin, *.idx             training shards
  validation/<name>.bin, .idx    one heldout per name: python, code_other, code_qa, tech, math,
                                 general, multilingual
```

Every document ends with the tokenizer's EOS token. Documents are packed into 8,192-token sequences;
`reset_position_ids: true` restarts the positions after each EOS, and the model attends inside one
document only. To validate on other heldouts, edit the `validation_dataset_*` sections; the name after
`validation_dataset_` labels the loss, and `checkpoint.best_metric_key` names the one that selects the
best checkpoint.

## Run

From the repository root, on one node with 8 GPUs:

```bash
export DATA_DIR=<dataset> OUTPUT_DIR=<outputs> RUN_NAME=<name>
automodel examples/llm_pretrain/mini2/mini2_1.5b_16k.yaml --nproc-per-node 8
```

On several nodes, start torchrun on every node with its `--nnodes` and rendezvous options:

```bash
torchrun --nproc-per-node=8 --nnodes=<nodes> --rdzv_backend=c10d --rdzv_endpoint=<first node>:<port> \
  -m nemo_automodel.cli.app examples/llm_pretrain/mini2/mini2_1.5b_16k.yaml
```

Any recipe value can be overridden on the command line, for example `--step_scheduler.max_steps=2000`.

## Training settings

- One update is 64 sequences of 8,192 tokens (524,288 tokens). With 64 GPUs that is one sequence per
  GPU; with fewer, the ranks accumulate microbatches (`global_batch_size` stays 64).
- 61,000 updates are one pass over 32B tokens. Set `max_steps` to the dataset's tokens divided by
  524,288.
- FusedAdam that keeps FP32 copies of the BF16 weights, betas 0.9 and 0.95, weight decay 0.1, gradient
  clipping at 1.0.
- Learning rate: 1,000 warmup updates to 1e-3, then cosine decay to 1e-4.
- Loss: softcapped cross entropy over the vocabulary, fused with the output projection.
- Validation every 750 updates, a checkpoint every 2,250.

## Kernels and memory

`backend.attn: triton` selects the model's own attention kernels. They require CUDA, sequences without
padding and a sequence length that is a multiple of 16; packed documents meet this. `attn: flex` and
`attn: eager` are the slower alternatives and accept padding.

One 8,192-token sequence does not fit an 80 GB GPU with every activation kept. Three model options
recompute activations in the backward pass instead; they change speed and memory, not the result.
Measured for this model on one H100 (80 GB), one sequence per forward:

| `store_relative_logits` | `recompute_parts` | `recompute_layers` | Tokens/s | Memory |
|---|---|---|---|---|
| true | none | none | out of memory | |
| false | none | none | out of memory | |
| false | `[message_gates]` | none | 11,893 | 77.2 GiB |
| false | `[message_gates, feed_forward]` (the recipe) | none | 11,254 | 62.5 GiB |
| false | `[message_gates, feed_forward]` | layers 6 to 17 | about 7,500 | 33 to 37 GiB |

On 64 H100s the recipe trains at about 610K tokens per second. On GPUs with more memory, remove options
from the bottom of the table up. Shorter sequences do not train faster at the same number of tokens per
forward: two 4,096-token sequences per forward run at the speed and memory of one 8,192-token sequence.

## Tests

```bash
pytest tests/unit_tests/models/inkling2_dense
pytest tests/functional_tests/models/inkling2_dense    # CUDA: the kernels against the eager model
```
