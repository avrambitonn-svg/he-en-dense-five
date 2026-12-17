# Hebrew–English dense language training

One independent bilingual decoder, five disjoint data shards. This is an early research checkpoint. Responses are unreliable. The parent model at step 866 has 1,543,714,304 parameters, 28 causal Transformer blocks and a tied 151,936 by 1,536 token table. No other model supplied its weights.

Each worker has a long-term budget of **1,000,000,000 full-network target tokens**. The five budgets add up to 5 billion. This is an allocation, not an assertion about completed training. The first material ready for training covers 1,048,576 targets per worker, half per language. Books account for 753,664 of those targets. Future material must be screened and assigned before it can be counted. See [source attribution](SOURCES.md) and [the schedule](allocation.json).

## Parent files

The public release `dense-866-v1` contains 93 losslessly encoded pieces of a single BF16 safetensors file. Checksums and sizes appear in `parent.json`. The optimizer state and tokenizer are versioned separately. All five workers begin with the same parent. Each worker has its own numbered data file and must write output only to its private working directory. The coordinator is worker 1. The other four workers are independent environments.

Do not commit generated training files to the main branch. Keep test prompts, third-party conversations, personal files, access tokens, secrets and payment services out of this workflow.
