# Mistral 5 Nano Preview (NemoChonk 95B-A7B) for DankAttn

Day-0 native pack for Apple Silicon Metal 4. This model combines Gated
DeltaProduct recurrence, sparse multi-query attention and top-10 expert routing.
The pack uses MXFP4 routed experts, MXFP8 projections and BF16 weights for
the recurrent mixers. MTP drafting and Pixtral image input use separate overlays.

## Local serving

Use a native pack directory containing the v1 manifest, shards, `params.json`
and `tekken.json`. Install the DankAttn server dependencies and a Tekken v15
loader (`mistral-common==2.0.0rc1` or `tiktoken`). Image input also requires
`opencv-python-headless` and the vision overlay.

```sh
sh build.sh nemochonk
bin/dankattn serve nemochonk start --pack "$NEMOCHONK_PACK" --port 8345
curl http://127.0.0.1:8345/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"How many primes are below 100?"}],"reasoning_effort":"high","max_tokens":1024}'
```

Choose `low`, `high` (default) or `max` reasoning effort. Sampling defaults
are temperature 1.0, top-p 1.0 and min-p 0.005. Chat completions separate
`reasoning_content` from the answer. Anthropic Messages returns thinking
blocks. Responses and text completions are also available. The service binds
to loopback. Set `DANKATTN_API_KEY` for bearer authentication.

The architectural maximum is 1,048,576 tokens. Use `--cap` to reduce the
allocation. Validate capacity and output quality on the target machine before
deployment. Review generated tool arguments before executing any action.

## Benchmark results

TBD — populate via recipe_provenance.py --render-card after Mac Studio pack & bench

## Checkpoint revision, pack recipe and provenance

TBD — populate via recipe_provenance.py --render-card after Mac Studio pack & bench
