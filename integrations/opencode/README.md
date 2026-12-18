# Keep NemoChonk's first tool turn warm in OpenCode

OpenCode can generate a title while sending the first chat request. Because a
worker's prompt cache tracks one shared conversation lineage, an unrelated
title request arriving between the first prompt and the tool result invalidates
the saved prefix. This optional plugin gives the title a head start. It leaves
title generation, prompts and tool results unchanged.

## Setup

1. Start the NemoChonk server with `DANKATTN_NC_RESUME=1` (retains three
   checkpoints by default; tune with `DANKATTN_NC_RESUME_SLOTS=1..4`). Use a
   private worker within one trust domain. The
   [checkpoint cache](../../nemochonk/ARCHITECTURE_AND_PERF.md#prompt-reuse-experimental)
   is shared by requests to that worker.
2. In a project using OpenCode 2.4.5, create `.opencode/plugins/` and copy
   [nemochonk-title.mjs](nemochonk-title.mjs) there as `nemochonk-title.js`.
   Set the two constants at the top to your OpenCode provider and model keys.
   The example below uses `dankattn/nemochonk`. Merge it into the project's
   `opencode.jsonc`, adjusting the URL for your server.

```json
{
  "providers": {
    "dankattn": {
      "name": "DankAttn",
      "package": "@opencode/ai/providers/openai-compatible",
      "settings": { "baseURL": "http://127.0.0.1:8345/v1" },
      "models": {
        "nemochonk": {
          "modelID": "nemochonk",
          "name": "NemoChonk",
          "capabilities": { "tools": true, "input": ["text", "image"], "output": ["text"] },
          "compatibility": { "reasoningField": "reasoning_content" },
          "limit": { "context": 1048576, "output": 32768 },
          "body": { "reasoning_effort": "low" }
        }
      }
    }
  }
}
```

3. Open a fresh chat and ask the model to read a short local fixture.
   Check the worker log for the title request, first prompt, then a tool
   continuation with `reused` equal to the previous prompt length.
   Remove the plugin file to revert.

The hook waits for matching title response headers on a single-message
context, up to 500 ms. An absent title or another title provider can cost
the full wait. A late title or interleaved session can still evict the slot.
Normal multi-message continuations bypass the wait. Skip this plugin when
title generation uses a different worker or prompt reuse is disabled.

Run `node --test integrations/opencode/nemochonk-title.test.mjs` from the repo root.
