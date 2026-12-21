# Keep NemoChonk's first tool turn warm in OpenCode

OpenCode can generate a title while sending the first chat request. At `fb3e2ad`,
automatic multi-lane serving shares a paged Radix cache across requests.
A title can coexist with a tool conversation. The optional plugin gives
the title a head start when limited checkpoint space or a single lineage
causes the first tool continuation to miss its prefix.

## Setup

1. Start `dankattn run nemochonk` on port 8345. Try the default
   [paged cache](../../nemochonk/ARCHITECTURE_AND_PERF.md#concurrent-serving)
   first. For [single-slot reuse](../../nemochonk/ARCHITECTURE_AND_PERF.md#single-slot-prompt-reuse-experimental),
   run `DANKATTN_NC_RESUME=1 dankattn run nemochonk --lanes 1`. This requests
   two lineages with three prompt slots each, subject to memory. Keep the
   worker private to one trust domain.
2. In a project using OpenCode 2.4.5, create `.opencode/plugins/` and copy
   [nemochonk-title.mjs](nemochonk-title.mjs) there as `nemochonk-title.js`.
   Set the two constants at the top to your OpenCode provider and model keys.
   The example below uses `dankattn/nemochonk`. Merge it into the project's
   `opencode.jsonc`, adjusting the URL and context limit to match
   your server. The example assumes vision support and local access
   without authentication.

```json
{
  "providers": {
    "dankattn": {
      "name": "DankAttn",
      "package": "@opencode/ai/providers/openai-compatible",
      "settings": { "baseURL": "http://127.0.0.1:8345/v1", "apiKey": "local-only" },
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
   Inspect `usage.prompt_tokens_details.cached_tokens` on the tool
   continuation. The match may include part of the assistant turn.
   Remove the plugin file to revert.

The hook waits for matching title response headers on a single-message
context, up to 500 ms. An absent title or another title provider can cost
the full wait. A late title or interleaved session can still evict the slot.
Normal multi-message continuations bypass the wait. Skip this plugin when
title generation uses a different worker or prompt reuse is disabled.

### Streaming and cancellation

The hook observes response headers by session ID and leaves the chat
stream and Stop handling to OpenCode. Unloading the plugin releases pending
waits. DankAttn schedules engine cancellation asynchronously and skips
cancelled requests during replay after engine exit. If you also use the
[OpenChamber MCP adapter](../openchamber/README.md#request-ids-streaming-and-stop-at-fb3e2ad),
give each concurrent tool call a unique JSON-RPC ID. The adapter rejects
duplicates of active IDs and keeps the original task available for cancellation.
This rule applies to MCP calls. The title hook uses OpenCode session IDs.

Run `node --test integrations/opencode/nemochonk-title.test.mjs` from the repo root.
