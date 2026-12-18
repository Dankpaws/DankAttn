// Match the keys in the OpenCode provider configuration, not the display names.
const providerID = "dankattn";
const modelID = "nemochonk";

function matches(event) {
  return event?.model?.providerID === providerID && event?.model?.id === modelID;
}

export default {
  id: "dankattn-nemochonk-title",
  async setup(ctx) {
    // OpenCode starts naming a new chat concurrently. Let the title reach
    // the single worker first so it cannot evict the first prompt checkpoint.
    const waiting = new Map();
    await ctx.session.hook("http.response", event => {
      if (event?.kind === "title" && matches(event)) waiting.get(event.sessionID)?.();
    }, { providerID });

    await ctx.session.hook("context", async event => {
      if (!matches(event) || !Array.isArray(event?.messages) || event.messages.length !== 1 || !event.sessionID) return;
      const id = event.sessionID;
      if (waiting.has(id)) return;
      // Explicit titles, other title providers and failed requests may never
      // produce a matching response. Bound the wait on the first step only.
      await new Promise(resolve => {
        const done = () => {
          clearTimeout(timer);
          waiting.delete(id);
          resolve();
        };
        const timer = setTimeout(done, 500);
        waiting.set(id, done);
      });
    });
    return () => { for (const done of waiting.values()) done(); };
  },
};
