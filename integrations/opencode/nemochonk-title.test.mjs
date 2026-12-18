import assert from "node:assert/strict";
import { test } from "node:test";
import plugin from "./nemochonk-title.mjs";

async function setup(t) {
  const hooks = {};
  const close = await plugin.setup({ session: { hook(name, fn) { hooks[name] = fn; } } });
  t.after(close);
  return { start: hooks.context, response: hooks["http.response"], close };
}

const first = { sessionID: "a", model: { providerID: "dankattn", id: "nemochonk" }, messages: [{}] };

test("only a matching title can release a pending first step", async t => {
  const { start, response } = await setup(t);
  const title = { ...first, kind: "title" };
  let released = false;
  const pending = start(first).then(() => { released = true; });
  await response({ ...title, kind: "primary" });
  await response({ ...title, sessionID: "b" });
  await response({ ...title, model: { ...first.model, id: "other" } });
  assert.equal(released, false);
  response(title);
  await pending;
});

test("other providers, models and continuations bypass the wait", async t => {
  const { start } = await setup(t);
  for (const event of [
    { ...first, model: { ...first.model, providerID: "other" } },
    { ...first, model: { ...first.model, id: "other" } },
    { ...first, messages: [{}, {}, {}] },
  ]) {
    assert.equal(await Promise.race([start(event), Promise.resolve("blocked")]), undefined);
  }
});

test("cleanup and missing title both release waiters", { timeout: 3000 }, async t => {
  const { start, close } = await setup(t);
  await start(first);
  const pending = start(first);
  close();
  await pending;
});

test("malformed or incomplete events are ignored without throwing", async t => {
  const { start, response } = await setup(t);
  for (const event of [null, {}, { model: null }, { ...first, messages: null }]) {
    await response(event);
    assert.equal(await Promise.race([start(event), Promise.resolve("blocked")]), undefined);
  }
});
