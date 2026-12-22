"use strict";

const {test} = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");
const {workbenchRoutes} = require("../mini_me/demo/hindsight/routes.js");

const BASE = "http://127.0.0.1:9994";
const {url, parse} = workbenchRoutes;
const demo = path.join(__dirname, "../mini_me/demo");

const {buildGenerateBody: build, buildHsWritePayload} = require("../mini_me/demo/chat-request.js");

test("each native page has exactly one workbench link", () => {
  const html = fs.readFileSync(path.join(demo, "chat.html"), "utf8");
  const rail = html.match(/<nav\b[^>]*>([\s\S]*?)<\/nav>/)[1];
  for (const page of Object.keys(workbenchRoutes.views)) {
    assert.equal(rail.split('href="#' + page + '"').length, 2, page);
  }
});

test("recent stories distinguish same-minute entries without showing ids or transcripts", () => {
  const source = fs.readFileSync(path.join(demo, "workspace.js"), "utf8");
  const names = vm.runInNewContext(source + "\nworkspace.storyNames", {
    workbenchRoutes, matchMedia: () => ({matches: false}),
  });
  const earlier = {id: "private-id", at: "2026-12-21T10:12:02Z", original: "private-text"};
  const later = {...earlier, at: "2026-12-21T10:12:43Z"};
  const result = names([later, earlier, {id: "private-import"}, {}]);
  assert.equal(new Set(result).size, 4);
  assert.equal(result[1], names([earlier])[0]);
  assert.doesNotMatch(result.join(" "), /private/);
  assert.equal(names([]).length, 0);
});

test("the embed bridge only relays route identity and checks both window and origin", () => {
  const host = "http://127.0.0.1:8804";
  const messages = [];
  const parent = {postMessage: (data, target) => messages.push([data.target, target])};
  let receive, load, tools;
  const doc = {
    URL: BASE + "/banks/demo?view=data&q=private",
    createElement: () => ({}),
    head: {append: node => node.onload()},
    documentElement: {classList: {toggle: (_, open) => { tools = open; }}},
  };
  const frame = {
    contentDocument: doc,
    contentWindow: {location: {href: doc.URL}, addEventListener() {}},
    addEventListener: (_, callback) => { load = callback; },
  };
  const context = {
    parent, URL, URLSearchParams, workbenchRoutes,
    location: new URL(BASE + "/img/mini-me/frame.html#page=facts&bank=demo"),
    document: {referrer: host + "/", querySelector: () => frame},
    window: {addEventListener: (_, callback) => { receive = callback; }},
    MutationObserver: class { observe() {} },
  };
  const script = fs.readFileSync(path.join(demo, "hindsight/frame.js"), "utf8");
  vm.runInNewContext(script, context);
  load();
  assert.deepEqual(messages, [[undefined, host], [url(BASE, "facts", "demo"), host]]);
  const data = {type: "mini-me:tools", open: true};
  receive({origin: host, source: {}, data});
  receive({origin: "http://other.test", source: parent, data});
  assert.equal(tools, false);
  receive({origin: host, source: parent, data});
  assert.equal(tools, true);
});

test("views expose expected Mini-Me to Hindsight mapping", () => {
  assert.deepEqual(workbenchRoutes.views, {
    overview: "home",
    facts: "data",
    graph: "entities",
    documents: "documents",
    pages: "pages",
    recall: "recall",
    reflect: "reflect",
    profile: "profile",
    dashboard: "dashboard",
  });
});

test("url builds native bank and dashboard links", () => {
  const bank = "personal_01";
  const doc = "a".repeat(32);
  assert.equal(
    url(BASE, "facts", bank),
    "http://127.0.0.1:9994/zh-CN/banks/personal_01?view=data",
  );
  assert.equal(
    url(BASE, "documents", bank, doc),
    `http://127.0.0.1:9994/zh-CN/banks/personal_01?view=documents&document=${doc}`,
  );
  assert.equal(url(BASE, "dashboard"), "http://127.0.0.1:9994/zh-CN/dashboard");
});

test("parse accepts zh-CN and optional locale-less paths", () => {
  assert.deepEqual(
    parse(BASE, "http://127.0.0.1:9994/zh-CN/banks/personal_01?view=data&tab=1"),
    {page: "facts", bank: "personal_01"},
  );
  assert.deepEqual(
    parse(BASE, "http://127.0.0.1:9994/banks/mm-test-1?view=entities"),
    {page: "graph", bank: "mm-test-1"},
  );
  assert.deepEqual(parse(BASE, "http://127.0.0.1:9994/zh-CN/dashboard"), {
    page: "dashboard",
    bank: null,
  });
});

test("bidirectional round-trip for every browsable page", () => {
  const bank = "demo-bank";
  for (const page of Object.keys(workbenchRoutes.views)) {
    const built =
      page === "dashboard" ? url(BASE, page) : url(BASE, page, bank);
    assert.ok(built, page);
    assert.deepEqual(parse(BASE, built), {
      page,
      bank: page === "dashboard" ? null : bank,
    });
  }
});

test("rejects invalid bases, pages, banks and document ids", () => {
  assert.equal(url("https://127.0.0.1:9994", "facts", "x"), null);
  assert.equal(url("http://localhost:9994", "facts", "x"), null);
  assert.equal(url(BASE, "missing", "x"), null);
  assert.equal(url(BASE, "facts", "BadBank"), null);
  assert.equal(url(BASE, "facts", ""), null);
  assert.equal(url(BASE, "overview", "x", "deadbeef"), null);
  assert.equal(url(BASE, "documents", "x", "not-hex"), null);
  assert.equal(url(BASE, "dashboard", "x"), null);
});

test("V8 generate payload matches chat send rules", () => {
  const turn = {role: "user", content: "现在呢？"};
  const base = {model: "v8", memoryUse: false, hindsight: false, routeId: "r1",
    memoryRevision: 2, thinking: true, protection: true, shareConfirmed: false};
  const plain = [];
  for (let i = 0; i < 8; i++) {
    plain.push({role: "user", content: "u" + i}, {role: "assistant", content: "a" + i});
  }
  const kept = build(plain, turn, base);
  assert.equal(kept.messages.length, 15);
  assert.equal(kept.messages[0].content, "u1");
  assert.equal(kept.messages.at(-1).content, "现在呢？");
  assert.equal("memory" in kept, false);

  const leaked = [{role: "user", content: "secret", memory: true},
    {role: "assistant", content: "from memory", memory: true}];
  const noLeak = build([...plain, ...leaked], turn, base);
  assert.ok(noLeak.messages.every((m) => m.content !== "secret" && m.content !== "from memory"));

  const hsFirst = build([], turn, {...base, memoryUse: true, hindsight: true, routeId: "tab-a"});
  assert.deepEqual(hsFirst, {models: ["v8"], mode: "chat", thinking: true, protection: true,
    memory: true, route_id: "tab-a",
    messages: [{role: "user", content: "现在呢？"}]});
  assert.equal("memory_revision" in hsFirst, false);
  assert.equal("share_memory" in hsFirst, false);

  const hsFollow = build(
    [{role: "user", content: "上回", memory: true}, {role: "assistant", content: "答", memory: true}],
    turn,
    {...base, memoryUse: true, hindsight: true, memoryRevision: 4, routeId: "tab-a"},
  );
  assert.equal(hsFollow.memory_revision, 4);
  assert.equal(hsFollow.messages.length, 3);
  assert.equal(hsFollow.share_memory, undefined);

  const workspace = build(
    plain, turn,
    {...base, memoryUse: true, hindsight: false, shareConfirmed: true},
  );
  assert.deepEqual(workspace.messages, [turn]);
  assert.equal(workspace.route_id, "r1");
  assert.equal(workspace.share_memory, true);
});

test("Hindsight preview query does not ask for external consent", () => {
  const source = fs.readFileSync(path.join(demo, "chat.js"), "utf8");
  assert.doesNotMatch(source, /hsAction\("query", \{question, consent/);
  assert.doesNotMatch(source, /hs\.judge/);
  assert.match(source, /hsAction\("query", \{question\}\)/);
  const html = fs.readFileSync(path.join(demo, "chat.html"), "utf8");
  assert.doesNotMatch(html, /hs\.model/);
});

test("approval and deletion bind to the displayed source and revision", () => {
  const view = {source: "src-1", revision: 2};
  const selection = {approved: {f1: "dig"}, candidate: true};
  assert.deepEqual(buildHsWritePayload("forget", view, "src-1"), view);
  assert.deepEqual(buildHsWritePayload("approve", view, "src-1", selection), {...view, ...selection});
  for (const action of ["approve", "forget", "revoke-all"]) {
    assert.throws(() => buildHsWritePayload(action, view, "src-2", selection));
    for (const revision of [null, undefined, true, 1.5])
      assert.throws(() => buildHsWritePayload(action, {...view, revision}, "src-1", selection));
  }
});

test("an unavailable source only supports explicit withdrawal, never approval", () => {
  const view = {source: "src-1", revision: 0, unavailable: true};
  const selection = {approved: {f1: "dig"}, candidate: true};
  assert.throws(() => buildHsWritePayload("approve", view, "src-1", selection));
  assert.deepEqual(buildHsWritePayload("revoke-all", view, "src-1", selection),
    {source: "src-1", revision: 0, approved: {}, candidate: false});
});

test("parse rejects foreign origins, credentials and malformed paths", () => {
  const good = "http://127.0.0.1:9994/zh-CN/banks/personal_01?view=data";
  assert.equal(parse(BASE, "http://evil.test/zh-CN/banks/personal_01?view=data"), null);
  assert.equal(parse(BASE, "http://user:pass@127.0.0.1:9994/zh-CN/dashboard"), null);
  assert.equal(parse(BASE, "http://127.0.0.1:9994/zh-CN/other/personal_01?view=data"), null);
  assert.deepEqual(parse(BASE, BASE + "/zh-CN/banks/personal_01"), {page: "overview", bank: "personal_01"});
  for (const bad of [BASE + "/extra", "http://127.1:9994", "http://127.0.0.1:65536"]) {
    assert.equal(url(bad, "graph", "demo"), null);
  }
  assert.equal(parse(BASE, good.replace("view=data", "view=unknown")), null);
  assert.equal(parse("http://127.0.0.1:8888", good), null);
});
