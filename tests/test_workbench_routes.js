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

test("each native page has exactly one workbench link", () => {
  const html = fs.readFileSync(path.join(demo, "chat.html"), "utf8");
  const rail = html.match(/<nav\b[^>]*>([\s\S]*?)<\/nav>/)[1];
  for (const page of Object.keys(workbenchRoutes.views)) {
    assert.equal(rail.split('href="#' + page + '"').length, 2, page);
  }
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
