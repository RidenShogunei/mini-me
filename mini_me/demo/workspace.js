"use strict";

// Only the V4 status response activates the workbench. Keep chat.js in charge of
// the conversation, inference settings, consent and approval controls.
const workspace = (() => {
  const views = {overview: "home", facts: "data", documents: "documents", graph: "entities"};
  const icons = {
    chat: "M5 18a3 3 0 0 1-2-3V6a3 3 0 0 1 3-3h12a3 3 0 0 1 3 3v9a3 3 0 0 1-3 3h-7l-6 4z M8 9h8 M8 13h5",
    pen: "M4 16 16 4l4 4L8 20l-5 1z M13 7l4 4 M13 20h8",
    check: "M8 4H5v17h14V4h-3 M8 2h8v5H8z M8 13l3 3 5-5",
    layers: "M2 7l10-5 10 5-10 5z M2 12l10 5 10-5 M2 17l10 5 10-5",
    graph: "M15 5a3 3 0 1 1-6 0 3 3 0 1 1 6 0 M8 18a3 3 0 1 1-6 0 3 3 0 1 1 6 0 M22 18a3 3 0 1 1-6 0 3 3 0 1 1 6 0 M10 8 6 15 M14 8l4 7 M8 18h8",
    file: "M5 2h9l5 5v15H5z M14 2v6h5 M9 12h6 M9 16h6",
    grid: "M3 3h7v7H3z M14 3h7v7h-7z M3 14h7v7H3z M14 14h7v7h-7z",
    menu: "M3 5h18 M3 12h18 M3 19h18",
    arrow: "M6 18 18 6 M6 6h12v12",
    reload: "M20 5v6h-6 M20 11a8 8 0 1 0-2 7",
    tune: "M3 7h3m4 0h11M3 17h11m4 0h3 M10 7a2 2 0 1 1-4 0 2 2 0 1 1 4 0 M18 17a2 2 0 1 1-4 0 2 2 0 1 1 4 0",
  };
  let bank, page, base, navigation = 0;

  function sourceLink(source) {
    const link = document.createElement("a");
    link.href = "#documents?" + new URLSearchParams({bank: hs.bank, document: source});
    link.textContent = "查看原文 →";
    return link;
  }

  function syncSource() {
    const source = byId("hs-sources").value;
    byId("review-source").hidden = !source;
    byId("review-source").href = sourceLink(source).href;
    byId("hs-approve").hidden = byId("hs-forget").hidden = !source;
  }

  function evidence(cards) {
    const box = document.createElement("details");
    const summary = document.createElement("summary");
    summary.textContent = "本轮参考的记忆 · " + cards.length + " 条";
    box.append(summary);
    for (const card of cards) {
      const row = document.createElement("p");
      row.append(card.text, " ", sourceLink(card.source));
      box.append(row);
    }
    return box;
  }

  function go(target) {
    const query = new URLSearchParams({bank: target});
    const next = "#" + page + "?" + query;
    if (location.hash === next) route();
    else location.hash = next;
  }

  function empty(title, note, sample) {
    byId("empty").hidden = false;
    byId("empty-title").textContent = title;
    byId("empty-note").textContent = note;
    byId("sample").hidden = !sample;
    byId("sample").onclick = () => go(sample);
  }

  async function explore(query) {
    const stamp = navigation;
    const frame = byId("control");
    const select = byId("bank");
    frame.hidden = byId("empty").hidden = true;
    byId("native").href = base + "/zh-CN/dashboard";
    select.disabled = true;
    try {
      const {banks} = await hsAction("banks");
      if (stamp !== navigation) return;
      const requested = query.get("bank") || bank;
      bank = banks.includes(requested) ? requested : hs.bank;
      select.replaceChildren(...[...new Set([hs.bank, ...banks])].map(id =>
        new Option(id === hs.bank ? "个人库 · " + id : id.startsWith("mm-test-") ?
          "测试库 · " + id.slice(8) : id, id)));
      select.value = bank;
      select.disabled = false;
      for (const link of byId("rail").querySelectorAll("nav a")) {
        const key = link.hash.slice(1).split("?")[0];
        if (Object.hasOwn(views, key)) link.href = "#" + key + "?" + new URLSearchParams({bank});
      }
      if (!banks.includes(bank)) {
        empty("个人库还没有记忆", "导入第一段经历后，就可以在这里浏览。聊天只使用审核通过的事实。",
          banks.find(id => id.startsWith("mm-test-")));
        return;
      }
      const url = new URL("/zh-CN/banks/" + encodeURIComponent(bank), base);
      url.searchParams.set("view", views[page]);
      if (page === "documents" && bank === hs.bank && /^[a-f0-9]{32}$/.test(query.get("document"))) {
        url.searchParams.set("document", query.get("document"));
      }
      byId("native").href = url.href;
      frame.title = "Hindsight · " + byId("page-title").textContent;
      // Discard the previous admin document before changing the bank label.
      const next = frame.cloneNode(false);
      next.src = url.href;
      next.hidden = false;
      frame.replaceWith(next);
    } catch (error) {
      if (stamp === navigation) empty("暂时无法读取记忆库", error.message + "，请稍后重新载入。");
    }
  }

  function route() {
    ++navigation;
    const [target, params] = location.hash.slice(1).split("?");
    const links = [...byId("rail").querySelectorAll('a[href^="#"]:not(.brand)')];
    const active = links.find(link => link.hash.split("?")[0] === "#" + target) || links[0];
    page = active.hash.slice(1).split("?")[0];
    const browsing = Object.hasOwn(views, page);
    document.body.classList.remove("nav-open");
    for (const link of links) {
      if (link === active) link.setAttribute("aria-current", "page");
      else link.removeAttribute("aria-current");
    }
    byId("page-title").textContent = active.getAttribute("aria-label") || active.textContent;
    document.title = byId("page-title").textContent + " · Mini-Me";
    byId("personal").hidden = browsing;
    byId("browse").hidden = byId("explorer").hidden = !browsing;
    document.querySelector(".chat > .panel").hidden = browsing;
    byId("conversation").hidden = page !== "chat";
    byId("options").hidden = page !== "settings" && page !== "chat";
    byId("model-info").hidden = page !== "settings";
    byId("hs").hidden = page !== "record" && page !== "review";
    byId("record").hidden = page !== "record";
    byId("review").hidden = page !== "review";
    document.querySelector(".chat").scrollTop = 0;
    if (browsing) explore(new URLSearchParams(params));
    else if (page === "chat") message.focus();
  }

  function start() {
    const port = /^[1-9][0-9]{0,4}$/.test(hs.ui) && +hs.ui <= 65535 ? hs.ui : "9994";
    base = "http://127.0.0.1:" + port;
    bank = hs.bank;
    document.body.classList.add("workbench");
    byId("rail").hidden = byId("bar").hidden = byId("welcome").hidden = false;
    byId("personal").textContent = "个人库 · " + hs.bank;
    byId("extractor").textContent = hs.retain;
    for (const node of document.querySelectorAll("[data-icon]")) {
      const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
      svg.setAttribute("viewBox", "0 0 24 24");
      svg.setAttribute("aria-hidden", "true");
      const path = document.createElementNS(svg.namespaceURI, "path");
      path.setAttribute("d", icons[node.dataset.icon]);
      svg.append(path);
      node.prepend(svg);
    }
    byId("menu").onclick = () => document.body.classList.toggle(
      matchMedia("(max-width: 820px)").matches ? "nav-open" : "nav-closed");
    byId("rail").onclick = () => document.body.classList.remove("nav-open");
    byId("bank").onchange = event => go(event.target.value);
    byId("reload").onclick = route;
    window.addEventListener("hashchange", route);
    route();
  }
  return {start, syncSource, evidence, sourceLink};
})();
