"use strict";

// Only the V4 status response activates the workbench. Keep chat.js in charge of
// the conversation, inference settings, consent and approval controls.
const workspace = (() => {
  const {views, url, parse} = workbenchRoutes;
  const icons = {
    mic: "M8 6a4 4 0 1 1 8 0v6a4 4 0 0 1-8 0z M5 11v1a7 7 0 0 0 14 0v-1 M12 19v3 M9 22h6",
    chat: "M5 18a3 3 0 0 1-2-3V6a3 3 0 0 1 3-3h12a3 3 0 0 1 3 3v9a3 3 0 0 1-3 3h-7l-6 4z M8 9h8 M8 13h5",
    pen: "M4 16 16 4l4 4L8 20l-5 1z M13 7l4 4 M13 20h8",
    layers: "M2 7l10-5 10 5-10 5z M2 12l10 5 10-5 M2 17l10 5 10-5",
    graph: "M15 5a3 3 0 1 1-6 0 3 3 0 1 1 6 0 M8 18a3 3 0 1 1-6 0 3 3 0 1 1 6 0 M22 18a3 3 0 1 1-6 0 3 3 0 1 1 6 0 M10 8 6 15 M14 8l4 7 M8 18h8",
    file: "M5 2h9l5 5v15H5z M14 2v6h5 M9 12h6 M9 16h6",
    grid: "M3 3h7v7H3z M14 3h7v7h-7z M3 14h7v7H3z M14 14h7v7h-7z",
    book: "M12 6Q8 3 2 4v15q6-1 10 2 4-3 10-2V4q-6-1-10 2v15",
    search: "M17 10a7 7 0 1 1-14 0 7 7 0 1 1 14 0 M15 15l6 6",
    spark: "M10 3Q9 11 2 12q7 1 8 9 1-8 8-9-7-1-8-9Z M19 2v6 M16 5h6",
    config: "M5 5h14v14H5z M9 9h6v6H9z M9 2v3 M15 2v3 M9 19v3 M15 19v3 M2 9h3 M2 15h3 M19 9h3 M19 15h3",
    banks: "M3 6a9 3 0 1 0 18 0 9 3 0 1 0-18 0v12a9 3 0 0 0 18 0V6 M3 12a9 3 0 0 0 18 0",
    more: "M5 11a1 1 0 1 0 0 2 1 1 0 1 0 0-2 M12 11a1 1 0 1 0 0 2 1 1 0 1 0 0-2 M19 11a1 1 0 1 0 0 2 1 1 0 1 0 0-2",
    info: "M22 12a10 10 0 1 1-20 0 10 10 0 1 1 20 0 M12 11v5 M12 7.5v.5",
    menu: "M5 3h14q2 0 2 2v14q0 2-2 2H5q-2 0-2-2V5q0-2 2-2z M9 3v18",
    lock: "M6 10h12q2 0 2 2v7q0 2-2 2H6q-2 0-2-2v-7q0-2 2-2z M8 10V7a4 4 0 0 1 8 0v3 M12 14v3",
    draft: "M5 3h11l5 5v11q0 2-2 2H5q-2 0-2-2V5q0-2 2-2z M8 3v6h7V3 M8 21v-7h8v7",
    right: "M9 5l7 7-7 7",
    focus: "M3 9V4h5m8 0h5v5m0 6v5h-5M8 20H3v-5",
    send: "M12 20V4M5 11l7-7 7 7",
    arrow: "M6 18 18 6 M6 6h12v12",
    reload: "M20 5v6h-6 M20 11a8 8 0 1 0-2 7",
    tune: "M3 7h3m4 0h11M3 17h11m4 0h3 M10 7a2 2 0 1 1-4 0 2 2 0 1 1 4 0 M18 17a2 2 0 1 1-4 0 2 2 0 1 1 4 0",
  };
  let bank, page, base, fallbackTimer, navigation = 0;

  function sourceLink(source) {
    const link = document.createElement("a");
    link.href = "#documents?" + new URLSearchParams({bank: hs.bank, document: source});
    link.textContent = "查看原文 →";
    return link;
  }

  // Sources arrive newest first. Number entries within the same minute without
  // fetching transcripts or exposing internal document IDs on the home screen.
  function storyNames(docs) {
    const dates = new Intl.DateTimeFormat("zh-CN", {
      month: "long", day: "numeric", hour: "2-digit", minute: "2-digit",
    });
    const counts = new Map();
    const labels = docs.map(doc => {
      const date = doc.at && new Date(doc.at);
      const name = date && Number.isFinite(date.getTime()) ? dates.format(date) : "导入记录";
      counts.set(name, (counts.get(name) || 0) + 1);
      return name;
    });
    return labels.map(name => {
      const count = counts.get(name);
      counts.set(name, count - 1);
      return count === 1 ? name : name + " · 第 " + count + " 篇";
    });
  }

  function syncSource() {
    const source = byId("hs-sources").value;
    byId("review-source").hidden = !source;
    byId("review-source").href = sourceLink(source).href;
    byId("hs-forget").hidden = !source;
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

  function linkBank() {
    for (const link of byId("rail").querySelectorAll("nav a")) {
      const key = link.hash.slice(1).split("?")[0];
      if (Object.hasOwn(views, key) && key !== "dashboard") {
        link.href = "#" + key + "?" + new URLSearchParams({bank});
      }
    }
    byId("bank").hidden = page === "dashboard";
    byId("bank").value = bank;
  }

  function markPage(target) {
    const links = [...byId("rail").querySelectorAll('a[href^="#"]:not(.brand)')];
    const active = links.find(link => link.hash.split("?")[0] === "#" + target) || links[0];
    if (active.closest("details")) active.closest("details").open = true;
    page = active.hash.slice(1).split("?")[0];
    for (const link of links) {
      if (link === active) link.setAttribute("aria-current", "page");
      else link.removeAttribute("aria-current");
    }
    const title = active.getAttribute("aria-label") || active.textContent;
    byId("page-title").textContent = title;
    document.title = title + " · Mini-Me";
    byId("control").title = "Mini-Me · " + title;
  }

  function nativeView(event) {
    const frame = byId("control");
    if (event.origin !== new URL(base).origin || event.source !== frame.contentWindow ||
        frame.hidden || byId("explorer").hidden) return;
    if (event.data?.type === "mini-me:ready") {
      clearTimeout(fallbackTimer);
      return;
    }
    if (event.data?.type === "mini-me:unstyled") {
      byId("embed-status").textContent = "未能加载工作台样式，当前显示原生界面。";
      byId("embed-status").hidden = false;
      byId("native-tools").hidden = true;
      return;
    }
    if (event.data?.type !== "mini-me:view") return;
    const state = parse(base, event.data.target);
    clearTimeout(fallbackTimer);
    byId("embed-status").hidden = true;
    byId("native-tools").hidden = false;
    if (!state || (state.page === page && (!state.bank || state.bank === bank))) return;
    // An internal link (including a dashboard row) already performed the navigation.
    // Keep the active tab, bank and address in sync without remounting the document.
    markPage(state.page);
    if (state.bank) {
      bank = state.bank;
      const select = byId("bank");
      if (![...select.options].some(item => item.value === bank)) select.add(new Option(bank, bank));
    }
    linkBank();
    byId("native").href = url(base, page, state.bank);
    history.replaceState(null, "", "#" + page + (state.bank ? "?" + new URLSearchParams({bank}) : ""));
  }

  async function explore(query) {
    const stamp = navigation;
    const frame = byId("control");
    const select = byId("bank");
    const status = byId("embed-status");
    frame.hidden = byId("empty").hidden = byId("native-tools").hidden = true;
    byId("native-tools").setAttribute("aria-pressed", "false");
    byId("native").href = url(base, "dashboard");
    select.disabled = true;
    select.hidden = page === "dashboard";
    status.hidden = false;
    status.textContent = "正在连接记忆库…";
    try {
      const {banks} = await hsAction("banks");
      if (stamp !== navigation) return;
      const requested = query.get("bank") || bank;
      bank = banks.includes(requested) ? requested : hs.bank;
      select.replaceChildren(...[...new Set([hs.bank, ...banks])].map(id =>
        new Option(id === hs.bank ? "个人库 · " + id : id.startsWith("mm-test-") ?
          "测试库 · " + id.slice(8) : id, id)));
      select.disabled = false;
      linkBank();
      if (page !== "dashboard" && !banks.includes(bank)) {
        status.hidden = true;
        empty("个人库还没有记忆", "导入第一段经历后，就可以在这里浏览。聊天只使用审核通过的事实。",
          banks.find(id => id.startsWith("mm-test-")));
        return;
      }
      const params = new URLSearchParams({page});
      if (page !== "dashboard") params.set("bank", bank);
      if (page === "documents" && bank === hs.bank && /^[a-f0-9]{32}$/.test(query.get("document"))) {
        params.set("document", query.get("document"));
      }
      const nativeUrl = url(base, page, params.get("bank"), params.get("document"));
      byId("native").href = nativeUrl;
      const next = frame.cloneNode(false);
      next.src = base + "/img/mini-me/frame.html#" + params;
      next.hidden = false;
      frame.replaceWith(next);
      // A separately managed or older control plane might lack the adapter.
      fallbackTimer = setTimeout(() => {
        if (stamp !== navigation) return;
        next.src = nativeUrl;
        status.textContent = "未连接到统一导航，已切换到原生界面。可用右上角箭头独立打开。";
      }, 12000);
    } catch (error) {
      if (stamp !== navigation) return;
      status.hidden = true;
      empty("暂时无法读取记忆库", error.message + "，请稍后重新载入。");
    }
  }

  const narrow = matchMedia("(max-width: 820px)");

  function syncMenu() {
    const open = document.body.classList.contains("nav-open");
    byId("shade").hidden = !open;
    byId("menu").setAttribute("aria-expanded", narrow.matches ? open :
      !document.body.classList.contains("nav-closed"));
  }

  function closeMenu() {
    document.body.classList.remove("nav-open");
    syncMenu();
  }

  function focusMode(on) {
    document.body.classList.toggle("focused", on);
    const button = byId("focus");
    button.setAttribute("aria-pressed", on);
    button.title = on ? "退出专注书写 (Esc)" : "专注书写";
    button.setAttribute("aria-label", button.title);
    if (on) {
      closeMenu();
      byId("hs-text").focus();
    }
  }

  function route() {
    ++navigation;
    clearTimeout(fallbackTimer);
    const [target, params] = location.hash.slice(1).split("?");
    markPage(target);
    journal.leave(page);
    const browsing = Object.hasOwn(views, page);
    closeMenu();
    if (page !== "record") focusMode(false);
    byId("focus").hidden = page !== "record";
    byId("options-title").hidden = page !== "settings";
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
    byId("bank-name").textContent = hs.bank === "mini-me-personal" ? "个人记忆库" : hs.bank;
    journal.start();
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
    byId("focus").onclick = () => focusMode(!document.body.classList.contains("focused"));
    byId("menu").onclick = () => {
      document.body.classList.toggle(narrow.matches ? "nav-open" : "nav-closed");
      syncMenu();
    };
    byId("shade").onclick = closeMenu;
    narrow.addEventListener("change", closeMenu);
    document.addEventListener("keydown", event => {
      if (event.key !== "Escape" || event.isComposing) return;
      if (document.body.classList.contains("nav-open")) {
        closeMenu();
        byId("menu").focus();
      } else if (document.body.classList.contains("focused")) {
        focusMode(false);
        byId("focus").focus();
      }
    });
    byId("rail").onclick = event => {
      if (event.target.closest("a")) closeMenu();
    };
    byId("bank").onchange = event => go(event.target.value);
    byId("reload").onclick = route;
    byId("native-tools").onclick = event => {
      const toggle = event.currentTarget;
      const open = toggle.getAttribute("aria-pressed") !== "true";
      toggle.setAttribute("aria-pressed", String(open));
      byId("control").contentWindow.postMessage({type: "mini-me:tools", open}, base);
    };
    window.addEventListener("message", nativeView);
    window.addEventListener("hashchange", route);
    route();
  }
  return {start, syncSource, evidence, sourceLink, storyNames};
})();
