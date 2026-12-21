"use strict";

const workbenchRoutes = (() => {
  const views = {
    overview: "home",
    facts: "data",
    graph: "entities",
    documents: "documents",
    pages: "pages",
    recall: "recall",
    reflect: "reflect",
    profile: "profile",
    dashboard: "dashboard",
  };

  const BANK_RE = /^[a-z0-9_-]{1,64}$/;
  const DOC_RE = /^[a-f0-9]{32}$/;
  const LOCALE = "(?:[a-z]{2}(?:-[A-Za-z0-9]+)?/)?";
  const DASH_PATH = new RegExp(`^/${LOCALE}dashboard/?$`);
  const BANK_PATH = new RegExp(`^/${LOCALE}banks/([^/]+)/?$`);

  const viewToPage = Object.create(null);
  for (const [page, view] of Object.entries(views)) {
    if (page !== "dashboard") viewToPage[view] = page;
  }

  function origin(base) {
    const match = typeof base === "string" && /^http:\/\/127\.0\.0\.1:([1-9][0-9]{0,4})$/.exec(base);
    return match && +match[1] <= 65535 ? new URL(base).origin : null;
  }

  function url(base, page, bank, documentId) {
    const root = origin(base);
    if (!root || !Object.hasOwn(views, page)) return null;
    if (page === "dashboard") {
      if (bank != null && bank !== "") return null;
      if (documentId != null && documentId !== "") return null;
      return new URL("/zh-CN/dashboard", root + "/").href;
    }
    if (typeof bank !== "string" || !BANK_RE.test(bank)) return null;
    if (documentId != null && documentId !== "") {
      if (page !== "documents" || !DOC_RE.test(documentId)) return null;
    }
    const target = new URL("/zh-CN/banks/" + encodeURIComponent(bank), root + "/");
    target.searchParams.set("view", views[page]);
    if (page === "documents" && documentId) target.searchParams.set("document", documentId);
    return target.href;
  }

  function parse(base, href) {
    const root = origin(base);
    if (!root || typeof href !== "string" || !href) return null;
    let u;
    try {
      u = new URL(href);
    } catch {
      return null;
    }
    if (u.origin !== root || u.username || u.password || u.protocol !== "http:") return null;

    if (DASH_PATH.test(u.pathname)) return {page: "dashboard", bank: null};

    const bankMatch = u.pathname.match(BANK_PATH);
    if (!bankMatch) return null;
    const bank = bankMatch[1];
    if (!BANK_RE.test(bank)) return null;

    // The native dashboard opens a bank at its bare URL.
    const view = u.searchParams.get("view") ?? "home";
    if (!view || !Object.hasOwn(viewToPage, view)) return null;
    return {page: viewToPage[view], bank};
  }

  return {views, url, parse};
})();

if (typeof module !== "undefined" && module.exports != null) {
  module.exports = {workbenchRoutes};
}
