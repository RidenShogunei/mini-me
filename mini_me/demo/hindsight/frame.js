"use strict";

// Served by the control plane. Only the nested document receives the theme.
// The outer workbench stays on its own origin and never reads the native DOM.
(() => {
  const origin = location.origin + (location.port ? "" : ":80");
  const host = document.referrer && new URL(document.referrer).origin;
  if (parent === window || !/^http:\/\/127\.0\.0\.1:[1-9]\d{0,4}$/.test(host)) return;
  const params = new URLSearchParams(location.hash.slice(1));
  const url = workbenchRoutes.url(origin, params.get("page"), params.get("bank"), params.get("document"));
  if (!url) return;
  const frame = document.querySelector("iframe");
  parent.postMessage({type: "mini-me:ready"}, host);
  let previous, tools = false;

  function sync() {
    const href = frame.contentWindow.location.href;
    if (previous === href) return;
    previous = href;
    const state = workbenchRoutes.parse(origin, href);
    // Never send document contents, filters, or arbitrary query parameters.
    const target = state && workbenchRoutes.url(origin, state.page, state.bank);
    parent.postMessage({type: "mini-me:view", target}, host);
  }

  window.addEventListener("message", event => {
    if (event.origin !== host || event.source !== parent || event.data?.type !== "mini-me:tools") return;
    tools = event.data.open === true;
    frame.contentDocument?.documentElement.classList.toggle("mm-tools", tools);
  });

  frame.addEventListener("load", () => {
    const doc = frame.contentDocument;
    if (!doc || doc.URL === "about:blank") return;
    const style = doc.createElement("link");
    style.rel = "stylesheet";
    style.href = new URL("theme.css", location.href).href;
    style.onload = () => {
      frame.hidden = false;
      previous = null;
      sync();
      // Next.js also changes views without a document load.
      const observer = new MutationObserver(sync);
      observer.observe(doc.body, {subtree: true, childList: true});
      frame.contentWindow.addEventListener("popstate", sync);
      frame.contentWindow.addEventListener("pagehide", () => observer.disconnect(), {once: true});
    };
    style.onerror = () => {
      frame.hidden = false;
      parent.postMessage({type: "mini-me:unstyled"}, host);
    };
    doc.documentElement.classList.toggle("mm-tools", tools);
    doc.head.append(style);
  });
  frame.src = url;
})();
