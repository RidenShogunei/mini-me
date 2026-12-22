"use strict";

function buildGenerateBody(entries, turn, opts) {
  const key = opts.model;
  const useMemory = key === "v8" && opts.memoryUse;
  const prior = useMemory ? (opts.hindsight ? entries : []) : entries.filter(entry => !entry.memory);
  const recent = prior.slice(-14);
  const messages = [...recent, turn].map(({role, content}) => ({role, content}));
  const body = {
    models: [key],
    messages,
    mode: "chat",
    thinking: key === "v8" && opts.thinking,
    protection: opts.protection,
  };
  if (!useMemory) return body;
  body.memory = true;
  if (opts.hindsight) {
    body.route_id = opts.routeId;
    if (recent.some(entry => entry.memory)) {
      body.memory_revision = opts.memoryRevision;
    }
    return body;
  }
  if (opts.shareConfirmed === true) {
    body.route_id = opts.routeId;
    body.share_memory = true;
  }
  return body;
}

// Only the displayed review carries authority to write. Chat revisions can be newer.
function buildHsWritePayload(action, view, source, options = {}) {
  if (!source || source !== view?.source || !Number.isInteger(view.revision))
    throw Error("来源已变化，请刷新后重新确认");
  const revision = view.revision;
  if (action === "forget") return {source, revision};
  if (action === "revoke-all") return {source, revision, approved: {}, candidate: false};
  if (action !== "approve" || view.unavailable || !options.approved)
    throw Error("请先重新加载记忆");
  return {source, revision, approved: options.approved, candidate: options.candidate === true};
}

if (typeof module !== "undefined") module.exports = {buildGenerateBody, buildHsWritePayload};
