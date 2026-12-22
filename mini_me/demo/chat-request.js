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

if (typeof module !== "undefined") module.exports = {buildGenerateBody};
