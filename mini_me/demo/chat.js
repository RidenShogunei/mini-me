"use strict";
const byId = (id) => document.getElementById(id);
const model = byId("model");
const message = byId("message");
const progress = byId("progress");
const thinking = byId("thinking");
const protection = byId("protection");
const memoryUse = byId("memory-use");
const chats = Object.fromEntries([...model.options].map(({value}) => [value, []]));
let busy = false;
let memoryEnabled = false;
let agentEnabled = false;
let hs = null;
const toolLabels = {
  resolve: "目录复查", search: "搜索", related: "关联", timeline: "时间线", finish: "选取", abstain: "缺证", conflict: "冲突",
  first: "最早", last: "最近", compare: "对比", unclear: "待确认", unrelated: "无关", focus: "核对",
};
const toolPath = (trace) => (trace || []).map(name => toolLabels[name] || name).join(" → ");
let routeId = "";
let memoryRevision = null;
let memoryReplaceId = "";
let editingCard = null;
let memoryBusy = false;
let pendingClaims = [];
let hsView = null;

const memoryFields = ["memory-privacy", "share-once", "memory-event", "memory-date", "extract", "report", "memory-key", "memory-value", "memory-save", "memory-cancel", "memory-question", "memory-query", "memory-use", "organize", "pending-refresh", "pending-approve", "pending-reject"];

function setMemoryBusy(disabled) {
  for (const item of byId("hs").querySelectorAll("button,input,select,textarea")) item.disabled = disabled;
  memoryBusy = disabled;
  if (hs) {
    journal.sync();
    byId("hs-sources").disabled = disabled || !byId("hs-sources").value;
  }
  for (const id of memoryFields) byId(id).disabled = disabled;
  for (const button of byId("memory-list").querySelectorAll("button")) button.disabled = disabled;
  for (const box of byId("pending-list").querySelectorAll("input")) box.disabled = disabled;
}

function hsAction(action, data = {}) {
  return request("/api/memory", {
    method: "POST", headers: {"Content-Type": "application/json"},
    body: JSON.stringify({...data, action, route_id: routeId}),
  });
}

function applyHsView(result) {
  hsView = result || null;
  showFacts(result?.facts || []);
  byId("story-result").hidden = !result;
  byId("story-original").hidden = !result?.original;
  byId("original").textContent = result?.original || "";
  byId("candidate-option").hidden = !result?.journal || !!result.unavailable;
  byId("candidate").checked = !!result?.journal?.candidate;
  byId("candidate-status").textContent = result?.journal?.candidate ? "训练候选 · 待独立审核" : "";
  byId("hs-approve").hidden = !result || !!result.unavailable;
  byId("hs-revoke-all").hidden = !result?.unavailable || !result.count;
}

async function saveHsChoices(action, source) {
  const approved = Object.fromEntries([...byId("hs-facts").querySelectorAll("input:checked")]
    .map(box => [box.value, box.dataset.digest]));
  const payload = buildHsWritePayload(action, hsView, source, {
    approved, candidate: byId("candidate").checked,
  });
  const result = await hsAction("approve", payload);
  // Never require a second Hindsight call to finish a local withdrawal.
  const facts = hsView.facts.map(f => ({...f, approved: payload.approved[f.id] === f.digest}));
  return {...hsView, ...result, facts};
}

function showFacts(facts) {
  const list = byId("hs-facts");
  list.replaceChildren();
  for (const fact of facts) {
    const item = document.createElement("li");
    const label = document.createElement("label");
    const input = document.createElement("input");
    input.type = "checkbox";
    input.checked = fact.approved;
    input.value = fact.id;
    input.dataset.digest = fact.digest;
    const [main, ...fields] = fact.text.split(/ \| (?=(?:When|Where|Involving|Why|What|Who):)/);
    const content = document.createElement("span");
    content.textContent = main;
    const names = {When: "时间", Where: "地点", Involving: "涉及", Why: "原因", What: "事件", Who: "人物"};
    for (const field of fields) {
      const detail = document.createElement("small");
      detail.textContent = field.replace(/^(\w+):\s*/, (_, key) => names[key] + "  ");
      content.append(detail);
    }
    label.append(input, content);
    item.append(label);
    list.append(item);
  }
}

function listStories(docs) {
  const stories = byId("stories");
  stories.replaceChildren();
  if (!docs.length) stories.textContent = "还没有故事。写下第一段经历，生成的手记就会出现在这里。";
  const names = workspace.storyNames(docs);
  const options = docs.map((doc, i) => {
    const name = names[i];
    const detail = doc.count ? doc.count + " 条可用于对话" : "待确认";
    if (i < 3) {
      const row = document.createElement("button");
      row.type = "button";
      row.className = "line";
      const state = document.createElement("small");
      state.textContent = (doc.candidate ? "训练候选 · " : "") + detail;
      if (doc.count) state.className = "approved";
      const date = document.createElement("span");
      date.textContent = name;
      row.append(date, state);
      row.onclick = () => {
        byId("hs-sources").value = doc.id;
        location.hash = "review";
        hsRun("inspect");
      };
      stories.append(row);
    }
    return new Option(name + " · " + detail, doc.id);
  });
  if (!options.length) options.push(new Option("还没有手记", ""));
  byId("hs-sources").replaceChildren(...options);
}

async function hsRun(action) {
  if (busy || memoryBusy) return;
  const note = byId("hs-note");
  const sources = byId("hs-sources");
  const source = sources.value;
  const text = byId("hs-text").value.trim();
  const question = byId("hs-question").value.trim();
  if (action === "retain" && (!text || !confirm("将这份 " + text.length + " 字符的原文提交给 " +
      hs.retain + " 提取，并保存在本机 Hindsight。确认继续？"))) return;
  if (action === "query" && !question) return;
  if (action === "forget" && (!source || !confirm("确认删除该来源全文和相关事实？此操作无法撤销。"))) return;
  if (action === "revoke-all" && (!hsView?.unavailable ||
      !confirm("确认撤销这份来源的全部对话授权和训练候选资格？原文会保留。"))) return;
  if (action === "approve" && byId("candidate").checked && !byId("hs-facts").querySelector("input:checked")) {
    note.textContent = "训练候选至少需要一条已选记忆。如要撤销全部授权，请同时取消训练候选。";
    return;
  }
  setMemoryBusy(true);
  byId("hs-results").replaceChildren();
  note.classList.remove("issue");
  if (action === "retain") byId("hs-retain").querySelector("span").textContent = "正在生成…";
  note.textContent = action === "retain" ? "Hindsight 正在提取长文本，完成前请勿重复提交…" : "正在处理…";
  try {
    if (action === "query") {
      const result = await hsAction("query", {question});
      note.textContent = result.cards.length ? toolPath(result.trace) : "没有足够的已审核证据";
      for (const card of result.cards) {
        const li = document.createElement("li");
        li.append(card.text, " ", workspace.sourceLink(card.source));
        byId("hs-results").append(li);
      }
      return;
    }
    let result;
    if (action === "retain") {
      result = await hsAction("retain", {text, consent: true, journal: true});
      journal.submitted();
    } else if (action === "approve" || action === "revoke-all") {
      result = await saveHsChoices(action, source);
      clearV8History();
    } else if (action === "forget") {
      await hsAction("forget", buildHsWritePayload("forget", hsView, source));
      clearV8History();
    }
    const docs = (await hsAction("sources")).sources;
    listStories(docs);
    const selected = result?.source || source;
    if (docs.some(d => d.id === selected)) sources.value = selected;
    if (!result && sources.value) result = await hsAction("inspect", {source: sources.value});
    applyHsView(result);
    if (action === "retain" && !byId("record").hidden) location.hash = "review";
    note.textContent = !result ? "尚无记录，先讲一段故事吧。" :
      action === "revoke-all" ? "已撤销该来源的全部授权，原文仍保留。" :
      action === "approve" ? "已保存，" + result.count + " 条可用于对话。" :
      result.unavailable ? "暂时无法读取事实。已授权 " + result.count + " 条，可在本机撤销全部授权或刷新来源。" :
      !result.facts.length ? "没有提取到事实，请检查原文或刷新。" : "";
  } catch (error) {
    note.classList.add("issue");
    if (action !== "query") applyHsView(null);
    note.textContent = error.message.includes("刷新") ? error.message : error.message + "。请先刷新来源。";
  } finally {
    if (action === "retain") byId("hs-retain").querySelector("span").textContent = "生成记忆";
    setMemoryBusy(false);
    workspace.syncSource();
  }
}

for (const action of ["retain", "approve", "forget", "revoke-all", "query", "refresh"]) {
  byId("hs-" + action).onclick = () => hsRun(action);
}
byId("hs-sources").onchange = () => hsRun("inspect");

async function request(url, options) {
  const response = await fetch(url, options);
  const result = await response.json();
  if (!response.ok) throw Error(result.error || "本机服务请求失败");
  return result;
}

function render(pending) {
  const history = byId("history");
  const entries = chats[model.value] || [];
  history.replaceChildren();
  for (const entry of pending ? [...entries, pending] : entries) {
    const article = document.createElement("article");
    article.className = entry.role === "user" ? "mine" : "reply";
    const name = document.createElement("strong");
    name.textContent = entry.role === "user" ? "你" : model.selectedOptions[0].text.split(" · ")[0];
    article.append(name);
    if (entry.settings) {
      const settings = document.createElement("small");
      settings.textContent = entry.settings;
      article.append(settings);
    }
    const text = document.createElement("p");
    text.textContent = entry.content;
    article.append(text);
    if (entry.evidence?.length) article.append(workspace.evidence(entry.evidence));
    history.append(article);
  }
  history.scrollTop = history.scrollHeight;
  byId("reset").disabled = busy || !entries.length;
}

function syncV8Options() {
  const v8 = model.value === "v8";
  byId("thinking-option").hidden = !v8;
  byId("memory-option").hidden = !(memoryEnabled && v8);
  if (!v8 && memoryUse.checked) {
    memoryUse.checked = false;
    if (hs) memoryUse.onchange?.();
  }
}

model.onchange = () => {
  syncV8Options();
  message.value = "";
  progress.textContent = "";
  render();
};

function clearV8History() {
  chats.v8 = [];
  if (model.value === "v8") render();
}

function paintCards(list, cards, editable) {
  list.replaceChildren();
  for (const card of cards || []) {
    const item = document.createElement("li");
    const key = document.createElement("strong");
    key.textContent = [card.event_id, card.key].filter(Boolean).join(" · ");
    const value = document.createElement("p");
    value.textContent = card.value ?? "";
    item.append(key, value);
    if (editable) {
      const edit = document.createElement("button");
      edit.type = "button";
      edit.className = "sub";
      edit.textContent = "编辑";
      edit.disabled = busy;
      edit.onclick = () => {
        if (busy || memoryBusy) return;
        byId("memory-key").value = card.key ?? "";
        byId("memory-value").value = card.value ?? "";
        memoryReplaceId = card.id ?? "";
        editingCard = card;
        byId("memory-privacy").value = card.privacy || "private";
        byId("memory-event").value = card.event_id || "";
        byId("memory-event").readOnly = true;
        byId("memory-date").value = card.occurred_at ?
          new Date((card.occurred_at - 719163) * 86400000).toISOString().slice(0, 10) : "";
        byId("memory-key").readOnly = true;
        byId("memory-cancel").hidden = false;
      };
      const revoke = document.createElement("button");
      revoke.type = "button";
      revoke.className = "sub";
      revoke.textContent = "撤销";
      revoke.disabled = busy;
      revoke.onclick = async () => {
        if (busy || !confirm("撤销后本页 V8 对话将清空，确认撤销？")) return;
        byId("memory-note").textContent = "";
        setMemoryBusy(true);
        try {
          const result = await request("/api/memory", {
            method: "POST",
            headers: {"Content-Type": "application/json"},
            body: JSON.stringify({action: "revoke", id: card.id}),
          });
          paintCards(byId("memory-list"), result.cards, true);
          byId("memory-graph").textContent = result.graph ? "图谱：开" : "图谱：关";
          clearV8History();
          resetEditor();
        } catch (error) {
          byId("memory-note").textContent = error.message;
        } finally {
          if (!busy) setMemoryBusy(false);
        }
      };
      item.append(edit, revoke);
    }
    list.append(item);
  }
}

async function refreshMemory() {
  const result = await request("/api/memory", {
    method: "POST",
    headers: {"Content-Type": "application/json"},
    body: JSON.stringify({action: "list"}),
  });
  paintCards(byId("memory-list"), result.cards, true);
  byId("memory-graph").textContent = result.graph ? "图谱：开" : "图谱：关";
}

function paintPending(claims) {
  pendingClaims = claims || [];
  const list = byId("pending-list");
  list.replaceChildren();
  for (const claim of pendingClaims) {
    const item = document.createElement("li");
    const label = document.createElement("label");
    const box = document.createElement("input");
    box.type = "checkbox";
    box.dataset.id = claim.id ?? "";
    box.dataset.replaces = claim.replaces ?? "";
    box.dataset.conflict = claim.conflict ? "1" : "";
    box.disabled = memoryBusy;
    const kind = claim.conflict ? "冲突" : (claim.replaces || claim.old ? "更新" : "新增");
    const text = document.createElement("span");
    let line = kind + " · " + (claim.key ?? "") + " · " + (claim.value ?? "");
    if (claim.old) line += " · 原 " + claim.old;
    if (claim.quote) line += " · 引文 “" + claim.quote + "”";
    text.textContent = line;
    label.append(box, text);
    item.append(label);
    list.append(item);
  }
}

async function refreshPending() {
  const result = await request("/api/memory", {
    method: "POST",
    headers: {"Content-Type": "application/json"},
    body: JSON.stringify({action: "pending"}),
  });
  paintPending(result.claims);
  if (result.error) byId("pending-note").textContent = result.error;
  else if (result.busy) byId("pending-note").textContent = "整理进行中，请稍后刷新";
  else if (!(result.claims || []).length) byId("pending-note").textContent = "暂无待审候选";
  else byId("pending-note").textContent = "";
}

function selectedDecisions(approve) {
  const decisions = [];
  for (const box of byId("pending-list").querySelectorAll("input[type=checkbox]:checked")) {
    if (approve && box.dataset.conflict) continue;
    decisions.push({id: box.dataset.id, approve, replaces: box.dataset.replaces});
  }
  return decisions;
}

function resetEditor() {
  byId("memory-form").reset();
  memoryReplaceId = "";
  editingCard = null;
  byId("memory-event").readOnly = false;
  byId("memory-key").readOnly = false;
  byId("memory-preview").replaceChildren();
  byId("memory-preview-graph").textContent = "";
  byId("suggestions").replaceChildren();
  byId("report").value = "";
  byId("memory-cancel").hidden = true;
};

byId("memory-cancel").onclick = resetEditor;

byId("extract").onclick = async () => {
  const text = byId("report").value.trim();
  if (busy || memoryBusy || !text) return;
  setMemoryBusy(true);
  byId("memory-note").textContent = "本机正在提取候选…";
  const list = byId("suggestions");
  list.replaceChildren();
  try {
    const result = await request("/api/memory", {
      method: "POST", headers: {"Content-Type": "application/json"},
      body: JSON.stringify({action: agentEnabled ? "propose" : "extract", text}),
    });
    if (agentEnabled) {
      await refreshPending();
      byId("memory-note").textContent = result.claims.length ? "候选已存入待审列表，核对后勾选通过" : "未提取到明确事实";
      return;
    }
    byId("memory-note").textContent = result.claims.length ? "请核对原文后填入并保存" : "未提取到明确事实";
    for (const claim of result.claims) {
      const li = document.createElement("li");
      li.textContent = claim.key + " · " + claim.value + "（原文 “" + claim.quote + "”）";
      const fill = document.createElement("button");
      fill.type = "button";
      fill.className = "sub";
      fill.textContent = "填入";
      fill.onclick = () => {
        if (busy || memoryBusy || memoryReplaceId) return;
        byId("memory-key").value = claim.key;
        byId("memory-value").value = claim.value;
      };
      li.append(fill);
      list.append(li);
    }
  } catch (error) {
    byId("memory-note").textContent = error.message;
  } finally {
    setMemoryBusy(false);
  }
};

byId("memory-form").onsubmit = async (event) => {
  event.preventDefault();
  if (busy || memoryBusy) return;
  const key = byId("memory-key").value.trim();
  const value = byId("memory-value").value.trim();
  const replaces = memoryReplaceId;
  if (!key || !value) return;
  if (replaces && !confirm("修改后本页 V8 对话将清空，确认修改？")) return;
  byId("memory-note").textContent = "";
  setMemoryBusy(true);
  try {
    const result = await request("/api/memory", {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify({action: "save", key, value, replaces,
        event_id: byId("memory-event").value.trim(), entity_id: editingCard?.entity_id || "",
        privacy: byId("memory-privacy").value,
        occurred_at: byId("memory-date").value ? byId("memory-date").valueAsNumber / 86400000 + 719163 : null}),
    });
    paintCards(byId("memory-list"), result.cards, true);
    byId("memory-graph").textContent = result.graph ? "图谱：开" : "图谱：关";
    if (replaces) clearV8History();
    resetEditor();
  } catch (error) {
    byId("memory-note").textContent = error.message;
  } finally {
    if (!busy) setMemoryBusy(false);
  }
};

byId("memory-query").onclick = async () => {
  if (busy || memoryBusy) return;
  const question = byId("memory-question").value.trim();
  if (!question) return;
  byId("memory-preview").replaceChildren();
  byId("memory-preview-graph").textContent = "";
  byId("memory-note").textContent = "正在检索…";
  setMemoryBusy(true);
  try {
    const result = await request("/api/memory", {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify({action: "query", question}),
    });
    paintCards(byId("memory-preview"), result.cards, false);
    byId("memory-note").textContent = result.cards.length ? "" : "没有可确认的记忆";
    byId("memory-preview-graph").textContent = agentEnabled ? toolPath(result.trace) : result.projected ? "已启用图谱检索" : "本次使用本地全文检索";
  } catch (error) {
    byId("memory-note").textContent = error.message;
  } finally {
    if (!busy) setMemoryBusy(false);
  }
};

byId("organize").onclick = async () => {
  if (busy || memoryBusy) return;
  const texts = (chats.v8 || []).filter((entry) => entry.role === "user" && !entry.memory).map((entry) => entry.content).filter(Boolean).slice(-20);
  if (!texts.length) {
    byId("pending-note").textContent = "本页没有可整理的 V8 本人发言";
    return;
  }
  if (!confirm("将提交本页 V8 普通聊天中本人发言最多 20 条。逐字引文将保存在本机。确认整理？")) return;
  byId("pending-note").textContent = "";
  setMemoryBusy(true);
  try {
    await request("/api/memory", {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify({action: "organize", texts}),
    });
    byId("pending-note").textContent = "已提交整理，请稍后刷新待审";
  } catch (error) {
    byId("pending-note").textContent = error.message;
  } finally {
    if (!busy) setMemoryBusy(false);
  }
};

byId("pending-refresh").onclick = async () => {
  if (busy || memoryBusy) return;
  byId("pending-note").textContent = "";
  setMemoryBusy(true);
  try {
    await refreshPending();
  } catch (error) {
    byId("pending-note").textContent = error.message;
  } finally {
    if (!busy) setMemoryBusy(false);
  }
};

async function submitBatch(approve) {
  if (busy || memoryBusy) return;
  const decisions = selectedDecisions(approve);
  if (!decisions.length) {
    byId("pending-note").textContent = approve ? "请勾选可通过的候选；冲突项不能通过" : "请先勾选待审候选";
    return;
  }
  if (!confirm((approve ? "通过" : "拒绝") + "后本页 V8 对话将清空，确认提交所选？")) return;
  byId("pending-note").textContent = "";
  setMemoryBusy(true);
  try {
    const result = await request("/api/memory", {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify({action: "batch", decisions}),
    });
    paintCards(byId("memory-list"), result.cards, true);
    byId("memory-graph").textContent = result.graph ? "图谱：开" : "图谱：关";
    clearV8History();
    resetEditor();
    await refreshPending();
  } catch (error) {
    byId("pending-note").textContent = error.message;
  } finally {
    if (!busy) setMemoryBusy(false);
  }
}

byId("pending-approve").onclick = () => submitBatch(true);
byId("pending-reject").onclick = () => submitBatch(false);

byId("reset").onclick = () => {
  chats[model.value] = [];
  model.onchange();
  message.focus();
};

byId("compose").onsubmit = async (event) => {
  event.preventDefault();
  if (busy || memoryBusy || message.readOnly || !message.value.trim() || !model.value) return;
  const key = model.value;
  const entries = chats[key];
  const turn = {role: "user", content: message.value.trim()};
  const useMemory = key === "v8" && memoryUse.checked;
  let shareConfirmed = false;
  if (useMemory && !hs && byId("share-once").checked && !byId("share-option").hidden) {
    shareConfirmed = confirm("确认仅本轮发送当前问题和可分享的属性、内容及编号至 " +
      byId("rank-host").textContent + "？取消将仅在本机作答。");
  }
  const payload = buildGenerateBody(entries, turn, {
    model: key, memoryUse: useMemory, hindsight: Boolean(hs), routeId, memoryRevision,
    thinking: thinking.checked, protection: protection.checked,
    shareConfirmed,
  });
  byId("share-once").checked = false;
  busy = true;
  byId("send").disabled = model.disabled = message.disabled = thinking.disabled = protection.disabled = true;
  setMemoryBusy(true);
  render(turn);
  progress.textContent = "提交到本机…";
  try {
    const {id} = await request("/api/generate", {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify(payload),
    });
    for (;;) {
      const job = await request("/api/job/" + id);
      if (job.error) throw Error(job.error);
      progress.textContent = job.stage;
      if (!job.running) {
        const answer = job.answers[key];
        if (!answer?.text.trim()) throw Error("模型返回了空消息，请重新发送。");
        const localHs = useMemory && hs;
        const settings = [
          useMemory && job.memory_count != null ? "记忆 " + job.memory_count + " 条" : "",
          useMemory && !localHs && job.memory_trace?.length ? toolPath(job.memory_trace) : "",
          localHs ? "本机检索与回答" : "",
          answer.generation_failed ? "生成未完成" : "",
          answer.evidence_fallback ? "按原记录展示" : "",
          job.thinking ? "Thinking" : "直接回答",
          job.protection ? "复读保护开" : "复读保护关",
          answer.status === "budgeted" ? "思考达到上限" : "",
          answer.retried ? "已重试" : "",
        ].filter(Boolean).join(" · ");
        const stored = useMemory ? {...turn, memory: true} : turn;
        const reply = {role: "assistant", content: answer.text, settings};
        if (useMemory && answer.evidence?.length) reply.evidence = answer.evidence;
        if (useMemory) reply.memory = true;
        entries.push(stored, reply);
        if (job.memory_revision != null) memoryRevision = job.memory_revision;
        message.value = "";
        const turns = job.history_turns ?? (payload.messages.length - 1) / 2;
        progress.textContent = "已完成 · " + job.seconds + " 秒" +
          (useMemory && job.memory_count != null ? " · 记忆 " + job.memory_count + " 条" : "") +
          (answer.retried ? " · 已重新生成" : "") +
          (answer.stop_reason === "repetition" ? " · 已在重复处停止" :
            answer.ended ? "" : " · 回复达到长度上限") +
          (turns ? " · 已使用最近 " + turns + " 轮前文" : "");
        break;
      }
      await new Promise((resolve) => setTimeout(resolve, 400));
    }
  } catch (error) {
    progress.textContent = error.message;
    if (hs && useMemory && error.message.includes("记忆已变化")) {
      progress.textContent += "。点「重新开始对话」后即可重试。";
    }
  } finally {
    busy = false;
    byId("send").disabled = model.disabled = message.disabled = thinking.disabled = protection.disabled = false;
    setMemoryBusy(false);
    render();
    message.focus();
  }
};

message.onkeydown = (event) => {
  if (!event.isComposing && event.key === "Enter" && (event.ctrlKey || event.metaKey)) {
    event.preventDefault();
    byId("compose").requestSubmit();
  }
};

(async () => {
  try {
    const status = await request("/api/status");
    const models = status.models;
    byId("extract-panel").hidden = !status.extract;
    agentEnabled = status.agent === true;
    if (agentEnabled) {
      byId("agent-note").hidden = false;
      byId("extract").textContent = "提取并加入待审";
    }
    memoryEnabled = status.memory === true;
    hs = status.hindsight || null;
    if (hs) {
      memoryRevision = hs.revision ?? null;
      // Keep independent, visible Thinking preferences for ordinary chat and local RAG.
      const modes = {chat: thinking.checked, memory: false};
      const activeMode = () => memoryUse.checked ? "memory" : "chat";
      memoryUse.onchange = () => { thinking.checked = modes[activeMode()]; };
      thinking.onchange = () => { modes[activeMode()] = thinking.checked; };
      byId("hs-model").textContent = hs.retain;
    }
    routeId = status.route_id || "";
    byId("share-option").hidden = !status.destination || !!hs;
    byId("rank-host").textContent = status.destination || "";
    byId("organize").hidden = !status.extract;
    byId("memory").hidden = !memoryEnabled || !!hs;
    for (const option of model.options) option.disabled = !models.includes(option.value);
    model.value = ["v8", "v6", "base", "v7", "v5"].find((key) => models.includes(key)) || "";
    syncV8Options();
    byId("send").disabled = !model.value;
    progress.textContent = model.value ? "本机已连接" : "本地模型尚未就绪";
    if (hs) {
      workspace.start();
      await hsRun("refresh");
    } else if (memoryEnabled) {
      try {
        await refreshMemory();
        await refreshPending();
      } catch (error) {
        byId("memory-note").textContent = error.message;
      }
    }
    if (!hs || !byId("conversation").hidden) message.focus();
  } catch (error) {
    progress.textContent = error.message;
  }
})();
