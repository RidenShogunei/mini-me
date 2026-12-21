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
const toolLabels = {
  resolve: "目录复查", search: "搜索", related: "关联", timeline: "时间线", finish: "选取", abstain: "缺证", conflict: "冲突",
  first: "最早", last: "最近", compare: "对比", unclear: "待确认", unrelated: "无关", focus: "核对",
};
const toolPath = (trace) => (trace || []).map(name => toolLabels[name] || name).join(" → ");
let routeId = "";
let memoryReplaceId = "";
let editingCard = null;
let memoryBusy = false;
let pendingClaims = [];

const memoryFields = ["memory-privacy", "share-once", "memory-event", "memory-date", "extract", "report", "memory-key", "memory-value", "memory-save", "memory-cancel", "memory-question", "memory-query", "memory-use", "organize", "pending-refresh", "pending-approve", "pending-reject"];

function setMemoryBusy(disabled) {
  memoryBusy = disabled;
  for (const id of memoryFields) byId(id).disabled = disabled;
  for (const button of byId("memory-list").querySelectorAll("button")) button.disabled = disabled;
  for (const box of byId("pending-list").querySelectorAll("input")) box.disabled = disabled;
}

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
    history.append(article);
  }
  history.scrollTop = history.scrollHeight;
  byId("reset").disabled = busy || !entries.length;
}

function syncV8Options() {
  const v8 = model.value === "v8";
  byId("thinking-option").hidden = !v8;
  byId("memory-option").hidden = !(memoryEnabled && v8);
  if (!v8) memoryUse.checked = false;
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
  if (busy || memoryBusy || !message.value.trim() || !model.value) return;
  const key = model.value;
  const entries = chats[key];
  const turn = {role: "user", content: message.value.trim()};
  const useMemory = key === "v8" && memoryUse.checked;
  const prior = entries.filter((entry) => !entry.memory);
  const messages = (useMemory ? [turn] : [...prior.slice(-14), turn]).map(({role, content}) => ({role, content}));
  const options = {thinking: key === "v8" && thinking.checked, protection: protection.checked};
  if (useMemory) {
    options.memory = true;
    if (byId("share-once").checked && !byId("share-option").hidden) {
      options.route_id = routeId;
      options.share_memory = confirm("确认仅本轮发送当前问题和可分享的属性、内容及编号至 " +
        byId("rank-host").textContent + "？取消将仅在本机作答。");
    }
  }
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
      body: JSON.stringify({models: [key], messages, mode: "chat", ...options}),
    });
    for (;;) {
      const job = await request("/api/job/" + id);
      if (job.error) throw Error(job.error);
      progress.textContent = job.stage;
      if (!job.running) {
        const answer = job.answers[key];
        if (!answer?.text.trim()) throw Error("模型返回了空消息，请重新发送。");
        const settings = [
          useMemory ? "记忆 " + job.memory_count + " 条" : "",
          toolPath(job.memory_trace),
          answer.generation_failed ? "生成未完成" : "",
          answer.evidence_fallback ? "按原记录展示" : "",
          job.thinking ? "Thinking" : "直接回答",
          job.protection ? "复读保护开" : "复读保护关",
          answer.status === "budgeted" ? "思考达到上限" : "",
          answer.retried ? "已重试" : "",
        ].filter(Boolean).join(" · ");
        const stored = useMemory ? {...turn, memory: true} : turn;
        const reply = {role: "assistant", content: answer.text, settings};
        if (useMemory) reply.memory = true;
        entries.push(stored, reply);
        message.value = "";
        const kept = entries.filter((entry) => !entry.memory).length;
        progress.textContent = "已完成 · " + job.seconds + " 秒" +
          (useMemory && job.memory_count != null ? " · 记忆 " + job.memory_count + " 条" : "") +
          (answer.retried ? " · 已重新生成" : "") +
          (answer.stop_reason === "repetition" ? " · 已在重复处停止" :
            answer.ended ? "" : " · 回复达到长度上限") +
          (!useMemory && kept > 16 ? " · 已使用最近 7 轮前文" : "");
        break;
      }
      await new Promise((resolve) => setTimeout(resolve, 400));
    }
  } catch (error) {
    progress.textContent = error.message;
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
    routeId = status.route_id || "";
    byId("share-option").hidden = !status.destination;
    byId("rank-host").textContent = status.destination || "";
    byId("organize").hidden = !status.extract;
    byId("memory").hidden = !memoryEnabled;
    for (const option of model.options) option.disabled = !models.includes(option.value);
    model.value = ["v8", "v6", "base", "v7", "v5"].find((key) => models.includes(key)) || "";
    syncV8Options();
    byId("send").disabled = !model.value;
    progress.textContent = model.value ? "本机已连接" : "本地模型尚未就绪";
    if (memoryEnabled) {
      try {
        await refreshMemory();
        await refreshPending();
      } catch (error) {
        byId("memory-note").textContent = error.message;
      }
    }
    message.focus();
  } catch (error) {
    progress.textContent = error.message;
  }
})();
