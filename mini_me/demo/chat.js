"use strict";
const byId = (id) => document.getElementById(id);
const model = byId("model");
const message = byId("message");
const progress = byId("progress");
const names = {base: "Qwen3-4B", v5: "Mini-Me V5", v6: "Mini-Me V6", v7: "Mini-Me V7"};
const chats = {base: [], v5: [], v6: [], v7: []};
let busy = false;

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
    name.textContent = entry.role === "user" ? "你" : names[model.value];
    const text = document.createElement("p");
    text.textContent = entry.content;
    article.append(name, text);
    history.append(article);
  }
  history.scrollTop = history.scrollHeight;
  byId("reset").disabled = busy || !entries.length;
}

model.onchange = () => {
  message.value = "";
  progress.textContent = "";
  render();
};

byId("reset").onclick = () => {
  chats[model.value] = [];
  model.onchange();
  message.focus();
};

byId("compose").onsubmit = async (event) => {
  event.preventDefault();
  if (busy || !message.value.trim() || !model.value) return;
  const key = model.value;
  const entries = chats[key];
  const turn = {role: "user", content: message.value.trim()};
  const messages = [...entries.slice(-14), turn];
  busy = true;
  byId("send").disabled = model.disabled = message.disabled = true;
  render(turn);
  progress.textContent = "提交到本机…";
  try {
    const {id} = await request("/api/generate", {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify({models: [key], messages, mode: "chat"}),
    });
    for (;;) {
      const job = await request("/api/job/" + id);
      if (job.error) throw Error(job.error);
      progress.textContent = job.stage;
      if (!job.running) {
        const answer = job.answers[key];
        if (!answer?.text.trim()) throw Error("模型返回了空消息，请重新发送。");
        entries.push(turn, {role: "assistant", content: answer.text});
        message.value = "";
        progress.textContent = "已完成 · " + job.seconds + " 秒" +
          (answer.retried ? " · 已重新生成" : "") +
          (answer.stop_reason === "repetition" ? " · 已在重复处停止" :
            answer.ended ? "" : " · 回复达到长度上限") +
          (entries.length > 16 ? " · 已使用最近 7 轮前文" : "");
        break;
      }
      await new Promise((resolve) => setTimeout(resolve, 400));
    }
  } catch (error) {
    progress.textContent = error.message;
  } finally {
    busy = false;
    byId("send").disabled = model.disabled = message.disabled = false;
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
    const {models} = await request("/api/status");
    for (const option of model.options) option.disabled = !models.includes(option.value);
    model.value = models.includes("v6") ? "v6" : ([...model.options].find((option) => !option.disabled)?.value || "");
    byId("send").disabled = !model.value;
    progress.textContent = model.value ? "本机已连接" : "本地模型尚未就绪";
    message.focus();
  } catch (error) {
    progress.textContent = error.message;
  }
})();
