"use strict";
const el = (id) => document.getElementById(id);
let examples = [],
  busy = false;
const request = async (path, options) => {
  const res = await fetch(path, options),
    data = await res.json();
  if (!res.ok) throw Error(data.error || "本地服务请求失败");
  return data;
};
function turn(left = "", right = "") {
  const row = document.createElement("div");
  row.className = "turn";
  for (const [caption, value] of [
    ["对方当时说", left],
    ["我当时回", right],
  ]) {
    const label = document.createElement("label"),
      box = document.createElement("textarea");
    label.textContent = caption;
    box.rows = 2;
    box.value = value;
    label.append(box);
    row.append(label);
  }
  const remove = document.createElement("button");
  remove.textContent = "移除这轮";
  remove.className = "remove";
  remove.onclick = () => {
    row.remove();
    count();
  };
  row.append(remove);
  el("turns").append(row);
  count();
}
function count() {
  const n = el("turns").children.length;
  el("count").textContent = n + " 轮";
  el("add").disabled = n >= 7;
}
function answer(id, text) {
  el(id).textContent = text;
}
function clearAnswers() {
  el("trace").hidden = true;
  for (const id of ["v5", "v6"]) answer(id, "等待生成");
}
function loadExample() {
  clearAnswers();
  el("turns").replaceChildren();
  count();
  const item = examples[Number(el("sample").value)];
  el("condition-box").hidden = el("sample").value === "" || !item || item.messages.length <= 1;
  if (el("sample").value === "" || !item) {
    el("prompt").value = "";
    answer("gold", "选择测试样本后显示");
    el("mode").textContent = "自定义对话";
    return;
  }
  const single = el("condition").value === "single" && !el("condition-box").hidden;
  const messages = single ? item.messages.slice(-1) : item.messages;
  for (let i = 0; i < messages.length - 1; i += 2)
    turn(messages[i].content, messages[i + 1].content);
  el("prompt").value = messages.at(-1).content;
  el("past").open = messages.length > 1;
  answer("v5", single ? item.single_v5 : item.v5);
  answer("v6", single ? item.single_v6 : item.v6);
  answer("gold", item.reference);
  el("mode").textContent = "已保存的同题评测回答 · 可按原输入重新生成";
  el("progress").textContent = "样本已载入";
}
function edit() {
  el("sample").value = "";
  el("condition-box").hidden = true;
  answer("gold", "选择测试样本后显示");
  clearAnswers();
  el("mode").textContent = "自定义对话";
  el("progress").textContent = "";
}
el("add").onclick = () => {
  edit();
  turn();
};
el("turns").addEventListener("click", (e) => {
  if (e.target.classList.contains("remove")) edit();
});
el("turns").addEventListener("input", edit);
el("prompt").addEventListener("input", edit);
el("sample").onchange = () => {
  el("condition").value = "multi";
  loadExample();
};
el("condition").onchange = loadExample;
el("run").onclick = async () => {
  if (busy) return;
  const messages = [];
  for (const row of el("turns").children) {
    const boxes = row.querySelectorAll("textarea");
    messages.push(
      { role: "user", content: boxes[0].value },
      { role: "assistant", content: boxes[1].value },
    );
  }
  messages.push({ role: "user", content: el("prompt").value });
  if (messages.some((m) => !m.content.trim())) {
    el("progress").textContent = "请填完整每条消息";
    return;
  }
  const models = el("model").value === "both" ? ["v5", "v6"] : [el("model").value];
  busy = true;
  document.querySelectorAll("button,select,textarea").forEach((x) => (x.disabled = true));
  clearAnswers();
  for (const id of ["v5", "v6"]) if (!models.includes(id)) answer(id, "本次未选择");
  el("mode").textContent = "本次实时生成 · 贪心解码";
  el("progress").textContent = "提交到本机…";
  try {
    const { id } = await request("/api/generate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ models, messages, mode: "evaluation" }),
    });
    for (;;) {
      const job = await request("/api/job/" + id);
      el("progress").textContent = [
        job.stage,
        job.tokens ? job.tokens + " 个输入 token" : "",
        job.running ? "" : job.seconds + " 秒",
      ]
        .filter(Boolean)
        .join(" · ");
      for (const [name, out] of Object.entries(job.answers))
        answer(name, out.text + (out.ended ? "" : "\n〔达到长度上限〕"));
      el("trace").hidden = false;
      el("steps").replaceChildren(
        ...job.events.map((event) => {
          const item = document.createElement("li");
          item.textContent = event.elapsed.toFixed(1) + " 秒 · " + event.stage;
          return item;
        }),
      );
      if (job.error) throw Error(job.error);
      if (!job.running) break;
      await new Promise((resolve) => setTimeout(resolve, 600));
    }
  } catch (e) {
    el("progress").textContent = e.message;
  } finally {
    busy = false;
    document.querySelectorAll("button,select,textarea").forEach((x) => (x.disabled = false));
    count();
  }
};
(async () => {
  try {
    const status = await request("/api/status");
    if (!status.chat) {
      const chatUrl = new URL("/chat", location.href);
      chatUrl.port = String(Number(location.port) + 1);
      el("chat-link").href = chatUrl.href;
    }
    examples = await request("/api/examples");
    for (const [i, item] of examples.entries()) {
      el("sample").add(new Option(item.title, String(i)));
    }
    for (const opt of el("model").options) {
      opt.disabled =
        opt.value === "both" ? !["v5", "v6"].every((m) => status.models.includes(m)) : !status.models.includes(opt.value);
    }
    if (el("model").selectedOptions[0].disabled) el("model").value = status.models.find((m) => ["v5", "v6"].includes(m)) || "";
    if (examples.length) {
      el("sample").value = "0";
      loadExample();
      el("past").open = false;
    }
    el("progress").textContent =
      "本机已连接 · " + status.models.map((x) => x.toUpperCase()).join(" / ");
    el("run").disabled = !el("model").value;
  } catch (e) {
    el("progress").textContent = e.message;
    el("run").disabled = true;
  }
})();
