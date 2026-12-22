"use strict";

const journal = (() => {
  let text, button, draftKey, active, saved = "";
  const status = (note, chat = false) => byId(chat ? "progress" : "voice-status").textContent = note;
  const speech = (op, data = {}) => request("/api/speech", {
    method: "POST", headers: {"Content-Type": "application/json"},
    body: JSON.stringify({op, ...data, route_id: routeId}), signal: AbortSignal.timeout(30000),
  });

  function sync() {
    const locked = !!active || memoryBusy;
    text.readOnly = !!active && !active.chat;
    message.readOnly = !!active?.chat;
    model.disabled = busy || message.readOnly;
    byId("send").disabled = busy || message.readOnly || !model.value;
    const voice = byId("voice-message");
    voice.disabled = memoryBusy || (!!active && (!active.chat || !active.node || active.stopping));
    voice.classList.toggle("live", message.readOnly);
    voice.title = message.readOnly ? "结束录音" : "语音输入";
    voice.setAttribute("aria-label", voice.title);
    byId("hs-retain").disabled = locked || !text.value.trim() || text.value.length > text.maxLength;
    byId("draft").disabled = locked || saved === text.value;
    byId("draft").querySelector("span").textContent = !text.value && saved ? "删除草稿" :
      saved && saved === text.value ? "已存本机" : "保存草稿";
    byId("length").textContent = text.value.length.toLocaleString() + " / 100,000";
    button.disabled = memoryBusy || (!!active && (active.chat || !active.node || active.stopping));
    button.querySelector("span").textContent = active && !active.chat ? (active.stopping ? "收尾中" :
      active.node ? "结束录音" : "准备中") : text.value.trim() ? "继续录音" : "开始录音";
    button.classList.toggle("live", !!active?.node && !active.chat);
  }

  const peaks = [4, 8, 12, 8, 3, 6, 15, 23, 16, 9, 12, 7, 3, 5, 9, 14, 6, 3, 5, 9];
  const levels = Array(64).fill(0);

  function meter(level) {
    const ctx = byId("level").getContext("2d");
    const {width, height} = ctx.canvas;
    const live = level !== undefined;
    if (live) {
      levels.shift();
      levels.push(Math.min(35, Math.sqrt(level) * 54));
    } else levels.fill(0);
    ctx.clearRect(0, 0, width, height);
    ctx.fillStyle = live ? "#bd4b26" : "#8b8074";
    levels.forEach((value, i) => {
      const half = 2 + (live ? value : peaks[i % peaks.length] * Math.sin(Math.PI * i / levels.length));
      ctx.beginPath();
      ctx.roundRect(i * 10 + 3, height / 2 - half, 4, half * 2, 2);
      ctx.fill();
    });
  }

  function preview(run) {
    if (run.chat || !window.MediaRecorder) return;
    const audio = document.createElement("audio");
    audio.controls = true;
    const recorder = new MediaRecorder(run.stream);
    recorder.ondataavailable = event => {
      if (!event.data.size || !audio.isConnected) return;
      audio.src = URL.createObjectURL(event.data);
      byId("clips").hidden = false;
    };
    recorder.start();
    byId("playback").append(audio);
    run.recorder = recorder;
  }

  function release(run) {
    if (run.recorder?.state === "recording") run.recorder.stop();
    clearInterval(run.timer);
    clearTimeout(run.flushTimer);
    for (const track of run.stream?.getTracks() || []) track.stop();
    if (run.context && run.context.state !== "closed") run.context.close();
  }

  function end(run, error) {
    if (active !== run) return;
    active = null;
    release(run);
    if (error && run.session) speech("cancel", {session: run.session}).catch(() => {});
    const done = run.chat ? "已停录，校对后可以发送。" : "已停录，校对后可以继续说或生成记忆。";
    status(error || (run.target.value === run.original ? "没有听清，请靠近麦克风再试。" : done), run.chat);
    meter();
    sync();
  }

  function enqueue(run, samples) {
    if (active !== run) return;
    if (++run.waiting > 35) return end(run, "转写速度跟不上录音，已停止。请核对末尾内容。");
    if (samples) meter(samples.reduce((max, v) => Math.max(max, Math.abs(v)), 0) / 32768);
    run.queue = run.queue.then(async () => {
      if (active !== run) return;
      const chunk = {session: run.session, seq: run.seq++};
      if (samples) chunk.pcm = btoa(String.fromCharCode(...new Uint8Array(samples.buffer)));
      const result = await speech(samples ? "audio" : "finish", chunk);
      if (active !== run) return;
      run.waiting--;
      if (result.final) run.fixed += result.final + "\n";
      const segment = (run.fixed + result.partial).trimEnd();
      const text = run.target;
      text.value = run.original + (run.original && segment ? "\n" : "") + segment;
      text.scrollTop = text.scrollHeight;
      if (text.maxLength > 0 && text.value.length >= text.maxLength) return end(run, "已达到长度上限，请分段保存。");
      if (!samples) end(run);
      else sync();
    }).catch(error => end(run, error.message + "，已保留已显示的文字，请核对末尾。"));
  }

  function stop() {
    const run = active;
    if (!run || run.stopping) return;
    run.stopping = true;
    sync();
    if (!run.node) return;
    run.node.port.postMessage("flush");
    run.flushTimer = setTimeout(() => end(run, "音频已中断，请核对最后一句。"), 2500);
  }

  async function record(chat) {
    if (active) return stop();
    const target = chat ? message : text;
    const run = active = {target, chat, original: target.value, fixed: "", waiting: 0, seq: 0, queue: Promise.resolve()};
    sync();
    status("正在准备本机转写，首次加载需要几秒钟…", chat);
    try {
      if (!navigator.mediaDevices?.getUserMedia || !window.AudioWorkletNode)
        throw Error("请用 Edge 或 Chrome 打开本机工作台录音。");
      run.context = new AudioContext({sampleRate: 16000});
      await run.context.resume();
      await run.context.audioWorklet.addModule("/capture.js");
      await speech("prepare");
      if (run.stopping) return end(run, "已取消录音");
      run.stream = await navigator.mediaDevices.getUserMedia({audio: {channelCount: 1}});
      if (run.stopping) return end(run, "已取消录音");
      run.session = (await speech("start")).session;
      if (run.stopping) return end(run, "已取消录音");
      // Optional playback must not prevent dictation on browsers without a supported codec.
      try { preview(run); } catch { run.recorder = null; }
      run.node = new AudioWorkletNode(run.context, "journal-capture");
      run.node.port.onmessage = ({data}) => {
        if (data === null) release(run);
        enqueue(run, data);
      };
      run.stream.getAudioTracks()[0].onended = stop;
      run.context.createMediaStreamSource(run.stream).connect(run.node);
      run.node.connect(run.context.destination);
      run.start = Date.now();
      byId("duration").textContent = "00:00";
      run.timer = setInterval(() => {
        const seconds = Math.floor((Date.now() - run.start) / 1000);
        byId("duration").textContent = [Math.floor(seconds / 60), seconds % 60]
          .map(n => String(n).padStart(2, "0")).join(":");
      }, 500);
      status(chat ? "正在听，再点麦克风结束录音。" : "正在听，文字会实时出现在下方…", chat);
      sync();
    } catch (error) {
      end(run, ({NotAllowedError: "麦克风权限被拒绝，请在浏览器里允许后重试。",
        NotFoundError: "找不到麦克风，请连接后重试。", NotReadableError: "无法读取麦克风，请检查设备是否被占用。"
      })[error.name] || error.message);
    }
  }

  function save() {
    try {
      if (text.value) localStorage.setItem(draftKey, text.value);
      else localStorage.removeItem(draftKey);
      saved = text.value;
      status(saved ? "草稿只保存在这个浏览器中，提交成功后自动清除。" : "草稿已清除");
    } catch {
      status("浏览器无法读写草稿，请先复制文字。");
    }
    sync();
  }

  function start() {
    text = byId("hs-text");
    button = byId("dictate");
    draftKey = "mini-me.draft." + hs.bank;
    try {
      saved = text.value = localStorage.getItem(draftKey) || "";
      if (saved) status("已恢复本机草稿，可以继续讲。");
    } catch { status("浏览器无法访问本机草稿"); }
    const today = new Date();
    byId("today").textContent = today.toLocaleDateString("zh-CN",
      {year: "numeric", month: "long", day: "numeric"}) + "  ·  " + today.toLocaleDateString("zh-CN", {weekday: "long"});
    byId("see-memory").href = "#facts?bank=" + encodeURIComponent(hs.bank);
    byId("draft").onclick = save;
    button.onclick = () => record(false);
    byId("voice-message").hidden = false;
    byId("voice-message").onclick = () => record(true);
    text.oninput = sync;
    window.addEventListener("beforeunload", e => {
      if (active || text.value !== saved) { e.preventDefault(); e.returnValue = true; }
    });
    meter();
    sync();
  }

  function submitted() {
    text.value = "";
    if (saved) save();
    for (const audio of byId("playback").children) {
      audio.pause();
      URL.revokeObjectURL(audio.src);
    }
    byId("playback").replaceChildren();
    byId("clips").hidden = true;
    byId("duration").textContent = "00:00";
    status("本机实时转写，音频不上传");
    sync();
  }
  function leave(page) {
    if (active && page !== (active.chat ? "chat" : "record")) stop();
  }

  return {start, sync, leave, submitted};
})();
