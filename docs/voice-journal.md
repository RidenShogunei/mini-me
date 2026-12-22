# 每日记录

启动 [V4 工作台](memory-v40.md)，在本机 Edge 或 Chrome 打开 [每日记录](http://127.0.0.1:8804/chat#record)。首次使用需允许麦克风。说话时可以看转写，结束后可改字、补录或用支持 MediaRecorder 的浏览器回听。离开录音页自动停录。音频只在当前页临时保留，提交成功或刷新后清除。每个库可在当前浏览器保存一份文字草稿，保存会替换旧稿，清空文本后可删除。共用电脑应注意浏览器存储的隐私。

点右上角的「专注书写」可收起导航和最近的故事。再次点击或按 Esc 返回，未提交的文字仍保留在编辑区。手机底部可直接切换每日记录、故事手记、和我对话及我的记忆，其余入口在左上角菜单中。

点「生成记忆」并确认，配置的提取模型会收到全文，可能产生费用。Hindsight 持有原文和提取出的记忆。在「故事手记」核对后勾选并保存，只有通过审核的事实才可用于 V8 检索。可取消选择或删除来源。普通「和我对话」的麦克风只填写消息，手动发送，不自动写入记忆。

Hindsight 暂时不可用时，已打开的手记仍可取消部分事实或单独取消训练候选并保存。要撤销全部授权，请同时取消所有事实和训练候选。若重新加载后无法读取事实，可点「撤销全部授权」并确认，原文仍保留。新增授权需等服务恢复并重新核对内容。

## 配置本机转写

在运行工作台的 Python 环境安装 [requirements/voice.txt](../requirements/voice.txt)。从 [sherpa-onnx 模型发布页](https://github.com/k2-fsa/sherpa-onnx/releases/tag/asr-models) 下载 `sherpa-onnx-x-asr-160ms-streaming-zipformer-transducer-zh-en-punct-int8-2026-06-05.tar.bz2`，解压到工作台 `--root` 的同级目录 `memory-v4`，保留压缩包内的模型目录及 tokens.txt、encoder.int8.onnx、decoder.onnx、joiner.int8.onnx。模型在首次点击时加载，用 CPU 推理。更换模型需核对 [speech.py](../mini_me/demo/speech.py) 中的文件名和解码器接口。缺少语音依赖时仍可输入文字。

## 训练数据

「加入训练候选」默认关闭。勾选后保存意味着整篇校对过的原文都进入待审范围，包括未勾选事实涉及的原文。合成的记忆摘要不会变成监督目标。取消授权或删除来源后下次读取会排除该记录。已有样本快照与模型需另行追踪。

在仓库根目录保持本机 Hindsight 在线，运行下列命令检查候选。

```powershell
python -B -m mini_me.sft audit --journal ../Mini-Me-Local/memory-v4/approvals/mini-me-personal.json
```

[现有样本流程](sft.md) 的 audit、measure、build 和 preflight 都接受 --journal。审核引用为 `journal:库名:来源编号`，来源编号可在原文链接中查看。按本地记录日期构造当日提问并合并同日事件，多日或跨来源的同一经历需在独立审核清单中归为同组。原文校验失败时停止，命中隐私或控制标记筛查时排除。至少三个独立事件组才能切分。工作台不启动训练。
