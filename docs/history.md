# 本地历史对话的批量筛选

ChatGPT 和 Codex 会话快照按来源单独导入。继续使用[本地语义管线](weclone.md)的脱敏、离线推理、按输入摘要缓存和本人原话检查。上文取自助手，针对用户发言区分交办、求知、引文和主动判断。这里不调用微信气泡合并或私聊配对，也不会启动训练。

## 运行

在已有的 WeClone 环境中使用 spaCy 3.8.21 和 zh_core_web_sm 3.8.0 做人名识别。`--python` 指向装有 PyTorch 和 Transformers 的离线 GPU 推理环境。模型使用本机的 Qwen2.5-3B-Instruct。

```powershell
python -B -X utf8 -m mini_me.semantic.history_run ../private/history ../private/round-001 --source chatgpt --python $gpuPython --model $model
```

Codex 使用 `--source codex` 和独立的输出目录。重试时使用相同来源、同一输出目录与相同模型。已完成的快照不会覆盖。来源变化时需使用新输出目录。原始会话、脱敏内容、评分、日志都保存在仓库外。

## 输入约定

接口调用方负责分页和限流重试，只传入取得授权的可见回合。不要把目录标题、工具消息、当前 AI 的答复或未来回复当作本人输入。文件名按顺序为 `chatgpt-001.jsonl` 或 `codex-001.jsonl` 等。若已经有原始导出文件，可参考[原始导入说明](cleaning.md)。

每段对话先写一条会话头，再按时间由早到晚逐轮写入记录。以下均为虚构示例。

```jsonl
{"head":true,"src":"chatgpt","id":"a","turns":2,"pages":1,"archived":false,"done":true}
{"src":"chatgpt","id":"a","ord":0,"tid":"t1","prior":"","first":true,"excerpt":false,"extra":0,"cut":false,"posts":[{"id":"p1","text":"把两次结果放在一起看。"}]}
{"src":"chatgpt","id":"a","ord":1,"tid":"t2","prior":"第二次的平均分更高。","first":false,"excerpt":false,"extra":0,"cut":false,"posts":[{"id":"p2","text":"两次题目一样吗？难度不同的话不能直接比平均分。"}]}
```

- `prior` 是紧邻的上一轮已完成回复。首条发言和工作中的补充单独标注，缺失上文不回填。上文有节选时设 `excerpt`，附件数用 `extra`，正文疑似截断时设 `cut`。
- 按来源、回合及消息标识去掉分支副本。不同回合可能重用消息编号。完全相同的文字也可能在不同时间独立发送，同时报告优先候选的不同文本数。
- 剔除界面与自动回复，敏感值单独隔离。联系方式、路径和人名等按位置替换。自动识别可能误删技术术语，也可能漏掉身份信息。脱敏快照仍属个人数据。
- 上下文分类使用上一轮回复的首尾节选，另外两次只看本人文字。长文按 960 字窗口重叠 96 字处理。所有消息都进入三次判定，跨窗口的信号不能相互拼接。

## 结果

`prepared/report.json` 统计导入和隔离。每条送筛发言在 `results/assessment.jsonl` 占一行，`results/report.json` 给出计数、来源摘要和模型摘要。三次检查使用同一个模型，结果可能相关，选项分数不能当作真实准确率。

| 去向 | 含义 |
| --- | --- |
| supported | 对话作用、原话依据和本人主张三项都支持 |
| candidate | 对话作用和其中一项本人检查支持 |
| check_source | 本来可能入选，但有嵌入材料、截断、长文、上文原文重合或引文等标记 |
| disagreement | 存在判断信号，证据不足以入选 |
| other | 未识别出以上信号 |

候选总数是前两项之和。所有结果保留 `training_approved=false`。有完整上文、未发现工具标记或未命中逐字重合，也无法排除用户受前文启发。报告用于定位本人表达过的标准、取舍或疑问，不能据此补写隐含动机或直接作为训练清单。
