# 本地 SFT 管线

[样本构造入口](../mini_me/sft/samples.py)消费微信语义筛选结果和 ChatGPT 原话清洗快照。外部数据均为本地明文，包括 token 序列。原文、审阅清单、样本、测试答案及权重都留在仓库外。

## 样本构造

用 Python 3.11 以上版本在项目根目录运行。路径为示例。可以只传一种数据源。先查清洗文件的摘要、可审核数量和暂缓原因。此命令不导出样本。

```powershell
$inputs = @('--wechat','../private/weclone-run','--chatgpt','../private/clean')
python -B -X utf8 -m mini_me.sft audit @inputs
```

- 微信只读取 `results/assessment.jsonl` 中原生评分通过、两轮一致的日常表达和判断候选。连接词、评分和后续证据都不会成为训练目标。只取当前问答，前几轮没有随本轮自动获得使用许可。
- ChatGPT 只取 `review.jsonl` 中源自真实会话的本人回复，不重复导入旧版混合清单里的微信。按时间映射到对话角色，AI 发言在 user 位置，本人的历史发言在 assistant 位置，只有最后的本人回复是监督目标。
- 没有明确批准的记录不会进入构造。清洗分数、分类和优先级只用于辅助审核。汇总 `approved=0` 表示只查了上游候选，没有加载审核清单。表述相同的复述、空回答、可疑凭据和模板控制标记在本阶段单列。

单独保存审核清单，`sources` 必须逐项匹配 audit 返回的摘要。下例使用合成编号。每项批准涵盖这条输入的完整上下文、发言归属、隐私风险和输出内容。同一事件的跨来源片段及其改写使用同一个匿名 `group`。没有记录、`pending`、`rejected` 和 `revoked` 均不入选。变更审核决定后重建快照。

```json
{
  "schema": "mini-me.review.v1",
  "sources": {"wechat": "<微信文件摘要>", "chatgpt": "<ChatGPT 文件摘要>"},
  "decisions": [
    {"ref": "wechat:1", "status": "approved", "group": "event-a"},
    {"ref": "chatgpt:demo", "status": "approved", "group": "event-a"},
    {"ref": "wechat:2", "status": "revoked"}
  ]
}
```

```powershell
python -B -X utf8 -m mini_me.sft build @inputs --review ../private/review.json --out ../private/samples-001
```

原始事件、审核事件组、共用消息编号或相同标准化题干形成关联组。先合并关联，再删除完全重复的问答。按组使用固定种子分配，约八成训练、一成验证、一成测试。至少需要三个独立组。比例按组计算，样本数会有偏差。上游未提供完整时间戳，当前支持事件隔离，不能据此声称已通过未来时间段盲测。审核未关联、文字也不相同的跨来源同一事件可能漏检。不同快照要重新核对留出组。

`train.jsonl`、`validation.jsonl` 和 `test.jsonl` 使用 [TRL 对话式 prompt/completion 格式](https://huggingface.co/docs/trl/en/sft_trainer)。每条 completion 只有一个本人回复，连续气泡用换行保留。`index.jsonl` 单独保存来源、组别和摘要，`manifest.json` 记录构造版本、输入和产物校验值。输出目录必须是仓库外的新路径，失败不覆盖已有快照。
