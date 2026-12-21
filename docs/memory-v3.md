# Memory V3

只在可信单用户环境中使用，SQLite 明文存储。首次打开前请在仓库外备份停止写入的 V2 数据目录。V3 自动增加字段，旧记录默认为 private。降级时用升级前的副本，旧版不能安全写入新库。不要用旧备份重新启用已经撤销的资料。

## V3.0 事件与证据

MemoryManager.propose 默认拒绝未经授权的输入。传入 authorized=True 表示允许在本机持久化候选及逐字引文。调用 pending(scope) 可跨重启继续审核。review 通过时原子写入卡片和引文，拒绝时删除待审项。quote(card_id, scope) 是可信所有者的历史证据接口。revoke(source) 撤销同来源卡片、待审项和引文，不保证物理擦除。上层负责生成唯一来源编号。

同一主体和范围内，event_id、entity_id 与属性名共同决定可更正的记录。两次露营用两个 event_id，同一次更正需指定该事件内的旧卡。occurred_at 是实际发生日，recorded 是记录日，均用整数日。工作台使用 Python date.toordinal()。跨事件比较需要可靠日期。

隐私等级为 private、shareable、public。默认仅本人在本机读取，字段本身不授权任何模型外发。旧工作台的提取按钮仍仅供预览，手动保存形成新来源。候选审核和自动整理将在后续工作台中使用独立入口。

## V3.1 个人 CLI

与工作台共用 Workspace。命令只适合有权读取全部个人记忆的本机所有者。不要把直接访问数据库、终端或命令输出的权限交给未授权的外部推理进程。只读命令不更改记忆内容，初次打开会初始化或迁移库。先安装 [工作台依赖](memory-v2.md)。

```powershell
$dir = "$HOME/Mini-Me-Local/personal"
python -B -m mini_me.memory.cli --memory-dir $dir list
python -B -m mini_me.memory.cli --memory-dir $dir query "在青石湖带什么装备"
python -B -m mini_me.memory.cli --memory-dir $dir timeline --key 城市
python -B -m mini_me.memory.cli --memory-dir $dir conflicts
python -B -m mini_me.memory.cli --memory-dir $dir propose --from-file "$HOME/statement.txt" --extract-model MODEL --confirm
python -B -m mini_me.memory.cli --memory-dir $dir pending
python -B -m mini_me.memory.cli --memory-dir $dir review ID --approve --confirm
python -B -m mini_me.memory.cli --memory-dir $dir revoke SOURCE --confirm
```

query 可加 --day 整数日，timeline 汇总每日生效过且未撤销的记录。propose 仅接受授权的一行本人自述并使用本地提取服务。更新时传 --replaces 旧卡编号，拒绝用 --reject。输出 JSON，失败退出码非零。原合成沙盒入口保持不变。

## V3.2 口语查询

本人工作台支持省略主语、地点和活动的组合，例如“上次去湖边露营要带啥”。默认先在本机根据可见属性和完整地名解析。工作台可加 --rewrite-model MODEL，使用可信本机 127.0.0.1:11434/v1 的聊天模型提取不确定的属性。仅发送当前问题，不发送卡片或聊天历史。提示只能选择已经存在的属性，无法切换主体或权限。超时或非法输出时保留规则结果，证据不足则不作答。中文指代并非总能识别，请核对证据。

运行 python -B -m mini_me.memory.spoken_benchmark 可查看合成口语集的正确率、漏召回和误召回。这是开发集，不能代替独立语料验证。

## V3.3 批量整理

配置 --extract-model 后，点击「整理本页 V8 发言」并确认，仅提交当前标签最近 20 条普通 V8 本人发言。可在「刷新待审」查看进度。不会自动采集聊天或将助手输出、记忆轮纳入整理。每条为独立来源，当前仅支持单行且不超过 1500 字符。中途出错保留已提交的候选。

审核列表展示原文、旧值与候选值。勾选后选择通过或拒绝。一次最多 100 项，同一属性的多个更新请只选一个。旧卡已变化、候选被撤销或范围不匹配时整批回滚。原文锚只能证明文字出现过，不能判断反话和转述。没有明确新值的改口仍需主动澄清。

## V3.4 时间与关系

在工作台里，同一活动的多条记录使用相同事件编号和发生日，属性名仍用“露营/地点”“露营/装备”。例如为五月和六月的活动分别填写 trip1、trip2。可查询“第一次露营带啥”“上次露营去哪”“对比露营/装备”（最近两次）。不同事件号独立更正。未给出时间限定的多次事件、日期不明或并列时请进一步确认。仅比较当前仍有可见证据的事件，不推断已经撤销的经历。

开启 --graph 后，Graphiti 边记录事件、实体与发生日。LadybugDB 在同一事件和实体内跳转。时间排序仍由本地可见证据决定，图中缺少所选边会放弃该结果。只支持结构化的相邻关系和上述事件问法，没有开放任意 Cypher 或自主代理循环。

## V3.5 证据排序与 V8 表达

默认关闭。可信本机模型可使用 --rank-model MODEL，默认地址为 127.0.0.1:11434/v1/chat/completions。自选外部服务时再传 --rank-url https://example.org/v1/chat/completions，并按需在进程环境提供 MINI_ME_MEMORY_API_KEY。不要将密钥写入仓库。请先确认服务的保留策略和实际数据去向，本机模型也须由使用者核实不会转发。

只有在本人 V8 记忆轮勾选并确认本轮目的地后才允许外发。服务重启后，旧页面必须刷新并重新确认。问题本身也会发送，请自行检查其中的私密信息。候选里有任一 private 卡则整轮留在本机。仅发送本轮问题及最多 12 条可见卡的编号、属性和值。服务只可重排已有编号，不可改写事实、删卡、控制权限或读取聊天历史。排序服务不可用时沿用本地结果。对比查询始终沿用时间顺序。V8 在本机使用最多 3 卡和原有窗口、数字校验表达。未开启自动训练、任意命令执行或外部模型自动写库。

直接使用 GraphitiIndex 或 MemoryManager 的开发者仍需自行控制底层客户端和权限。路由策略覆盖这里的工作台推理出口，不是操作系统级隔离。CLI 输出仅供可信所有者读取。
