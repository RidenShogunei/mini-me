# Memory V3

只在可信单用户环境中使用，SQLite 明文存储。首次打开前请在仓库外备份停止写入的 V2 数据目录。V3 自动增加字段，旧记录默认为 private。降级时用升级前的副本，旧版不能安全写入新库。不要用旧备份重新启用已经撤销的资料。

## V3.0 事件与证据

MemoryManager.propose 默认拒绝未经授权的输入。传入 authorized=True 表示允许在本机持久化候选及逐字引文。调用 pending(scope) 可跨重启继续审核。review 通过时原子写入卡片和引文，拒绝时删除待审项。quote(card_id, scope) 是可信所有者的历史证据接口。revoke(source) 撤销同来源卡片、待审项和引文，不保证物理擦除。上层负责生成唯一来源编号。

同一主体和范围内，event_id、entity_id 与属性名共同决定可更正的记录。两次露营用两个 event_id，同一次更正需指定该事件内的旧卡。occurred_at 是实际发生日，recorded 是记录日，均用整数日。工作台使用 Python date.toordinal()。跨事件比较需要可靠日期。

隐私等级为 private、shareable、public。默认仅本人在本机读取，字段本身不授权任何模型外发。旧工作台的提取按钮仍仅供预览，手动保存形成新来源。候选审核和自动整理将在后续工作台中使用独立入口。
