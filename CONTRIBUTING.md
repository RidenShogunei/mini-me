# Mini-Me 开发流程

一项可验收的行为改动对应一个短期分支和一个 PR。主线 `main` 保持可运行、可回退。首版交付顺序见 [管线设计](docs/pipeline.md)。

## 第一次使用当前克隆

读过 [.githooks/pre-commit](.githooks/pre-commit) 后，在仓库根目录运行 `git config --show-origin --get core.hooksPath`。没有输出时再检查 `.git/hooks`。确认没有自定义路径和其他有效钩子后，用以下命令对当前克隆启用检查。

```sh
git config --local core.hooksPath .githooks
git hook run pre-commit
```

若已有自定义钩子，保留原配置，单独执行 `git -c core.hooksPath=.githooks hook run pre-commit`。新克隆需要单独启用。仅当本项目新增了这项配置时，可用 `git config --local --unset core.hooksPath` 恢复原状。

## 从需求到分支

1. 在任务说明或已有 Issue 写清要解决的问题、预期行为、非目标、验证方法和回退办法。小改动可以写在 PR 里，不另建计划文件。
2. 运行 `git status --short --branch --untracked-files=all` 和 `git log -1 --oneline`。区分本次改动和已有工作。已有同一任务分支时直接继续，不为每个步骤重复开分支。
3. 新任务从最新主线创建分支。例如首个数据清洗功能可按下列方式开始。

```sh
git fetch origin
git switch --no-track -c feat/clean-dialogues origin/main
```

离线开发先记录本地基线，发布前再核对远端。分支采用 `类型/简短英文主题`。新功能用 `feat`，修复用 `fix`，重构用 `refactor`，测试、文档和工具分别用 `test`、`docs`、`chore`。

## 开发与提交

- 先写能说明完成条件的例子。改业务逻辑时同步提交相应测试。先跑受影响模块，再跑跨模块检查。只改文档也要校验链接、命令与实际文件。
- 一个提交解决一个完整问题。示例为 `feat(clean): 保留连续气泡并隔离发言人不明的消息`。将无关的全局格式化、目录搬迁和依赖升级拆开。
- 逐路径或分块暂存。以下命令展示一次文档更新的检查顺序。提交正文需要时写原因、兼容性和验证结果。

```sh
git diff
git add -- README.md
git diff --cached --stat
git diff --cached
git hook run pre-commit
git commit -m "docs: 更新首版管线说明"
git status --short --branch
```

提交钩子按本次暂存的 [忽略规则](.gitignore) 检查索引中的文件路径，包括强行暂存的文件，并检查差异中的空白错误。它还检查索引中的 Python 语法、完全相同的源文件和 Ruff 的 F 类问题。本地 Python 环境缺少 Ruff 时会提示降级。检查程序无法识别普通文档里的真实聊天、密钥或全部重复业务逻辑，需要审阅差异。误暂存时用 `git restore --staged -- <路径>` 保留工作区文件。

## 每次交付前的清理

每次更新按 [Mini-Me 版本清理技能](.agents/skills/mini-me-release-cleanup/SKILL.md) 执行。使用独立的开发环境安装 [检查依赖](requirements/quality.txt)，无需修改推理或训练环境。完整检查还需要 Node.js。首次安装依赖后，每次运行后两条命令即可检查暂存快照。清理后再跑下方清单及回归测试。

```sh
python -m pip install -r requirements/quality.txt
git hook run pre-commit
python -B .agents/skills/mini-me-release-cleanup/scripts/check.py
```

脚本用临时目录检查索引内的源码，不执行模型业务，不删除或改写工作区文件。Python 语法、Ruff F 类错误、JavaScript 语法和 Pylint 发现的循环导入会阻止完整检查通过。相同文件、相似代码、未用私有成员和复杂分支只列为复核项。跨层耦合与失效配置仍需结合调用链判断。临时目录随检查结束清理。

| 范围 | 必须核对的内容 |
| --- | --- |
| 代码 | 查调用点和导出接口。移除这次改动留下的死分支、重复实现、无用导入、调试打印与注释掉的旧代码。动态入口和公共接口先验证再移除。 |
| 依赖与配置 | 同步清理失效参数、脚本入口、依赖声明和锁文件条目。需要兼容旧版本时写明迁移方式与移除条件。 |
| 文件 | 查看未跟踪文件及本次生成的忽略项。删除自己创建且确认可再生的临时产物。保留用户草稿、原始输入、审核记录和仍需回退的模型。 |
| 测试与文档 | 更新受影响的测试、示例、运行命令和数据格式说明。不要留下 `old`、`final2` 或复制整棵目录的版本备份，历史交给 Git。 |
| 最后复核 | 清理后重跑相关测试，检查完整分支差异和工作区。交付说明写明清了什么、有何保留及原因。 |

```sh
git status --short --untracked-files=all --ignored=matching
git diff --stat origin/main...HEAD
git diff --check origin/main...HEAD
git diff origin/main...HEAD
```

上面的分支比较只覆盖已提交内容，未提交部分还要看 `git diff` 和 `git diff --cached`。禁止为追求空状态批量执行 `git clean -fdx`、`git reset --hard` 或覆盖他人的修改。

## 评审与合并

1. 准备发布分支时重新核对 `origin/main`。主线有变化时先在任务分支解决冲突，重跑检查。共享分支不改写已发布的历史。
2. 按 [PR 模板](.github/pull_request_template.md) 提交变更说明，列出验证证据、清理结果和回退路径。任何真实数据验证仅报告脱敏汇总。
3. [仓库检查](.github/workflows/repository.yml) 在发往主线的 PR、主线推送和 `v*` 版本标签推送时运行完整静态检查和合成测试，也支持手动运行。CI 只执行确定性的检查与测试。技能中需判断的项目由交付者复核并在 PR 中说明。检查失败先修复，未运行的验证要显式说明。
4. 审查通过后默认用 squash 合并。核对主线结果并用 `git pull --ff-only` 同步本地主线。确认内容已合入、没有独有工作后再清理对应任务分支。Git 拒绝安全删除时先查差异。

## 版本与回退

- 软件发布使用 `v主版本.次版本.修订号`。开发期从 `v0.1.0` 起，兼容修复升修订号，新功能升次版本。1.0 前的破坏性变动也升次版本并明确迁移步骤，稳定版的破坏性变动升主版本。
- 只在验证通过的主线提交上创建带说明的发布标签。发布说明按新增、修复、移除、迁移和已知限制列出实际变化。标签一旦发布不再移动。
- 代码版本、数据格式版本、数据快照和适配器版本分别记录。仓库外的运行清单关联这些版本与 Git 提交。切换代码不会自动切换数据和模型。
- 已合并的缺陷从当前主线开修复分支，优先用 `git revert <合并后的提交>` 生成可审查的反向提交。数据格式或模型不兼容时，先核对旧快照是否仍获准使用，再恢复相匹配的版本并重跑验收。
