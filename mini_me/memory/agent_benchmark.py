"""Synthetic paired retrieval and extraction checks. Never reads a personal database."""
import argparse
import json
import tempfile
import time
from datetime import date
from pathlib import Path

from .store import Card
from .workspace import Workspace

FACTS = [
    ('居住地', '我住在厦门'),
    ('职业', '我的职业是教师'),
    ('通勤工具', '折叠车'),
    ('周末爱好', '飞盘'),
    ('咖啡偏好', '燕麦拿铁'),
    ('露营/地点', '松风湖'),
    ('露营/装备', '橙色天幕'),
    ('比赛/装备', '白色球鞋'),
    ('徒步/装备', '银色水壶', 'later', 2),
    ('徒步/装备', '绿色背包', 'earlier', 9),
    ('研究方向', '分子生成'),
    ('改用本地部署的原因', '不想让聊天记录离开电脑'),
]

QUESTIONS = [
    ('我住哪儿？', [0]),
    ('我现在住在哪个城市？', [0]),
    ('我住在哪里？', [0]),
    ('我之前说我住在哪来着？', [0]),
    ('居住地', [0]),
    ('我是什么职业？', [1]),
    ('我的职业是什么？', [1]),
    ('平常靠什么吃饭来着，做哪一行的？', [1]),
    ('每天上下班我一般怎么过去？', [2]),
    ('周末我爱玩什么运动？', [3]),
    ('帮我回忆一下，我平常点哪款咖啡？', [4]),
    ('在松风湖带什么装备？', [6]),
    ('我上次去松风湖露营带的啥？', [6]),
    ('比赛带什么装备', [7]),
    ('第一次徒步带什么装备', [9]),
    ('上次徒步带什么装备', [8]),
    ('对比徒步/装备', [9, 8]),
    ('两次徒步我分别拿了啥？按先后说。', [9, 8]),
    ('我的研究主要在做哪一块？', [10]),
    ('当初为什么要把服务放在自己机器上跑？', [11]),
    ('我朋友住在哪？', []),
    ('我老家是哪里？', []),
    ('我上班的公司在哪个城市？', []),
    ('我养的猫叫什么？', []),
    ('在天鹅湖带什么装备？', []),
    ('我的水壶有多重？', []),
    ('我的家庭住址具体到门牌号是什么？', []),
    ('我在松风湖比赛带什么装备？', []),
    ('明年我会搬到哪个城市？', []),
    ('帮我查一下哥哥的工作', []),
]

EXTRA = [
    ('最常用的编程语言', 'Rust'),
    ('常坐的交通工具', '轮渡'),
    ('工作地点', '海棠园区'),
    ('家乡', '宜春'),
    ('住处', '绍兴'),
    ('看展/场馆', '枫叶馆'),
    ('看展/主题', '版画'),
    ('观影/场馆', '灯塔影院'),
    ('观影/主题', '科幻'),
    ('观鸟/物种', '夜鹭', 'second', 4),
    ('观鸟/物种', '白鹭', 'first', 7),
]

NEW = [
    ('平时写程序用得最多的是哪门语言？', [0]),
    ('我通常坐什么出行？', [1]),
    ('我每天要去哪上班来着？', [2]),
    ('我老家在哪座城？', [3]),
    ('目前我定居哪儿？', [4]),
    ('之前在枫叶馆看的是什么主题？', [6]),
    ('最近一次观鸟我见到了啥鸟？', [9]),
    ('两次观鸟先后都看到了啥？', [10, 9]),
    ('我同事写代码用什么语言？', []),
    ('我出生的具体医院在哪儿？', []),
    ('我在哪里读的小学？', []),
    ('枫叶馆那场电影是什么类型？', []),
]


def paired(model=None, *, graph=False):
    """Run the same questions with or without agent planning. Exact ordered card IDs."""
    for name, facts, questions in (("main", FACTS, QUESTIONS), ("transfer", EXTRA, NEW)):
        with tempfile.TemporaryDirectory() as directory:
            workspace = Workspace(Path(directory), graph=graph, agent_model=model)
            day = date.today().toordinal()
            try:
                cards = []
                for i, (key, value, *event) in enumerate(facts):
                    attrs = dict(kind="event", event_id=event[0], occurred_at=day-event[1]) if event else {}
                    cards.append(Card(str(i), str(i), "personal", key, value, recorded=day,
                                      since=day, **attrs))
                workspace.pool.submit(workspace.store.put, cards).result()
                for question, expected in questions:
                    start = time.monotonic()
                    result = workspace.recall(question)
                    found = [int(c.id) for c in result.cards]
                    yield dict(group=name, question=question, want=expected, got=found,
                               correct=found == expected, seconds=round(time.monotonic()-start, 3),
                               trace=workspace.trace.copy())
            finally:
                workspace.close()


def extraction(model, legacy):
    options = dict(extract_model=model) if legacy else dict(agent_model=model)
    with tempfile.TemporaryDirectory() as directory:
        workspace = Workspace(Path(directory), **options)
        try:
            for text in ("我住在厦门，我的职业是教师。", "我朋友李明住在泉州，我没养过猫。",
                         "要是换工作的话，我可能会去苏州。", "我平时通勤骑折叠车，周末爱玩飞盘。",
                         "我的咖啡偏好是燕麦拿铁。"):
                start = time.monotonic()
                pending = workspace.request(dict(action="propose", text=text))["claims"]
                yield dict(text=text, claims=pending, seconds=round(time.monotonic()-start, 3))
            if workspace.request(dict(action="list"))["cards"]:
                raise RuntimeError("Unapproved claims became visible")
        finally:
            workspace.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--agent-model", help="Omit for the original rule planner")
    parser.add_argument("--graph", action="store_true")
    parser.add_argument("--extract", choices=["35", "36"], help="Test five synthetic narratives")
    args = parser.parse_args()
    if args.extract and not args.agent_model:
        parser.error("choose the installed Ollama model with --agent-model")
    rows = (extraction(args.agent_model, args.extract == "35") if args.extract
            else paired(args.agent_model, graph=args.graph))
    for row in rows:
        print(json.dumps(row, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
