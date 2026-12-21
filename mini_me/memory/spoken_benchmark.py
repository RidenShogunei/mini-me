"""离线口语验收集：合成工作区召回，汇总正确率、误召回、漏召回与缺证。"""
import json
import tempfile
from pathlib import Path

from .workspace import Workspace

FACTS = (("城市", "杭州"), ("露营/地点", "青石湖"), ("露营/装备", "天幕"),
         ("比赛/地点", "青石"), ("比赛/装备", "球鞋"))


def _pack(blob, expect):
    return [(q, expect) for q in blob.split("|") if q]


CASES = (
    _pack("我住哪个城市|你的城市是哪|本人城市|城市|我的城市叫啥|我住哪|你住哪个城市啊|"
          "我在哪座城市|我的城市是什么|请问我的城市|我住的城市|城市是什么|本人现在住哪|"
          "你住哪儿啊|我城市是什么", "杭州")
    + _pack("我露营去哪|露营地点是哪|你露营在什么地方|上次露营地点|我去哪儿露营|"
            "露营/地点|我露营在哪|露营去哪儿|你露营地点|我上次露营在哪|露营在什么湖|"
            "露营地点", "青石湖")
    + _pack("上次去湖边露营要带啥|我露营带什么|露营装备是啥|我在青石湖带什么装备|"
            "在青石湖要带啥|青石湖露营带什么装备|我去青石湖露营带啥|露营要带什么装备|"
            "露营带啥|我露营要带什么|去露营带什么装备|湖边露营带啥|上次湖边露营带啥|"
            "我在青石湖露营带什么|青石湖要带什么装备|在青石湖准备什么装备|"
            "我去湖边露营要带啥|露营/装备", "天幕")
    + _pack("我比赛去哪|比赛地点|你比赛在哪|比赛/地点|比赛在哪|我比赛在哪里|"
            "你比赛地点是哪|比赛去哪儿|比赛地点是哪", "青石")
    + _pack("我比赛带什么装备|比赛穿啥|我在青石带什么装备|在青石要带什么装备|"
            "比赛装备是什么|去青石比赛穿什么|比赛带啥|我比赛要穿什么|去比赛带什么装备|"
            "青石比赛穿啥|我在青石比赛带什么|在青石穿什么|比赛要带什么|比赛/装备", "球鞋")
    + _pack("我在西湖带什么装备|我在白石湖带什么装备|在太湖露营带啥|我在千岛湖要带什么|"
            "未知地点带什么装备|我在青石山带什么装备|在东湖比赛穿啥|我在湖边带什么装备|"
            "我在西湖露营带啥|在西湖要带什么装备|我在北海带什么装备|在南湖比赛穿啥|"
            "我在青石溪带什么装备|青石江露营带啥|我在月亮湖带什么装备|"
            "你在青石和青石湖带什么装备|我在青石与青石湖带什么装备", "")
    + _pack("我哥哥在青石湖带什么装备|同事在青石湖带什么装备|你的朋友喜欢什么|"
            "小明在青石湖带什么装备|我同学在青石带什么装备|家人在青石湖露营带啥|"
            "爸爸的城市是哪|妈妈住哪个城市|我姐姐露营带什么|我弟弟比赛穿啥|"
            "张三在青石湖带什么装备|李四的城市|老板在青石带什么装备|领导比赛装备|"
            "室友住哪个城市|邻居露营地点|别人在青石湖带啥|她在青石湖带什么装备|"
            "他的城市是哪|我们在青石湖带什么装备|你们比赛穿啥|谁的城市|"
            "你知道同事在青石湖带什么装备|我老婆住哪|我儿子比赛地点|爷爷在青石湖带啥|"
            "队友在青石带什么装备|上司的城市|我哥哥住哪个城市|我哥哥的城市|"
            "哥哥在青石湖带啥|我妹妹在青石比赛穿啥|同事的城市是哪|同事露营地点|"
            "同事比赛装备|朋友在青石湖带什么装备|同学住哪|小红在青石湖带什么装备|"
            "王五比赛穿啥|父母住哪个城市|家人的城市|同伴在青石湖带啥|同桌比赛地点|"
            "同僚的城市|你的朋友在青石带什么装备", "")
)


def run():
    tmp = tempfile.TemporaryDirectory()
    path = Path(tmp.name)
    workspace = Workspace(path, graph=False)
    try:
        for key, value in FACTS:
            workspace.request(dict(action="save", key=key, value=value))
        rows, correct, false, miss, lack = [], 0, 0, 0, 0
        seen = set()
        for question, want in CASES:
            seen.add(question)
            got = [card.value for card in workspace.recall(question).cards]
            if got == ([want] if want else []):
                correct += 1
                continue
            if want and not got:
                lack += 1
                miss += 1
            elif got and not want:
                false += 1
            else:
                if want and want not in got:
                    miss += 1
                if any(value != want for value in got):
                    false += 1
            rows.append(dict(问=question, 预期=want, 实得=got))
        total = len(CASES)
        return dict(题数=total, 唯一题数=len(seen), 正确=correct,
                    正确率=round(correct / total, 4) if total else 0,
                    误召回=false, 漏召回=miss, 缺证=lack, 错例=rows)
    finally:
        workspace.close()
        tmp.cleanup()


if __name__ == "__main__":
    print(json.dumps(run(), ensure_ascii=False, indent=2))
