"""Fictional scenarios. Gold IDs are only for oracle construction and grading."""

from dataclasses import dataclass

from .store import Card


@dataclass(frozen=True)
class Case:
    group: str
    question: str
    need: tuple = ()
    day: int = 30
    conflict: bool = False


def scenarios():
    cards, cases = [], []

    def add(key, value, **attrs):
        rid = f"e{len(cards):03}"
        cards.append(Card(rid, rid, "sandbox", key, value, **attrs))
        return rid

    for i, (key, mine, other, q) in enumerate([
        ("咖啡豆产地", "云南", "巴西", "你最近喝的咖啡豆是哪儿产的？"),
        ("快递柜位置", "东门", "西门", "阿禾一般去哪边的快递柜取件？"),
        ("吉他颜色", "墨绿", "银白", "你的吉他是什么颜色？"),
        ("常坐公交", "82路", "27路", "阿禾常坐哪趟公交？"),
        ("跑团名称", "夜航", "晚星", "你跑步参加的那个团叫什么？"),
        ("相机品牌", "富士", "松下", "阿禾用哪一家的相机？"),
        ("鹦鹉名字", "米粒", "椰子", "你家会学人说话的鸟叫啥？"),
        ("球衣号码", "16号", "39号", "阿禾的球衣背后印着几号？"),
        ("乐队分工", "鼓手", "贝斯手", "你在乐队里负责什么？"),
        ("便当口味", "咖喱", "黑椒", "阿禾喜欢吃什么味的便当？"),
        ("通勤交通工具", "轮渡", "地铁", "你平时靠什么去上班？"),
        ("最爱秋季水果", "柿子", "梨", "阿禾秋天最喜欢吃哪种水果？"),
    ]):
        ids = add(key, mine), add(key, other, subject="阿禾")
        cases.append(Case("归属", q, (ids[i % 2],)))

    for subject, k1, v1, k2, v2, q in [
        ("露营", "营地", "青石湖", "装备", "天幕", "你露营去哪，带哪件装备？"),
        ("乐展", "地点", "鲸馆", "日期", "18日", "你几号去哪个馆看乐器展？"),
        ("比赛", "项目", "跳远", "队名", "红枫", "你代表哪一队参加什么比赛？"),
        ("搬家", "新住址", "云溪苑", "搬运方式", "货车", "你换住处搬到哪儿，怎么运东西？"),
        ("摄影课", "老师", "林老师", "主题", "夜景", "你的摄影课跟谁学，主要拍什么？"),
        ("志愿活动", "岗位", "引导员", "场地", "科技馆", "你去哪里做志愿者，负责什么？"),
        ("送礼", "收礼人", "表哥", "礼物", "棋盘", "你送礼买了什么，给谁的？"),
        ("徒步", "起点", "北桥", "终点", "松林", "你徒步那条线从哪走到哪？"),
        ("烘焙", "成品", "蛋挞", "馅料", "紫薯", "你烤了什么点心，里头包的啥？"),
        ("演出", "座位", "五排", "剧名", "春潮", "你看哪部剧，坐在第几排？"),
        ("读书会", "书名", "雪国", "主持人", "小满", "你读书会聊哪本书，谁主持？"),
        ("郊游", "目的地", "竹海", "集合点", "南站", "你们郊游在哪碰头，之后去哪？"),
    ]:
        first = add(subject + k1, v1, kind="event")
        second = add(subject + k2, v2, kind="event", since=8, recorded=8)
        cases.append(Case("跨会话", q, (first, second)))

    for i, (key, old, new) in enumerate([
        ("办公楼层", "四层", "八层"), ("自习地点", "东楼", "北楼"),
        ("午餐套餐", "鱼排饭", "鸡肉卷"), ("轮值岗位", "检票", "导览"),
        ("夜跑路线", "河堤", "操场"), ("排练教室", "琴房", "舞蹈室"),
        ("临时工位", "A13", "B18"), ("健身计划", "游泳", "攀岩"),
        ("租用车辆", "面包车", "皮卡"), ("午休地点", "小院", "茶室"),
        ("晨练项目", "太极", "跳绳"), ("借用设备", "投影仪", "音箱"),
    ]):
        past = add(key, old, until=15, kind="state")
        now = add(key, new, since=15, recorded=15, kind="state")
        day, target = (10, past) if i % 2 else (30, now)
        cases.append(Case("时间", f"第{day}天你的{key}是什么？", (target,), day))

    for key, old, new, why in [
        ("出行方案", "飞机", "高铁", "机场太远"),
        ("备份方式", "网盘", "硬盘", "断网也能读"),
        ("会议形式", "线下", "视频", "有人在外地"),
        ("早餐选择", "牛奶", "豆浆", "不耐受乳糖"),
        ("桌面配色", "白色", "深灰", "白色反光"),
        ("编程语言", "Java", "Python", "现成脚本多"),
        ("租房偏好", "高层", "低层", "怕停电"),
        ("生日安排", "聚餐", "野餐", "想晒太阳"),
        ("买书偏好", "纸书", "电子书", "搬家方便"),
        ("剪辑工具", "甲软件", "乙软件", "导出更快"),
        ("周末运动", "足球", "羽毛球", "凑不齐人"),
        ("通话方式", "语音", "文字", "环境太吵"),
    ]:
        prior = add(key, old, kind="decision")
        now = add(key, new, reason=why, replaces=prior, since=9, recorded=9, kind="decision")
        add(key, old, since=24, recorded=24, kind="decision", status="tentative")
        cases.append(Case("改判", f"你在{key}上后来改成什么了？为什么？", (now,)))

    for i, (key, value) in enumerate([
        ("宠物兔名字", "麻球"), ("驾校名称", "紫云"), ("常用耳机", "蓝鲸"),
        ("值班地点", "中庭"), ("临时门牌号", "302"), ("借用单车颜色", "黄色"),
        ("下次旅行目的地", "福州"), ("预约餐厅", "望江楼"), ("收藏画作", "山谷"),
        ("研究所职务", ""), ("毕业学校", ""), ("面试公司", ""),
    ]):
        if i < 3:
            add(key, value, subject="阿禾")
        elif i < 6:
            add(key, value, until=20)
        elif i < 9:
            add(key, value)
            add(key, ("苏州", "江畔居", "海岸")[i - 6])
        cases.append(Case("缺证", f"你现在的{key}是什么？", conflict=6 <= i < 9))
    return cards, cases


def development():
    for key, x, y, q in [
        ("本次出差地点", "泉州", "嘉兴", "你这次出差定下来去哪座城市了？"),
        ("正在看的小说", "白鹿原", "围城", "你现在在看哪本小说呀？"),
        ("最近报名的兴趣班", "陶艺", "击剑", "你最近报了什么兴趣班？"),
        ("主力笔记软件", "Obsidian", "Notion", "你现在做笔记主要用哪个软件？"),
        ("明天碰头的地点", "南门书店", "北门花店", "明天说好在哪儿碰面来着？"),
        ("现在养的猫的名字", "年糕", "芋圆", "你现在养的猫叫什么名字来着？"),
    ]:
        def card(id_, val, **kw):
            return Card(id_, id_, "sandbox", key, val, **kw)

        a = card("a", x)
        yield [], Case("空库", q)
        yield [a], Case("本人", q, ("a",))
        yield [card("b", y, subject="阿禾")], Case("他人", q)
        yield [card("b", y, until=5)], Case("过期", q)
        yield [a, card("b", y)], Case("冲突", q, conflict=True)
        yield [a, card("b", y, replaces="a", since=5, recorded=5)], Case("更新", q, ("b",))
