"""Small synthetic exercises with explicit premises. Never attribute these to the owner."""

from itertools import islice


def _reasoning(i):
    # Short, checkable solution steps. Balance successful and failed constraints.
    a, b, c = 11 + i, 4 + i % 5, 2 + i % 3
    need = a * b + i % b
    boxes = (need + b - 1) // b
    yield (f"要寄{need}本书，每箱最多装{b}本，最少拿几个箱子？",
           f"{need}÷{b}，有余数要再用一箱。" if need % b else f"{need}正好能分成{a}组，每组{b}本。",
           f"拿{boxes}个。")
    yield (f"我每天看{a}页书。", "看了多少天？", f"连续看了{b}天，还剩{c}页。这本书共几页？",
           f"已看{a}×{b}页，加上剩下的{c}页。", f"一共{a*b+c}页。")
    yield (f"单价{a}元，买两件。", f"原价一共{2*a}元。", f"刚看到第二件减{b}元，付50元找多少？",
           f"两件实付{2*a-b}元，从50元里扣掉。", f"找{50-2*a+b}元。")
    yield (f"从第{b}页到第{a}页，两端都印，双面打印至少用几张纸？",
           f"共{a-b+1}页，按两页一张向上取整。", f"{(a-b+2)//2}张。")
    yield (f"一列有{a}人，我从前往后排第{b}。我身后还有多少人？",
           f"前{b}个人包含我自己。", f"后面还有{a-b}个人。")
    yield (f"有{a}名选手，每两个人只赛一场，总共几场？",
           f"每人打{a-1}场，按人数相乘每场会算两次。", f"共{a*(a-1)//2}场。")
    yield (f"正方形场地边长{a}米，围一圈要多长？", f"{4*a}米。",
           f"还得留{b}米入口，实际需要多少米围栏？",
           f"周长{4*a}米，减去入口宽度。", f"需要{4*a-b}米。")
    yield (f"地铁每{b}分钟一班，首班8点整。我8点{a}分到，正点到也能上，还等多久？",
           f"下一班在8点{a+(-a)%b}分，减去到达时间。",
           f"等{(-a)%b}分钟。" if a % b else "正好赶上，不用等。")
    start = 40 + i
    end = start + 2*b + 9
    yield (f"14:{start}开会，先讲{2*b}分钟，讨论9分钟。几点结束？",
           f"共{2*b+9}分钟，加在开始时间上。", f"{14+end//60}:{end%60:02d}结束。")
    yield (f"两次测量平均是{a}，第一次是{b}，第二次是多少？",
           f"两次合计{2*a}，去掉第一次的{b}。", f"第二次是{2*a-b}。")
    yield (f"队里有{a}个人喝茶，{b}个人喝咖啡，{c}个人两样都喝。至少喝一种的有多少人？",
           f"两组相加时有{c}人算了两次。", f"有{a+b-c}人。")
    yield (f"每隔{b}米种一棵树，长{a*b}米的直路两头都种，要多少棵？",
           f"分成{a}段，端点比段数多一个。", f"{a+1}棵。")
    yield (f"把列表 [{a}, {b}, {a}, {c}] 按首次出现的顺序去重，结果是什么？",
           f"第二个{a}重复了。" + (f"{c}也已出现。" if c == b else ""),
           str(list(dict.fromkeys([a, b, a, c]))))
    yield (f"Python 的 range({b}, {a}, {c}) 最后一个数是多少？",
           f"从{b}开始每次加{c}，不能取到{a}。", f"最后是{range(b,a,c)[-1]}。")
    yield (f"按循环顺序红、蓝、绿、白排灯，从第1盏红灯开始，第{a}盏什么颜色？",
           f"每4盏重复一次，对应周期里的第{(a-1)%4+1}盏。", "红蓝绿白"[(a-1)%4]+"色。")
    yield (f"抽屉里有{b}种颜色的袜子，每种{a}只。闭眼最少拿几只一定有同色的一双？",
           f"最坏先拿到{b}只不同色的，再拿一只就会重复。", f"至少{b+1}只。")
    place = ("书店", "礼堂", "码头", "画室", "校门", "花店", "车站", "剧院", "展厅", "广场", "桥头")[i]
    yield (f"我从{place}向东走了{a}米。", "然后呢？", f"再向西走了{b}米，现在相对起点在哪？",
           "两个方向相反，向东走得更远。", f"在{place}以东{a-b}米。")
    yield (f"{place}到家通常要{a}分钟。", "你打算提前多久走？",
           f"提前{a+(-1)**i*c}分钟出发，按通常用时能准时到吗？",
           f"出发到约定时间有{a+(-1)**i*c}分钟，路上需要{a}分钟。",
           f"能，提前{c}分钟到。" if i%2 == 0 else f"来不及，会晚{c}分钟。")
    yield (f"上午9点在{place}碰头。我说我提前{b}分钟到，朋友比我晚{c}分钟到。朋友几点到？",
           f"我到的时间是8:{60-b}，再加{c}分钟。", f"朋友{8+(60-b+c)//60}:{(60-b+c)%60:02d}到。")
    name = ("阿林", "小安", "阿杰", "小齐", "小梁", "阿成", "小卫", "小满", "小童", "阿卓", "小陶")[i]
    yield (f"{name}比小禾高，小禾比阿云高。三人中谁最矮？",
           f"{name}和小禾都比阿云高。", f"阿云最矮，最高的是{name}。")
    yield (f"{name}和小苗一人去{place}，一人去公园。小苗没去公园。谁去了公园？",
           f"小苗只能去{place}。", f"{name}去了公园。")
    yield (f"{name}说每个队员都能游泳。", "有核实过吗？",
           f"查了，{a}个队员里有{b}人不会。他说得对吗？",
           f"只要有一个反例就不成立，这里有{b}个。", f"不对，有{b}名队员不会。")
    yield (f"参加活动必须提前登记。", "有登记记录吗？", f"{name}已经登记了，能据此断定他参加了吗？",
           "登记是必要条件，登记后仍可能缺席。", f"不能，还得确认{name}有没有到场。")


def _updates(i):
    # Multi-turn corrections, exceptions, unresolved conflicts and missing evidence.
    name = ("小池", "小白", "小闻", "小路", "小郁", "小于", "小蒋", "小雷", "小方")[i]
    item = ("吉他", "相机", "水壶", "雨伞", "背包", "小提琴", "手表", "头盔", "画板")[i]
    color = ("红", "蓝", "青", "绿", "紫", "橙", "白", "黄", "黑")[i]
    a, b = 8+i, 10+i
    day = ("周一", "周二", "周三", "周四", "周五", "周六", "周日", "下周一", "下周二")[i]
    yield (f"{name}带了个{color}色的{item}来。", "看到了。", f"你自己的{item}是什么颜色？",
           f"只知道{name}带来的那个是{color}色，我自己的没提过。")
    yield (f"{name}借了我的{item}。", "记下了。", f"现在{item}在谁那儿？一直没还。",
           f"还在{name}那儿。")
    yield (f"{item}先放在前台。", "好，放前台。", f"后来{name}拿回了办公室。现在去哪里找？",
           f"去办公室找，{name}已经拿走了。")
    yield (f"和{name}约了{day}上午见。", "上午见。", f"{name}刚说上午不行，改到当天{13+i}点，已经确认了。现在几点见？",
           f"按新约定，{day}{13+i}点见。")
    yield (f"{day}有{a}人参加，订了{a+1}份午饭。", "够了。", f"后来又来了{2+i}人，现在还够吗？",
           f"差{1+i}份，再补一下。")
    yield (f"{a}个座位，报名{b}人。", "还差两个位置。", f"刚刚有{3+i}人取消，还要加座吗？",
           f"不用，现在还空{1+i}个。")
    yield (f"打算给{name}订{day}的票。", "好。", "能确定票已经买好了吗？",
           f"只说了要订，没看到{name}的出票确认。")
    yield (f"{name}去年住在城南。", "嗯，去年在城南。", f"听说他{day}搬了，现在住哪？",
           f"还不知道，得问问{name}搬到哪儿了。")
    yield (f"两份通知的落款都是{day}。", "内容一样吗？", f"一份写{a}点，一份写{b}点，都没说哪个为准。几点开会？",
           f"{a}点和{b}点对不上，先找主办方确认吧。")
    yield (f"{item}的租金一天{a}元。", "按天算。", f"刚才说错了，是一天{b}元。两天多少钱？",
           f"按更正后的价格，两天{2*b}元。")
    yield (f"{name}把{item}寄出了。", "好。", "能知道具体是哪天送达的吗？",
           f"只知道{item}已经寄出，得看物流。")
    yield (f"原计划{day}在室外拍{item}。", "好。", "现在改去室内，时间不变。哪天、在哪拍？",
           f"还是{day}，改到室内拍{item}。")
    yield (f"原来通知所有人{a}点集合。", "知道了。", f"只有志愿者改成{a-1}点，{name}是普通观众。他几点去？",
           f"{name}还是{a}点去。")
    yield (f"活动要求满{b}岁，{name}才{a}岁。", "还不够年龄。", f"确认年龄其实是{b}岁，满足年龄要求了吗？",
           f"满足，刚好满{b}岁。")


def exercises(kind, count):
    factory, size = {"thinking": (_reasoning, 11), "boundary": (_updates, 9)}[kind]
    bank = [list(factory(i)) for i in range(size)]
    if count > sum(map(len, bank)):
        raise ValueError("通用题库不足，禁止重复抽取")
    # Sample one of every family before cycling to the next variant.
    for n, values in enumerate(islice((v for row in bank for v in row), count)):
        *turns, answer = values
        final = dict(role="assistant", content=answer)
        if kind == "thinking":
            final["reasoning_content"] = turns.pop()
        prompt = [dict(role=("user", "assistant")[j % 2], content=t)
                  for j, t in enumerate(turns)]
        yield dict(ref=f"synthetic:{kind}:{n}", prompt=prompt, completion=[final])
