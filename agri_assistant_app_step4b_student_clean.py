from __future__ import annotations

import json
import math
import random
import textwrap
from dataclasses import dataclass, asdict
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import jieba
import matplotlib.pyplot as plt
import numpy as np
import requests
import streamlit as st
from wordcloud import WordCloud

APP_TITLE = "面向农产品上行的 AI 助销系统（芽苗菜案例）"
APP_SUBTITLE = "让每个农民都有一个自己的 AI 营销助理"
DATA_DIR = Path("data_store")
DATA_DIR.mkdir(exist_ok=True)
PROFILE_FILE = DATA_DIR / "product_profile.json"
OUTPUT_DIR = DATA_DIR / "exports"
OUTPUT_DIR.mkdir(exist_ok=True)
FEEDBACK_FILE = DATA_DIR / "feedback_records.json"
if not FEEDBACK_FILE.exists():
    FEEDBACK_FILE.write_text("[]", encoding="utf-8")

DEFAULT_DIAGNOSIS_SAMPLES: List[Dict[str, Any]] = [
    {
        "sample_id": "sample_01",
        "sample_name": "样本1：轻食套餐发货文案",
        "platform": "抖音",
        "target_audience": "减脂人群",
        "product_name": "西兰花芽苗",
        "raw_title": "今天这份轻食套餐开始发货啦",
        "raw_copy": "唯有美食不可辜负，看看新鲜的芽苗菜！今天下午四点半开始发货了！有需要的朋友抓紧下单吧～包邮到家哦，还有运费险呢！#绿百年鲜芽汇 #漂亮饭 #芽苗菜 #轻食 #晒晒春游吃什么",
        "content_scene": "展示芽苗菜轻食套餐，画面偏精致生活方式内容。",
        "main_problem": "画面有吸引力，但商品卖点表达不集中，用户更容易记住漂亮饭，而不是记住西兰花芽苗本身。文案强调发货和下单，但没有清楚说明为什么值得买，品牌差异和产品优势没有被突出。",
        "problem_tags": ["产品辨识度弱", "卖点表达不足", "品牌记忆点弱", "转化理由不足"],
        "diagnosis_result": {
            "人群匹配度": 72,
            "卖点清晰度": 48,
            "场景完整度": 74,
            "平台适配度": 80,
            "转化引导度": 55,
            "可信表达度": 68,
        },
        "optimization_goal": "从‘好看的轻食展示’优化为‘既有轻食氛围，又能突出产品卖点和购买理由的助销内容’。",
        "optimization_direction": [
            "明确产品名称：西兰花芽苗",
            "突出核心价值：轻食搭配、口感清脆、适合减脂健身场景",
            "加入品牌背书：标准化生产、品质稳定",
            "增强转化表达：适合谁买、为什么现在买",
        ],
        "optimized_title": "轻食便当里加点西兰花芽苗，清爽又省事",
        "optimized_copy": "今天发的是绿百年鲜芽汇的西兰花芽苗，适合做轻食沙拉、便当和健身餐搭配。它的特点不是夸张宣传，而是口感清新脆嫩、搭配方便，想吃得轻一点的时候特别省事。对于减脂和日常轻食人群来说，冰箱里备一盒，早餐、午餐都能更快安排起来。想了解今天批次、规格和发货安排，可以留言或私信，我们把推荐吃法一起发你。#绿百年鲜芽汇 #西兰花芽苗 #轻食搭配 #减脂饮食 #便当灵感",
        "optimized_reasoning": [
            "把“芽苗菜”具体成“西兰花芽苗”，提升产品识别度。",
            "补上“沙拉、便当、健身餐”三个明确使用场景。",
            "把“为什么值得买”讲成真实便利性，而不是单纯催下单。",
            "保留咨询引导，但把重点放在规格、批次、吃法这些用户关心的信息上。",
        ],
    },
    {
        "sample_id": "sample_02",
        "sample_name": "样本2：漂亮饭氛围感文案",
        "platform": "抖音",
        "target_audience": "上班族",
        "product_name": "芽苗菜",
        "raw_title": "吃顿漂亮饭，图个氛围感",
        "raw_copy": "吃顿漂亮饭，图个氛围感。评论区晒出你的漂亮饭～#漂亮饭 #芽苗菜 #真实生活分享计划 #vlog #绿百年鲜芽汇",
        "content_scene": "展示精致摆盘和芽苗菜轻食场景，偏生活分享类内容。",
        "main_problem": "内容整体更像生活方式分享，互动点放在‘晒漂亮饭’，但用户对芽苗菜的产品特点、健康优势和品牌信息感知较弱。虽然容易获得停留和互动，但不容易形成明确的购买动机。",
        "problem_tags": ["偏生活方式内容", "产品卖点弱", "互动有了但转化弱", "品牌信息弱"],
        "diagnosis_result": {
            "人群匹配度": 78,
            "卖点清晰度": 40,
            "场景完整度": 82,
            "平台适配度": 83,
            "转化引导度": 38,
            "可信表达度": 66,
        },
        "optimization_goal": "在保留生活方式感和氛围感的基础上，让用户更清楚地知道这是什么产品、适合什么人、为什么值得买。",
        "optimization_direction": [
            "保留‘漂亮饭’氛围感，但补充产品身份",
            "增加健康饮食和轻食搭配场景说明",
            "补充适用人群：减脂、健身、上班族轻食用户",
            "加入简单购买引导，让内容从展示走向助销",
        ],
        "optimized_title": "漂亮饭不只看起来清爽，也要把食材选对",
        "optimized_copy": "最近做漂亮饭时，我会顺手加一份绿百年鲜芽汇的芽苗菜。它适合放进三明治、沙拉和便当里，画面清爽，吃起来也更有层次。对上班族来说，轻食不一定复杂，关键是食材新鲜、搭配方便、日常能坚持。比起只看氛围感，我更希望一份漂亮饭还能把“吃得清爽、准备省事”这件事做好。想看具体搭配或者想了解购买信息，可以在评论区留言。#漂亮饭 #芽苗菜 #上班族轻食 #便当搭配 #绿百年鲜芽汇",
        "optimized_reasoning": [
            "保留“漂亮饭”的生活方式氛围，不直接推翻原内容风格。",
            "补进“三明治、沙拉、便当”这些和上班族更相关的场景。",
            "从“晒图互动”转向“为什么适合购买和复用”的表达。",
            "结尾保留轻量转化动作，避免过度营销。",
        ],
    },
]


DEFAULT_SIMULATED_FEEDBACK_CASES: Dict[str, Dict[str, Any]] = {
    "sample_01": {
        "case_name": "样本1反馈验证：轻食套餐发货内容优化前后对比",
        "scene": "同一平台、同类发布时间段下，对优化前和优化后内容做原型场景模拟验证。",
        "before": {"exposure": 1000, "clicks": 96, "consults": 11, "orders": 2, "repurchase": 0},
        "after": {"exposure": 1000, "clicks": 168, "consults": 29, "orders": 8, "repurchase": 2},
        "insight": [
            "优化后内容把‘西兰花芽苗’说清楚了，用户不再只记住‘漂亮饭’。",
            "补充了轻食、便当、健身餐等真实场景后，点击和咨询更容易提升。",
            "转化引导从‘抓紧下单’调整为‘了解规格、批次、吃法’，信任感更强。",
        ],
        "next_actions": [
            "继续测试‘便当场景’和‘早餐场景’两种封面表达。",
            "在评论区固定回复里补充保存方式和推荐吃法。",
            "下一轮可增加‘今日搭配建议’来提升复购。",
        ],
    },
    "sample_02": {
        "case_name": "样本2反馈验证：漂亮饭氛围感内容优化前后对比",
        "scene": "保留生活方式内容风格，但强化产品信息和购买理由后的模拟反馈结果。",
        "before": {"exposure": 1000, "clicks": 112, "consults": 9, "orders": 2, "repurchase": 0},
        "after": {"exposure": 1000, "clicks": 154, "consults": 23, "orders": 6, "repurchase": 1},
        "insight": [
            "原内容容易带来停留，但购买动机不清晰；优化后用户更容易理解食材用途。",
            "补充‘上班族轻食’和‘搭配方便’后，咨询率提升更明显。",
            "保留氛围感的同时加上品牌信息，更适合做持续种草与助销结合。",
        ],
        "next_actions": [
            "尝试增加‘一周轻食搭配’系列内容，提升关注和复购。",
            "把评论区互动从晒图延伸到‘你最想怎么搭配’。",
            "后续可结合公众号文章做更完整的品牌教育。",
        ],
    },
}


def calc_feedback_rates(metrics: Dict[str, int]) -> Dict[str, float]:
    exposure = metrics.get("exposure", 0)
    clicks = metrics.get("clicks", 0)
    consults = metrics.get("consults", 0)
    orders = metrics.get("orders", 0)
    return {
        "点击率CTR": round((clicks / exposure * 100), 2) if exposure else 0.0,
        "咨询转化率": round((consults / clicks * 100), 2) if clicks else 0.0,
        "下单转化率": round((orders / clicks * 100), 2) if clicks else 0.0,
    }


def build_feedback_compare_chart(before: Dict[str, int], after: Dict[str, int]):
    labels = ["点击量", "咨询量", "下单量", "复购量"]
    before_vals = [before.get("clicks", 0), before.get("consults", 0), before.get("orders", 0), before.get("repurchase", 0)]
    after_vals = [after.get("clicks", 0), after.get("consults", 0), after.get("orders", 0), after.get("repurchase", 0)]
    x = np.arange(len(labels))
    width = 0.35
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(x - width / 2, before_vals, width, label="优化前")
    ax.bar(x + width / 2, after_vals, width, label="优化后")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("数量")
    ax.set_title("模拟反馈对比")
    ax.legend()
    plt.tight_layout()
    return fig


# -----------------------------
# 数据结构
# -----------------------------
@dataclass
class ProductProfile:
    product_name: str = "绿百年鲜芽汇·西兰花芽苗"
    origin: str = "江苏徐州（江苏新希望生态科技有限公司）"
    planting_method: str = "智能温室洁净栽培，标准化种植管理"
    harvest_cycle: str = "现采现发，当天批次发货"
    specification: str = "250g/盒（项目原型默认值，可按实际调整）"
    price: str = "12.9元/盒（项目原型默认值，可按实际调整）"
    delivery: str = "同城次日达/冷链配送"
    core_selling_points: str = "零添加、清新脆嫩、适合轻食搭配、标准化生产、适合减脂健身人群"
    nutrition_points: str = "轻食友好，适合沙拉、便当、早餐搭配，适合关注健康饮食的人群"
    safety_points: str = "规范种植、规范清洗包装、信息透明、稳定供应"
    target_people: str = "减脂人群、健身人群、上班族轻食用户、注重健康饮食的年轻女性"
    usage_scenarios: str = "轻食沙拉、办公室午餐、健身餐搭配、早餐三明治、便当配菜"
    brand_tone: str = "真诚、清爽、健康、可信赖"


@dataclass
class ContentTask:
    audience: str
    platform: str
    content_type: str
    campaign_goal: str
    extra_info: str = ""


@dataclass
class DiagnosisResult:
    total_score: float
    level: str
    dimension_scores: Dict[str, float]
    suggestions: List[str]
    highlights: List[str]


# -----------------------------
# 标题模板（由原模板重写，去掉夸张营销感）
# -----------------------------
TITLE_TEMPLATES: Dict[str, List[str]] = {
    "场景型": [
        "{topic}怎么做更适合{audience}？",
        "下班后想吃得轻一点，试试{topic}",
        "{audience}的一日三餐里，{topic}可以怎么搭？",
        "把{topic}放进便当里，轻食也能有满足感",
        "早餐不知道吃什么时，{topic}是个简单选择",
    ],
    "卖点型": [
        "为什么越来越多人开始关注{topic}",
        "{topic}的3个真实优势",
        "想吃得清爽一点，可以先了解{topic}",
        "{topic}适合哪些人？一篇说清楚",
        "从新鲜到方便，{topic}的价值不只一种",
    ],
    "科普型": [
        "{topic}是什么？适合哪些饮食场景？",
        "第一次买{topic}，你最关心的5个问题",
        "{topic}怎么保存、怎么吃、怎么选？",
        "{topic}和日常蔬菜有什么不一样？",
        "关于{topic}，合作社最常被问到的问题",
    ],
    "转化型": [
        "想买{topic}前，先看看这份食用建议",
        "如果你在找轻食配菜，{topic}值得试试",
        "适合{audience}的{topic}购买建议",
        "怎么把{topic}介绍得更容易被用户接受？",
        "从内容展示到下单引导，{topic}怎么讲更有效",
    ],
}


def generate_titles(topic: str, audience: str, style: str, count: int) -> List[str]:
    styles = list(TITLE_TEMPLATES.keys()) if style == "随机" else [style]
    out: List[str] = []
    while len(out) < count:
        selected_style = random.choice(styles)
        template = random.choice(TITLE_TEMPLATES[selected_style])
        title = template.format(topic=topic, audience=audience)
        if title not in out:
            out.append(title)
    return out


# -----------------------------
# 数据持久化
# -----------------------------
def load_profile() -> ProductProfile:
    if PROFILE_FILE.exists():
        try:
            return ProductProfile(**json.loads(PROFILE_FILE.read_text(encoding="utf-8")))
        except Exception:
            return ProductProfile()
    return ProductProfile()


def save_profile(profile: ProductProfile) -> None:
    PROFILE_FILE.write_text(json.dumps(asdict(profile), ensure_ascii=False, indent=2), encoding="utf-8")


class FeedbackLoop:
    def __init__(self, file_path: Path = FEEDBACK_FILE):
        self.file_path = file_path

    def _read_all(self) -> List[Dict[str, Any]]:
        try:
            return json.loads(self.file_path.read_text(encoding="utf-8"))
        except Exception:
            return []

    def record_feedback(self, record: Dict[str, Any]) -> None:
        data = self._read_all()
        data.append(record)
        self.file_path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")

    def list_feedback(self) -> List[Dict[str, Any]]:
        return list(reversed(self._read_all()))


# -----------------------------
# Prompt 构造与内容生成
# -----------------------------
def build_generation_prompt(profile: ProductProfile, task: ContentTask) -> str:
    return textwrap.dedent(
        f"""
        你是一名“农产品智能助销顾问”，服务对象是农户、合作社与县域特色农产品经营主体。
        你的任务不是做夸张营销，而是帮助他们把产品讲清楚、把人群讲准确、把转化链路补完整。

        【产品档案】
        产品名称：{profile.product_name}
        产地：{profile.origin}
        种植方式：{profile.planting_method}
        采收/发货：{profile.harvest_cycle}
        规格：{profile.specification}
        价格：{profile.price}
        配送方式：{profile.delivery}
        核心卖点：{profile.core_selling_points}
        营养特点：{profile.nutrition_points}
        品质/安全：{profile.safety_points}
        适用场景：{profile.usage_scenarios}
        品牌语气：{profile.brand_tone}

        【本次任务】
        目标人群：{task.audience}
        平台：{task.platform}
        内容类型：{task.content_type}
        目标：{task.campaign_goal}
        补充信息：{task.extra_info or '无'}

        【输出要求】
        1. 先给出“人群洞察”与“核心沟通点”，每项 2-3 条。
        2. 再输出适配 {task.platform} 的 {task.content_type} 正文。
        3. 文案要体现：真实场景、产品卖点、适合人群、购买引导。
        4. 不要夸大功效，不要虚假宣传，不要出现医疗承诺。
        5. 结尾补一段“转化引导建议”，说明该如何引导咨询/下单。
        6. 若是短视频脚本，请拆成镜头/台词/字幕；若是电商文案，请拆成标题/卖点/详情/FAQ。
        7. 语言自然可信，避免“全网最强、绝对有效、秒瘦”等夸张表达。
        """
    ).strip()


LOCAL_AUDIENCE_INSIGHTS = {
    "减脂人群": ["关注热量负担和饱腹感", "希望食材简单好做，能融入轻食餐", "更愿意为新鲜、低负担买单"],
    "健身人群": ["关注营养搭配与日常饮食稳定性", "偏好清爽、可重复消费的食材", "愿意接受具有场景化说明的产品"],
    "宝妈": ["更重视安全、清洗方便和家庭适用性", "倾向于购买能快速上桌的食材", "更看重真实可信与日常场景"],
    "上班族": ["时间紧，希望简单处理就能吃", "注重便当、早餐、晚餐轻食搭配", "更容易被明确场景和省时价值打动"],
}

PLATFORM_GUIDE = {
    "抖音": "短句、口语化、前3秒要有场景钩子，适合镜头化表达。",
    "小红书": "更适合生活方式表达，突出真实体验、步骤感和收藏价值。",
    "电商": "强调信息完整、卖点清晰、规格明确、FAQ 友好。",
}


def local_generate_content(profile: ProductProfile, task: ContentTask) -> str:
    insights = LOCAL_AUDIENCE_INSIGHTS.get(task.audience, ["关注真实产品价值", "更容易被场景和体验打动"])
    guide = PLATFORM_GUIDE.get(task.platform, "注意表达清晰和信息完整。")

    if task.content_type == "短视频脚本":
        body = f"""
【人群洞察】
1. {insights[0]}
2. {insights[1]}
3. {insights[2] if len(insights) > 2 else '希望购买决策更轻松'}

【核心沟通点】
1. {profile.product_name}适合放进{profile.usage_scenarios}这类日常场景
2. 卖点集中在：{profile.core_selling_points}
3. {task.platform}表达重点：{guide}

【{task.platform}{task.content_type}】
镜头1｜下班回家打开冰箱
台词：想吃得轻一点，又不想太麻烦？今天试试这盒{profile.product_name}。
字幕：{profile.product_name}｜{profile.origin}｜{profile.specification}

镜头2｜清洗、装盘、搭配主食
台词：它最大的优点不是“神奇功效”，而是{profile.core_selling_points}，做沙拉、便当、早餐都很顺手。
字幕：适合{task.audience}｜{profile.usage_scenarios}

镜头3｜近景展示脆嫩状态
台词：对于{task.audience}来说，吃得清爽、准备省时，往往比复杂做法更重要。
字幕：{profile.nutrition_points}

镜头4｜展示包装与配送信息
台词：我们做了规范清洗和包装，{profile.delivery}，收到后就能更快安排当天餐食。
字幕：{profile.safety_points}

镜头5｜结尾转化
台词：如果你也在找一款更适合日常轻食搭配的蔬菜，可以先来咨询今天的批次和发货安排。
字幕：欢迎咨询｜适合{task.audience}｜现采现发

【转化引导建议】
评论区可引导用户留言“想看做法”或“想看搭配”，私信中重点回复规格、发货时间、保存方式和推荐吃法。
        """
    elif task.content_type == "小红书种草文案":
        body = f"""
【人群洞察】
1. {insights[0]}
2. {insights[1]}
3. {insights[2] if len(insights) > 2 else '更关注真实体验'}

【核心沟通点】
1. 用日常场景带出产品，而不是硬卖货
2. 把“{profile.core_selling_points}”讲得具体
3. 适当补充保存、做法和配送说明

【{task.platform}{task.content_type}】
标题：最近很适合{task.audience}的一份清爽食材推荐：{profile.product_name}

正文：
最近在调整饮食结构，发现像{profile.product_name}这种食材真的很适合放进日常三餐里。
它不是那种“看起来很厉害但不会复购”的产品，反而是因为{profile.core_selling_points}，所以更容易坚持吃。

我自己觉得比较实用的点有三个：
1. 场景很明确：{profile.usage_scenarios}
2. 信息比较安心：{profile.safety_points}
3. 对{task.audience}更友好：{profile.nutrition_points}

这次了解到的是{profile.origin}的产品，{profile.harvest_cycle}，规格是{profile.specification}，下单前最好问清楚当天批次和配送方式。

如果你也在做轻食、便当或者早餐搭配，真的可以把{profile.product_name}放进采购清单里试试。

【转化引导建议】
适合在结尾增加“想看具体搭配/做法可以留言”，并在评论区置顶“规格+价格+配送说明”。
        """
    else:
        body = f"""
【人群洞察】
1. {insights[0]}
2. {insights[1]}
3. {insights[2] if len(insights) > 2 else '更关注信息透明'}

【核心沟通点】
1. 用户先关心适不适合自己，再关心价格
2. 详情页要讲清楚规格、卖点、发货和吃法
3. FAQ 能降低咨询门槛

【电商详情文案】
商品标题：{profile.product_name} | {profile.origin} | {profile.specification} | 适合{task.audience}

卖点摘要：
- {profile.core_selling_points}
- {profile.nutrition_points}
- {profile.safety_points}

详情描述：
{profile.product_name}适合用于{profile.usage_scenarios}等日常饮食场景。对于{task.audience}来说，选择它的核心原因不是夸张宣传，而是吃法灵活、搭配方便、信息透明。

规格与配送：
- 规格：{profile.specification}
- 价格：{profile.price}
- 发货方式：{profile.delivery}
- 采收情况：{profile.harvest_cycle}

常见问题：
Q1：收到后怎么保存？
A1：建议冷藏保存，并尽快食用以保持新鲜口感。
Q2：适合哪些人？
A2：适合{profile.target_people}，尤其适用于{task.audience}对应的饮食场景。
Q3：怎么吃更方便？
A3：可直接用于{profile.usage_scenarios}。

【转化引导建议】
详情页底部增加“下单前可先咨询批次、发货时间和推荐吃法”，提升下单前信任感。
        """

    if task.extra_info.strip():
        body += f"\n\n【补充说明融合】\n已根据补充信息进行强化：{task.extra_info.strip()}"
    return body.strip()


def local_optimize_copy(
    *,
    raw_title: str,
    raw_copy: str,
    audience: str,
    platform: str,
    profile: ProductProfile,
) -> Dict[str, str]:
    focus_map = {
        "减脂人群": "轻食、饱腹感和日常好坚持",
        "健身人群": "餐食搭配稳定、清爽和方便复购",
        "宝妈": "安全、省时和家庭适配",
        "上班族": "便当、早餐和下班后快速搭配",
    }
    focus = focus_map.get(audience, "真实场景、清晰卖点和轻量转化")
    product_short = profile.product_name.replace("绿百年鲜芽汇·", "")
    title = f"{product_short}怎么吃更适合{audience}？"
    if platform == "抖音":
        content = (
            f"这条内容可以从“好看”再往前走一步：把{product_short}讲清楚。"
            f"它更适合放进{profile.usage_scenarios}这些真实场景里，重点不是夸张宣传，而是{profile.core_selling_points}。"
            f"对于{audience}来说，真正有吸引力的是{focus}。"
            f"如果你想看具体搭配、今天批次或者发货安排，可以留言或私信，我们把更适合你的吃法发给你。"
        )
    elif platform == "小红书":
        content = (
            f"最近在调整饮食时，我会把{product_short}放进{profile.usage_scenarios}里。"
            f"它让我愿意继续复购的原因不是“噱头”，而是{profile.core_selling_points}。"
            f"对于{audience}来说，{focus}会比空泛的健康表达更重要。"
            f"想看具体做法、规格或配送说明，可以留言。"
        )
    else:
        content = (
            f"商品名称：{profile.product_name}\n"
            f"适合人群：{audience}\n"
            f"核心卖点：{profile.core_selling_points}\n"
            f"适用场景：{profile.usage_scenarios}\n"
            f"购买前建议先咨询规格、批次、发货与保存方式。"
        )
    return {"title": title, "content": content, "note": "该优化版由本地规则生成，可作为系统自动优化结果参考。"}


def call_llm(
    prompt: str,
    api_key: str,
    model: str = "deepseek-chat",
    base_url: str = "https://api.deepseek.com/v1",
    temperature: float = 0.7,
    max_tokens: int = 1500,
    timeout: int = 120,
) -> str:
    url = base_url.rstrip("/") + "/chat/completions"
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": "你是一名严谨、真实、懂农产品助销的中文内容顾问。"},
            {"role": "user", "content": prompt},
        ],
        "temperature": temperature,
        "max_tokens": max_tokens,
        "stream": False,
    }
    resp = requests.post(url, headers=headers, json=payload, timeout=timeout)
    resp.raise_for_status()
    data = resp.json()
    return data["choices"][0]["message"]["content"].strip()


# -----------------------------
# 诊断评分（由原爆款评分改为助销诊断）
# -----------------------------
class AgriAssistScoreEngine:
    def __init__(self) -> None:
        self.weights = {
            "人群匹配度": 0.20,
            "卖点清晰度": 0.24,
            "场景完整度": 0.18,
            "平台适配度": 0.14,
            "转化引导度": 0.16,
            "可信表达度": 0.08,
        }
        self.platform_keywords = {
            "抖音": ["镜头", "台词", "字幕", "前3秒", "口播"],
            "小红书": ["标题", "正文", "清单", "收藏", "体验"],
            "电商": ["商品标题", "卖点", "详情", "规格", "常见问题", "FAQ"],
        }
        self.bad_claims = ["秒瘦", "包治", "最强", "绝对", "全网第一", "立刻见效", "神奇", "治愈"]

    def calculate(
        self,
        *,
        title: str,
        content: str,
        audience: str,
        platform: str,
        profile: ProductProfile,
    ) -> DiagnosisResult:
        dim = {
            "人群匹配度": self._audience_fit(content, audience),
            "卖点清晰度": self._selling_point_score(content, profile),
            "场景完整度": self._scenario_score(content, profile),
            "平台适配度": self._platform_score(content, platform),
            "转化引导度": self._cta_score(content),
            "可信表达度": self._credibility_score(title + "\n" + content),
        }
        raw_total = sum(dim[k] * self.weights[k] for k in dim)
        total = min(95.0, max(38.0, raw_total * 0.9 + 24.0))
        level = self._level(total)
        suggestions = self._suggestions(dim, platform)
        highlights = [name for name, score in dim.items() if score >= 80]
        return DiagnosisResult(total_score=round(total, 1), level=level, dimension_scores=dim, suggestions=suggestions, highlights=highlights)

    def _audience_fit(self, content: str, audience: str) -> float:
        mapping = {
            "减脂人群": ["低卡", "轻食", "饱腹", "饮食结构", "清爽", "减脂", "健身餐"],
            "健身人群": ["搭配", "训练", "营养", "高频饮食", "日常餐", "健身", "蛋白"],
            "宝妈": ["家庭", "孩子", "省时", "放心", "日常", "早餐", "餐桌"],
            "上班族": ["下班", "便当", "早餐", "省时", "快手", "办公室", "午餐"],
        }
        keys = mapping.get(audience, [])
        hits = sum(1 for k in keys if k in content)
        score = 22 + hits * 14
        if audience in content:
            score += 12
        return min(100.0, score)

    def _selling_point_score(self, content: str, profile: ProductProfile) -> float:
        points = [p.strip() for p in profile.core_selling_points.replace("，", ",").split(",") if p.strip()]
        hits = sum(1 for p in points if p and p in content)
        score = 18.0 + min(4, hits) * 17.0
        if profile.product_name.replace("绿百年鲜芽汇·", "") in content:
            score += 8
        if "适合" in content and any(k in content for k in ["轻食", "便当", "健身", "早餐", "沙拉"]):
            score += 8
        if profile.nutrition_points[:4] in content or "营养" in content or "清新脆嫩" in content:
            score += 8
        if profile.safety_points[:4] in content or "新鲜" in content or "标准化" in content or "品质稳定" in content:
            score += 8
        return min(100.0, score)

    def _scenario_score(self, content: str, profile: ProductProfile) -> float:
        scenarios = [s.strip() for s in profile.usage_scenarios.replace("，", ",").split(",") if s.strip()]
        hits = sum(1 for s in scenarios if s and s in content)
        score = 20 + hits * 16
        if any(k in content for k in ["早餐", "便当", "沙拉", "午餐", "健身餐", "三明治"]):
            score += 10
        return min(100.0, score)

    def _platform_score(self, content: str, platform: str) -> float:
        keys = self.platform_keywords.get(platform, [])
        hits = sum(1 for k in keys if k in content)
        length = len(content)
        base = 28.0 + hits * 11.0
        if platform == "抖音" and length <= 800:
            base += 10
        if platform == "抖音" and any(k in content for k in ["留言", "私信", "评论区"]):
            base += 8
        if platform == "小红书" and 250 <= length <= 1200:
            base += 10
        if platform == "小红书" and any(k in content for k in ["收藏", "清单", "体验"]):
            base += 8
        if platform == "电商" and any(k in content for k in ["规格", "卖点", "常见问题", "详情"]):
            base += 12
        return min(100.0, base)

    def _cta_score(self, content: str) -> float:
        keys = ["欢迎咨询", "留言", "私信", "下单", "咨询", "购买", "看做法", "规格", "批次", "发货", "保存方式"]
        hits = sum(1 for k in keys if k in content)
        score = 15 + hits * 12
        if any(k in content for k in ["为什么买", "适合谁", "怎么搭配"]):
            score += 10
        return min(100.0, score)

    def _credibility_score(self, text: str) -> float:
        score = 72.0
        for bad in self.bad_claims:
            if bad in text:
                score -= 18
        if any(k in text for k in ["规范", "追溯", "规格", "配送", "批次", "建议", "标准化"]):
            score += 10
        if any(k in text for k in ["治愈", "包瘦", "神效"]):
            score -= 20
        return max(0.0, min(100.0, score))

    def _level(self, total: float) -> str:
        if total >= 90:
            return "优秀"
        if total >= 80:
            return "良好"
        if total >= 70:
            return "可用"
        if total >= 60:
            return "待优化"
        return "需重写"

    def _suggestions(self, dim: Dict[str, float], platform: str) -> List[str]:
        suggestions: List[str] = []
        sorted_items = sorted(dim.items(), key=lambda item: item[1])
        for name, score in sorted_items[:3]:
            if score >= 75:
                continue
            if name == "人群匹配度":
                suggestions.append("把目标人群说得更具体，例如直接写“适合减脂/上班便当/健身餐搭配”的使用理由。")
            elif name == "卖点清晰度":
                suggestions.append("卖点不要只写“健康”，要拆成“新鲜、低卡、脆嫩、方便料理”等具体表达。")
            elif name == "场景完整度":
                suggestions.append("补上真实场景，如早餐、便当、轻食沙拉、下班后快手搭配，让用户知道怎么用。")
            elif name == "平台适配度":
                suggestions.append(f"按照 {platform} 的表达逻辑重写格式，避免同一套文案发所有平台。")
            elif name == "转化引导度":
                suggestions.append("结尾增加咨询/留言/下单引导，并说明用户最关心的规格、发货、保存方式。")
            elif name == "可信表达度":
                suggestions.append("减少夸张承诺，多使用可验证信息，如批次、规格、配送、适用场景。")
        if not suggestions:
            suggestions.append("当前内容已经比较完整，可以进一步做前后对比案例与真实反馈验证。")
        return suggestions


def radar_chart(dimension_scores: Dict[str, float]) -> plt.Figure:
    labels = list(dimension_scores.keys())
    values = list(dimension_scores.values())
    angles = np.linspace(0, 2 * np.pi, len(labels), endpoint=False).tolist()
    values += values[:1]
    angles += angles[:1]

    fig, ax = plt.subplots(figsize=(7, 6), subplot_kw={"polar": True})
    ax.set_theta_offset(np.pi / 2)
    ax.set_theta_direction(-1)
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(labels, fontsize=10)
    ax.set_ylim(0, 100)
    ax.plot(angles, values, linewidth=2)
    ax.fill(angles, values, alpha=0.25)
    return fig


# -----------------------------
# 词云
# -----------------------------
def default_font_path() -> Optional[str]:
    candidates = [
        "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
        "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/System/Library/Fonts/PingFang.ttc",
        "C:/Windows/Fonts/msyh.ttc",
    ]
    for path in candidates:
        if Path(path).exists():
            return path
    return None


def build_wordcloud(keywords: List[str]) -> plt.Figure:
    freqs: Dict[str, int] = {}
    for idx, word in enumerate(keywords):
        freqs[word] = freqs.get(word, 0) + max(1, len(keywords) - idx)
    wc = WordCloud(
        width=900,
        height=500,
        background_color="white",
        collocations=False,
        font_path=default_font_path(),
        max_words=100,
    ).generate_from_frequencies(freqs)
    fig = plt.figure(figsize=(9, 5))
    plt.imshow(wc, interpolation="bilinear")
    plt.axis("off")
    plt.tight_layout(pad=0)
    return fig


# -----------------------------
# 导出
# -----------------------------
def export_text(name: str, content: str) -> Path:
    safe_name = "_".join(name.replace("/", " ").split())[:60] or "export"
    path = OUTPUT_DIR / f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{safe_name}.txt"
    path.write_text(content, encoding="utf-8")
    return path


# -----------------------------
# UI 工具
# -----------------------------
def inject_css() -> None:
    st.markdown(
        """
        <style>
        .stApp {
            background: linear-gradient(180deg, #f8fbff 0%, #eef5ff 100%);
        }
        .hero {
            padding: 18px 22px;
            border-radius: 20px;
            background: linear-gradient(135deg, rgba(40,120,220,0.10), rgba(40,180,120,0.08));
            border: 1px solid rgba(40,120,220,0.12);
            margin-bottom: 18px;
        }
        .hero-title {
            font-size: 30px;
            font-weight: 800;
            color: #0f2747;
            margin-bottom: 6px;
        }
        .hero-subtitle {
            color: #4a6077;
            font-size: 15px;
        }
        .soft-card {
            background: rgba(255,255,255,0.92);
            border: 1px solid rgba(15,39,71,0.08);
            border-radius: 18px;
            padding: 16px;
            box-shadow: 0 10px 30px rgba(15,39,71,0.05);
        }
        .metric-note {
            color: #4a6077;
            font-size: 13px;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def init_state() -> None:
    profile = load_profile()
    defaults = {
        "profile": profile,
        "generated_content": "",
        "generated_title": "",
        "generation_prompt": "",
        "diagnosis": None,
        "optimized_preview_title": "",
        "optimized_preview_content": "",
        "diag_title_input": "",
        "diag_content_input": "",
        "diag_audience": "减脂人群",
        "diag_platform": "抖音",
        "api_key": "",
        "api_base": "https://api.deepseek.com/v1",
        "temperature": 0.7,
        "max_tokens": 1500,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


# -----------------------------
# 页面
# -----------------------------
def render_profile_tab() -> None:
    st.subheader("1. 农产品建档")
    st.caption("整理产品基础信息，方便后续内容生成和内容诊断。")
    st.info("当前主案例：江苏新希望生态科技有限公司 / 绿百年鲜芽汇 / 西兰花芽苗 / 抖音轻食助销场景")
    if st.button("一键载入主案例", use_container_width=False):
        st.session_state.profile = ProductProfile()
        save_profile(st.session_state.profile)
        st.success("已载入主案例默认值。")
    profile: ProductProfile = st.session_state.profile

    with st.form("profile_form"):
        c1, c2 = st.columns(2)
        with c1:
            product_name = st.text_input("产品名称", value=profile.product_name)
            origin = st.text_input("产地", value=profile.origin)
            planting_method = st.text_input("种植方式", value=profile.planting_method)
            harvest_cycle = st.text_input("采收/发货情况", value=profile.harvest_cycle)
            specification = st.text_input("规格", value=profile.specification)
            price = st.text_input("价格", value=profile.price)
        with c2:
            delivery = st.text_input("配送方式", value=profile.delivery)
            core_selling_points = st.text_area("核心卖点", value=profile.core_selling_points, height=90)
            nutrition_points = st.text_area("营养特点", value=profile.nutrition_points, height=90)
            safety_points = st.text_area("品质/安全信息", value=profile.safety_points, height=90)

        target_people = st.text_input("适用人群", value=profile.target_people)
        usage_scenarios = st.text_input("使用场景", value=profile.usage_scenarios)
        brand_tone = st.text_input("品牌语气", value=profile.brand_tone)

        saved = st.form_submit_button("保存产品档案", type="primary")
        if saved:
            new_profile = ProductProfile(
                product_name=product_name,
                origin=origin,
                planting_method=planting_method,
                harvest_cycle=harvest_cycle,
                specification=specification,
                price=price,
                delivery=delivery,
                core_selling_points=core_selling_points,
                nutrition_points=nutrition_points,
                safety_points=safety_points,
                target_people=target_people,
                usage_scenarios=usage_scenarios,
                brand_tone=brand_tone,
            )
            st.session_state.profile = new_profile
            save_profile(new_profile)
            st.success("产品档案已保存。")

    st.markdown("### 当前档案预览")
    st.json(asdict(st.session_state.profile), expanded=False)


def render_generate_tab() -> None:
    st.subheader("2. 助销内容生成")
    st.caption("聚焦“芽苗菜”这个具体案例，输出真实可讲的助销内容。")
    profile: ProductProfile = st.session_state.profile

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        audience = st.selectbox("目标人群", ["减脂人群", "健身人群", "宝妈", "上班族"])
    with c2:
        platform = st.selectbox("平台", ["抖音", "小红书", "电商"])
    with c3:
        content_type = st.selectbox("内容类型", ["短视频脚本", "小红书种草文案", "电商详情页文案"])
    with c4:
        campaign_goal = st.selectbox("任务目标", ["提升点击", "促进咨询", "引导下单", "做新品首发"])

    extra_info = st.text_area("补充说明", placeholder="例如：今天主推减脂沙拉搭配；想突出同城配送；要面向上班族午餐场景。", height=90)
    task = ContentTask(
        audience=audience,
        platform=platform,
        content_type=content_type,
        campaign_goal=campaign_goal,
        extra_info=extra_info,
    )

    prompt = build_generation_prompt(profile, task)
    st.session_state.generation_prompt = prompt

    with st.expander("查看结构化 Prompt", expanded=False):
        st.code(prompt, language="text")

    use_llm = st.toggle("使用大模型生成（关闭则使用本地模板生成）", value=False)
    if use_llm:
        st.info("开启后会使用你在侧边栏填写的 DeepSeek/OpenAI 兼容接口。未填 key 时会自动回退到本地生成。")

    if st.button("开始生成内容", type="primary"):
        with st.spinner("正在生成内容..."):
            content = ""
            error_msg = None
            if use_llm and st.session_state.api_key.strip():
                try:
                    content = call_llm(
                        prompt,
                        api_key=st.session_state.api_key,
                        model="deepseek-chat",
                        base_url=st.session_state.api_base,
                        temperature=float(st.session_state.temperature),
                        max_tokens=int(st.session_state.max_tokens),
                    )
                except Exception as exc:
                    error_msg = str(exc)
            if not content:
                content = local_generate_content(profile, task)
            st.session_state.generated_content = content
            title_candidates = generate_titles(profile.product_name, audience, "随机", 3)
            st.session_state.generated_title = title_candidates[0]
            if error_msg:
                st.warning(f"大模型接口调用失败，已回退到本地生成：{error_msg}")

    if st.session_state.generated_content:
        st.markdown("### 生成结果")
        st.text_area("建议标题", value=st.session_state.generated_title, height=70)
        st.text_area("正文内容", value=st.session_state.generated_content, height=420)
        col1, col2 = st.columns(2)
        with col1:
            path = export_text("助销内容", f"标题：{st.session_state.generated_title}\n\n{st.session_state.generated_content}")
            st.download_button(
                "下载 TXT",
                data=path.read_text(encoding="utf-8"),
                file_name=path.name,
                mime="text/plain",
            )
        with col2:
            st.caption("这一页用于生成不同平台和人群的助销内容。")


def render_diagnosis_tab() -> None:
    st.subheader("3. 内容诊断")
    st.caption("这一页用于分析原始内容的问题，并给出优化建议。")
    profile: ProductProfile = st.session_state.profile
    engine = AgriAssistScoreEngine()

    mode = st.radio("诊断模式", ["案例样本", "自由输入"], horizontal=True)

    if mode == "案例样本":
        st.markdown("### 案例样本诊断")
        st.info("这一模式用于查看系统对案例内容的诊断、优化与前后对比。")
        sample_names = [sample["sample_name"] for sample in DEFAULT_DIAGNOSIS_SAMPLES]
        selected_name = st.selectbox("选择样本", sample_names, key="diag_sample_select")
        selected_sample = next(sample for sample in DEFAULT_DIAGNOSIS_SAMPLES if sample["sample_name"] == selected_name)

        c0, c00, c000 = st.columns([1, 1, 1])
        with c0:
            if st.button("一键载入该样本", use_container_width=True):
                st.session_state.diag_title_input = selected_sample["raw_title"]
                st.session_state.diag_content_input = selected_sample["raw_copy"]
                st.session_state.diag_audience = selected_sample["target_audience"]
                st.session_state.diag_platform = selected_sample["platform"]
                st.session_state.diagnosis = None
                st.success("已载入诊断样本。")
        with c00:
            if st.button("载入最近生成内容", use_container_width=True):
                st.session_state.diag_title_input = st.session_state.get("generated_title", "")
                st.session_state.diag_content_input = st.session_state.get("generated_content", "")
                st.session_state.diagnosis = None
                st.success("已载入最近生成内容。")
        with c000:
            if st.button("载入样本优化版", use_container_width=True):
                st.session_state.diag_title_input = selected_sample["optimized_title"]
                st.session_state.diag_content_input = selected_sample["optimized_copy"]
                st.session_state.diag_audience = selected_sample["target_audience"]
                st.session_state.diag_platform = selected_sample["platform"]
                st.session_state.diagnosis = None
                st.success("已载入优化版内容，你可以直接再跑一次诊断。")

        with st.expander("查看样本背景与人工分析", expanded=True):
            st.markdown(f"**内容场景：** {selected_sample['content_scene']}")
            st.markdown(f"**主要问题：** {selected_sample['main_problem']}")
            st.markdown(f"**问题标签：** {' / '.join(selected_sample['problem_tags'])}")
            st.markdown(f"**优化目标：** {selected_sample['optimization_goal']}")
            st.markdown("**优化方向：**")
            for item in selected_sample["optimization_direction"]:
                st.markdown(f"- {item}")
            score_df = [{"维度": k, "样本参考分": v} for k, v in selected_sample["diagnosis_result"].items()]
            st.dataframe(score_df, use_container_width=True)

        st.markdown("### 优化前后对比")
        before_result = engine.calculate(
            title=selected_sample["raw_title"],
            content=selected_sample["raw_copy"],
            audience=selected_sample["target_audience"],
            platform=selected_sample["platform"],
            profile=profile,
        )
        after_result = engine.calculate(
            title=selected_sample["optimized_title"],
            content=selected_sample["optimized_copy"],
            audience=selected_sample["target_audience"],
            platform=selected_sample["platform"],
            profile=profile,
        )
        delta = round(after_result.total_score - before_result.total_score, 1)

        col_before, col_after = st.columns(2)
        with col_before:
            st.markdown("#### 优化前")
            st.text_area("原始标题", value=selected_sample["raw_title"], height=70, key=f"raw_title_{selected_sample['sample_id']}")
            st.text_area("原始文案", value=selected_sample["raw_copy"], height=220, key=f"raw_copy_{selected_sample['sample_id']}")
            st.metric("综合分", f"{before_result.total_score:.1f}")
            st.caption(f"等级：{before_result.level}")
        with col_after:
            st.markdown("#### 优化后")
            st.text_area("优化标题", value=selected_sample["optimized_title"], height=70, key=f"opt_title_{selected_sample['sample_id']}")
            st.text_area("优化文案", value=selected_sample["optimized_copy"], height=220, key=f"opt_copy_{selected_sample['sample_id']}")
            st.metric("综合分", f"{after_result.total_score:.1f}", delta=f"+{delta} 分")
            st.caption(f"等级：{after_result.level}")

        top_cols = st.columns(3)
        improve_sorted = sorted(
            [(k, round(after_result.dimension_scores[k] - before_result.dimension_scores[k], 1)) for k in before_result.dimension_scores.keys()],
            key=lambda x: x[1], reverse=True
        )
        for idx, (name, val) in enumerate(improve_sorted[:3]):
            top_cols[idx].metric(f"提升重点 {idx+1}", name, delta=f"+{val}")

        st.markdown("**系统解释：为什么这版更适合助销？**")
        for item in selected_sample["optimized_reasoning"]:
            st.markdown(f"- {item}")

        compare_rows = []
        for key in before_result.dimension_scores.keys():
            compare_rows.append(
                {
                    "维度": key,
                    "优化前": round(before_result.dimension_scores[key], 1),
                    "优化后": round(after_result.dimension_scores[key], 1),
                    "提升": round(after_result.dimension_scores[key] - before_result.dimension_scores[key], 1),
                }
            )
        st.dataframe(compare_rows, use_container_width=True)
        st.caption("可以重点关注“卖点清晰度、转化引导度、场景完整度”这三个维度的变化。")

    else:
        st.markdown("### 自由输入诊断")
        st.info("这一模式用于展示系统不是固定模板，而是能分析你临时输入的任意文案。")

    st.markdown("### 系统自动优化（支持自由输入）")
    title = st.text_input("标题", key="diag_title_input")
    content = st.text_area("内容", key="diag_content_input", height=260)
    c1, c2 = st.columns(2)
    with c1:
        audience = st.selectbox("诊断目标人群", ["减脂人群", "健身人群", "宝妈", "上班族"], key="diag_audience")
    with c2:
        platform = st.selectbox("诊断平台", ["抖音", "小红书", "电商"], key="diag_platform")

    action1, action2 = st.columns(2)
    with action1:
        if st.button("开始系统诊断", type="primary"):
            if not title.strip() or not content.strip():
                st.warning("请先填写标题和内容。")
            else:
                result = engine.calculate(title=title, content=content, audience=audience, platform=platform, profile=profile)
                st.session_state.diagnosis = result
    with action2:
        if st.button("生成当前内容优化版", use_container_width=True):
            if not title.strip() or not content.strip():
                st.warning("请先填写标题和内容。")
            else:
                optimized = local_optimize_copy(
                    raw_title=title,
                    raw_copy=content,
                    audience=audience,
                    platform=platform,
                    profile=profile,
                )
                st.session_state.optimized_preview_title = optimized["title"]
                st.session_state.optimized_preview_content = optimized["content"]
                st.success("已生成优化版，可继续查看优化后的诊断结果。")

    result: Optional[DiagnosisResult] = st.session_state.get("diagnosis")
    if result:
        c1, c2, c3 = st.columns(3)
        c1.metric("综合得分", f"{result.total_score:.1f}")
        c2.metric("等级", result.level)
        c3.metric("高分维度", str(len(result.highlights)))

        st.markdown("### 维度评分")
        st.pyplot(radar_chart(result.dimension_scores))

        score_df = [{"维度": k, "分数": v} for k, v in result.dimension_scores.items()]
        st.dataframe(score_df, use_container_width=True)

        st.markdown("### 优势")
        if result.highlights:
            st.write("、".join(result.highlights))
        else:
            st.write("当前暂无明显高分维度。")

        st.markdown("### 优化建议")
        for idx, suggestion in enumerate(result.suggestions, start=1):
            st.markdown(f"{idx}. {suggestion}")

    if st.session_state.get("optimized_preview_content"):
        opt_title = st.session_state.get("optimized_preview_title", "")
        opt_content = st.session_state.get("optimized_preview_content", "")
        base_title = title or "当前输入内容"
        base_content = content or ""
        before_preview = engine.calculate(title=base_title, content=base_content, audience=audience, platform=platform, profile=profile) if base_content.strip() else None
        opt_result = engine.calculate(title=opt_title, content=opt_content, audience=audience, platform=platform, profile=profile)

        st.markdown("### 当前内容的系统优化结果")
        st.text_area("优化后标题（自动生成）", value=opt_title, height=70)
        st.text_area("优化后文案（自动生成）", value=opt_content, height=220)
        if before_preview:
            st.metric("优化后综合分", f"{opt_result.total_score:.1f}", delta=f"+{round(opt_result.total_score - before_preview.total_score, 1)} 分")
        else:
            st.metric("优化后综合分", f"{opt_result.total_score:.1f}")
        st.caption("这里会展示系统自动生成的优化标题和优化文案。")


def render_feedback_tab() -> None:
    st.subheader("4. 反馈闭环")
    st.caption("这一页用于查看模拟反馈结果，也支持后续录入真实反馈数据。")
    feedback_loop = FeedbackLoop()

    st.markdown("### 第四步：模拟反馈验证与闭环展示")
    sim_names = [DEFAULT_SIMULATED_FEEDBACK_CASES[k]["case_name"] for k in DEFAULT_SIMULATED_FEEDBACK_CASES]
    selected_sim_name = st.selectbox("选择模拟反馈案例", sim_names, key="sim_feedback_select")
    selected_sim_id = next(k for k, v in DEFAULT_SIMULATED_FEEDBACK_CASES.items() if v["case_name"] == selected_sim_name)
    sim_case = DEFAULT_SIMULATED_FEEDBACK_CASES[selected_sim_id]

    st.info("说明：以下数据为原型阶段的模拟验证数据，用于展示系统优化逻辑，不代表真实商业运营结果。")
    st.markdown(f"**案例场景：** {sim_case['scene']}")

    before_metrics = sim_case["before"]
    after_metrics = sim_case["after"]
    before_rates = calc_feedback_rates(before_metrics)
    after_rates = calc_feedback_rates(after_metrics)

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("点击量", f"{after_metrics['clicks']}", delta=after_metrics['clicks'] - before_metrics['clicks'])
    m2.metric("咨询量", f"{after_metrics['consults']}", delta=after_metrics['consults'] - before_metrics['consults'])
    m3.metric("下单量", f"{after_metrics['orders']}", delta=after_metrics['orders'] - before_metrics['orders'])
    m4.metric("复购量", f"{after_metrics['repurchase']}", delta=after_metrics['repurchase'] - before_metrics['repurchase'])

    compare_rows = []
    for field, label in [("exposure", "曝光量"), ("clicks", "点击量"), ("consults", "咨询量"), ("orders", "下单量"), ("repurchase", "复购量")]:
        compare_rows.append({
            "指标": label,
            "优化前": before_metrics[field],
            "优化后": after_metrics[field],
            "变化": after_metrics[field] - before_metrics[field],
        })
    for key in before_rates:
        compare_rows.append({
            "指标": key,
            "优化前": f"{before_rates[key]:.2f}%",
            "优化后": f"{after_rates[key]:.2f}%",
            "变化": f"{after_rates[key] - before_rates[key]:.2f}%",
        })
    st.dataframe(compare_rows, use_container_width=True)
    st.pyplot(build_feedback_compare_chart(before_metrics, after_metrics))

    left, right = st.columns(2)
    with left:
        st.markdown("**系统观察到的变化**")
        for item in sim_case["insight"]:
            st.markdown(f"- {item}")
    with right:
        st.markdown("**下一轮优化建议**")
        for item in sim_case["next_actions"]:
            st.markdown(f"- {item}")

    st.markdown("---")
    st.markdown("### 手动录入反馈（后续可接合作社真实数据）")
    load_cols = st.columns([1, 1, 2])
    with load_cols[0]:
        if st.button("载入样本优化后标题", use_container_width=True):
            sample = next((s for s in DEFAULT_DIAGNOSIS_SAMPLES if s["sample_id"] == selected_sim_id), None)
            if sample:
                st.session_state.fb_title = sample["optimized_title"]
                st.session_state.fb_content = sample["optimized_copy"][:500]
                st.success("已载入该案例的优化后内容。")
    with load_cols[1]:
        if st.button("载入模拟优化后数据", use_container_width=True):
            st.session_state.fb_exposure = after_metrics["exposure"]
            st.session_state.fb_clicks = after_metrics["clicks"]
            st.session_state.fb_consults = after_metrics["consults"]
            st.session_state.fb_orders = after_metrics["orders"]
            st.session_state.fb_repurchase = after_metrics["repurchase"]
            st.success("已载入模拟优化后数据。")

    title = st.text_input("本次内容标题", value=st.session_state.get("generated_title", ""), key="fb_title")
    content = st.text_area("本次内容摘要", value=st.session_state.get("generated_content", "")[:500], height=180, key="fb_content")

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        exposure = st.number_input("曝光量", min_value=0, value=st.session_state.get("fb_exposure", 1000), step=100, key="fb_exposure")
    with c2:
        clicks = st.number_input("点击量", min_value=0, value=st.session_state.get("fb_clicks", 120), step=10, key="fb_clicks")
    with c3:
        consults = st.number_input("咨询量", min_value=0, value=st.session_state.get("fb_consults", 20), step=1, key="fb_consults")
    with c4:
        orders = st.number_input("下单量", min_value=0, value=st.session_state.get("fb_orders", 8), step=1, key="fb_orders")

    repurchase = st.number_input("复购量（可选）", min_value=0, value=st.session_state.get("fb_repurchase", 2), step=1, key="fb_repurchase")
    note = st.text_area("运营备注", placeholder="例如：评论区问保存方式的人较多；用户更关心是否适合便当场景。", height=100)

    ctr = (clicks / exposure * 100) if exposure else 0.0
    consult_rate = (consults / clicks * 100) if clicks else 0.0
    order_rate = (orders / clicks * 100) if clicks else 0.0

    c1, c2, c3 = st.columns(3)
    c1.metric("点击率 CTR", f"{ctr:.2f}%")
    c2.metric("咨询转化率", f"{consult_rate:.2f}%")
    c3.metric("下单转化率", f"{order_rate:.2f}%")

    if st.button("保存反馈记录", type="primary"):
        record = {
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "title": title,
            "content": content,
            "exposure": exposure,
            "clicks": clicks,
            "consults": consults,
            "orders": orders,
            "repurchase": repurchase,
            "ctr": round(ctr, 2),
            "consult_rate": round(consult_rate, 2),
            "order_rate": round(order_rate, 2),
            "note": note,
        }
        feedback_loop.record_feedback(record)
        st.success("反馈已保存。")

    st.markdown("### 智能优化建议")
    suggestions: List[str] = []
    if ctr < 8:
        suggestions.append("点击率偏低：建议优化开头标题与首屏场景，优先突出‘适合谁’和‘什么时候吃’。")
    if consult_rate < 12:
        suggestions.append("咨询率偏低：说明信息不够完整，建议补充规格、配送、保存方式和推荐吃法。")
    if order_rate < 5:
        suggestions.append("下单率偏低：建议强化信任信息，如批次、采收、包装、真实使用场景，并简化咨询入口。")
    if repurchase <= 0:
        suggestions.append("可补充复购触发设计，例如‘本周轻食搭配清单’或‘二次购买优惠提醒’。")
    if not suggestions:
        suggestions.append("当前数据表现较稳，可进一步做不同平台版本对比测试。")
    for idx, suggestion in enumerate(suggestions, start=1):
        st.markdown(f"{idx}. {suggestion}")

    with st.expander("查看历史反馈记录"):
        records = feedback_loop.list_feedback()
        if not records:
            st.write("暂无反馈记录。")
        else:
            st.dataframe(records, use_container_width=True)


def render_title_cloud_tab() -> None:
    st.subheader("5. 标题建议与关键词词云")
    profile: ProductProfile = st.session_state.profile
    c1, c2, c3 = st.columns(3)
    with c1:
        topic = st.text_input("主题", value=profile.product_name)
    with c2:
        audience = st.selectbox("服务人群", ["减脂人群", "健身人群", "宝妈", "上班族"], key="title_audience")
    with c3:
        style = st.selectbox("标题风格", ["随机", "场景型", "卖点型", "科普型", "转化型"])

    if st.button("生成标题建议"):
        st.session_state["title_list"] = generate_titles(topic, audience, style, 8)

    title_list = st.session_state.get("title_list", [])
    if title_list:
        st.markdown("### 标题建议")
        st.code("\n".join(f"{idx + 1}. {item}" for idx, item in enumerate(title_list)), language="text")

        keywords = []
        for item in title_list:
            keywords.extend([w for w in jieba.cut(item) if len(w.strip()) > 1])
        keywords.extend([w.strip() for w in profile.core_selling_points.replace("，", ",").split(",") if w.strip()])
        st.markdown("### 关键词词云")
        st.pyplot(build_wordcloud(keywords))


# -----------------------------
# 主入口
# -----------------------------
def main() -> None:
    st.set_page_config(page_title=APP_TITLE, layout="wide")
    inject_css()
    init_state()

    st.markdown(
        f"""
        <div class="hero">
            <div class="hero-title">{APP_TITLE}</div>
            <div class="hero-subtitle">{APP_SUBTITLE}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.sidebar:
        st.header("模型配置")
        st.caption("不填 API Key 也能跑，系统会自动用本地模板生成内容。")
        st.session_state.api_key = st.text_input("DeepSeek API Key", value=st.session_state.api_key, type="password")
        st.session_state.api_base = st.text_input("API Base URL", value=st.session_state.api_base)
        st.session_state.temperature = st.slider("temperature", 0.0, 1.5, float(st.session_state.temperature), 0.05)
        st.session_state.max_tokens = st.number_input("max_tokens", min_value=256, max_value=4000, value=int(st.session_state.max_tokens), step=128)
        st.markdown("---")

    tabs = st.tabs(["农产品建档", "助销内容生成", "内容诊断", "反馈闭环", "标题与词云"])
    with tabs[0]:
        render_profile_tab()
    with tabs[1]:
        render_generate_tab()
    with tabs[2]:
        render_diagnosis_tab()
    with tabs[3]:
        render_feedback_tab()
    with tabs[4]:
        render_title_cloud_tab()


if __name__ == "__main__":
    main()
