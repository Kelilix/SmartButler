"""🆕 Phase 9:``resolve_person`` tool —— 人物登记与关系建立。

## 工具的三态返回

| status | 含义 | LLM 该做什么 |
|--------|------|-------------|
| ``ok`` | 已建/复用,完成 | 直接回复用户 |
| ``needs_confirmation`` | 图里已有同名的人 | **先向用户确认身份**,拿到答案再调一次 |
| ``error`` | 失败 | 降级,不阻塞对话 |

## 两步调用协议

```
第一轮:resolve_person(display_name="张伟", relation_type="IS_COLLEAGUE_OF",
                      speaker=<用户user_id>)
       → {"status": "needs_confirmation",
          "candidates": [{"node_id": "...", "name": "张伟", "summary": "..."}]}
       → LLM 问用户:"是不是这个人:张伟,我的同事,在XX公司?"
                ↓
第二轮(用户答"是"):
       resolve_person(..., candidate_node_id="person:xxx")
       → {"status": "ok", ...}

第二轮(用户答"不是" / "同名"):
       resolve_person(...)            ← **不传 candidate_node_id**
       → 自动建新节点区分
```

## 为什么确认由 LLM 触发而不是代码

**分工**:代码提供"查询/登记 + 建边"的能力;LLM 决定**何时**问用户。

- 澄清话术由 LLM 生成,贴合上下文(代码写不出自然的话)
- 代码不需要写状态机追踪"待澄清的指代"
- 与既有 tool 机制(``enroll_speaker`` / ``decline_speaker_enrollment``)一致

> 参考:``enroll_speaker`` 的 ``confirm`` 硬门槛是**代码**强制(涉及生物特征
> 隐私必须显式同意);这里只是**关系登记**,不涉及隐私,所以由 LLM 判断时机。

Author: SmartButler Team
Date: 2026-11-09
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from smartbutler.capabilities.tools.decorator import register_tool
from smartbutler.capabilities.tools.types import ToolScope
from smartbutler.context.speaker_context import (
    get_current_speaker,
    get_current_utterance,
)
from smartbutler.emotion.memory.graph.models import (
    DEFAULT_EDGE_TYPE,
    all_edge_types,
)
from smartbutler.utils.logging import get_logger

if TYPE_CHECKING:
    from smartbutler.emotion.memory.graph.store import GraphStore

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# 依赖注入(模块级全局,由 wiring 注入)
# ---------------------------------------------------------------------------

_graph_store: GraphStore | None = None
_resolver: Any | None = None
_writer: Any | None = None


def set_graph_dependencies(
    *,
    store: GraphStore,
    resolver: Any,
    writer: Any,
) -> None:
    """由 wiring 层注入图相关依赖。

    Args:
        store: 图存储。
        resolver: 人物节点解析器。
        writer: 图落库器。
    """
    global _graph_store, _resolver, _writer
    _graph_store = store
    _resolver = resolver
    _writer = writer
    logger.info("resolve_person.deps_injected store=%s", store.path)


def clear_graph_dependencies() -> None:
    """清空依赖(测试用)。"""
    global _graph_store, _resolver, _writer
    _graph_store = None
    _resolver = None
    _writer = None


# ---------------------------------------------------------------------------
# Tool 实现
# ---------------------------------------------------------------------------


@register_tool(
    name="resolve_person",
    description=(
        "登记或查询一个人,并建立人与人之间的关系。\n"
        "场景:用户提到某个人(如'我妈''我同事李雷'),"
        "当需要建立人际关系、或系统不知道这个人是谁时调用。\n"
        "⚠️ **只登记用户「说出」的人** —— 如果用户是在**问**"
        "(如'我认识的人里有个叫陈磊的吗'),**不要调用**本工具:"
        "问句不构成事实,登记了图里就会多出一个用户从没提过的人。\n"
        "参数:\n"
        "  display_name      —— 对方的名字(必填)。⚠️ **必须是另一个人**——"
        "不能传'我'/'本人'这类自称(说话人自己的关系不需要登记)\n"
        "  relation_type     —— 关系类型(必填),如 IS_MOTHER_OF / IS_FRIEND_OF / "
        "WORKS_WITH / IS_FATHER_OF / IS_COLLEAGUE_OF / KNOWS\n"
        "  speaker           —— 说话人的 user_id(从上下文取,必填)。"
        "⚠️ **这个参数由系统自动填写,你传什么都不影响结果** —— "
        "系统以当前对话的真实说话人为准\n"
        "  candidate_node_id —— 可选。**第二轮确认时传**:用户已确认是哪一个候选人\n"
        "返回值 status=needs_confirmation 表示图里已有同名的人,"
        "请把 candidates 里的描述转述给用户听(如'是不是这个人:张伟,我的同事?'),"
        "等用户回答后再调用一次。\n"
        "  - 用户说'是' → 带上 candidate_node_id 再调一次\n"
        "  - 用户说'不是'/'同名' → **不要**带 candidate_node_id,直接再调一次"
        "(系统会自动建新节点区分这两个人)"
    ),
    scope=ToolScope.GLOBAL,
    timeout_seconds=10.0,
    idempotent=True,
)
async def resolve_person(
    display_name: str,
    relation_type: str,
    speaker: str,
    candidate_node_id: str | None = None,
) -> dict[str, Any]:
    """登记人物 + 建立人际关系(三态)。

    Args:
        display_name: 对方的名字。
        relation_type: 关系类型(大写下划线)。
        speaker: 说话人的 user_id。
        candidate_node_id: 第二轮确认时传 —— 用户选定的候选节点 id。

    Returns:
        见模块 docstring 的三态表。
    """
    if _graph_store is None or _resolver is None or _writer is None:
        logger.warning("resolve_person.no_deps")
        return {
            "status": "error",
            "message": "记忆图功能未启用",
        }

    name = (display_name or "").strip()
    if not name:
        return {"status": "error", "message": "display_name 不能为空"}

    rel = (relation_type or "").strip().upper()
    if not rel:
        return {"status": "error", "message": "relation_type 不能为空"}

    # 🆕 2026-12-07 —— **谓词白名单校验**。
    #
    # 实测缺陷(黄金用例 node_attributes):
    #   用户说"我女儿张小天今年8岁"
    #     → LLM 调 resolve_person(display_name="张小天",
    #                              relation_type="IS_DAUGHTER_OF")   ← 词表外
    #     → 图里建出 ``我 --IS_DAUGHTER_OF--> 张小天``
    #
    # 为什么这是**真 bug**:
    #
    # 1. **词表外的谓词会让同一关系出现两条边** ——
    #    LLM 抽图那条是 ``张小天 --IS_CHILD_OF--> 我``(词表内,方向正确)
    #    tool 这条是 ``我 --IS_DAUGHTER_OF--> 张小天``(词表外,方向相反)
    #    → 两条边**同时活跃** → 召回重复、summary 重复
    #
    # 2. **反向亲属谓词读起来是错的** ——
    #    ``IS_DAUGHTER_OF`` 读作"我是张小天的女儿",但实际语义是
    #    "张小天是我的女儿"。LLM 自己造的谓词,方向语义不受控。
    #
    # 3. 词表外的谓词**没有归一逻辑** —— `_canonical_direction` 只认
    #    白名单里的亲属谓词,所以方向不会被纠正。
    #
    # 处理:降级成 ``RELATES_TO``(保留关系,不丢信息),
    # 而不是直接报错 —— tool 已经建了节点,报错会留下半成品。
    if rel not in all_edge_types():
        logger.info(
            "resolve_person.degrade_predicate %s → %s", rel, DEFAULT_EDGE_TYPE,
        )
        rel = DEFAULT_EDGE_TYPE

    # 🆕 2026-12-05: **说话人以运行时上下文为准**,不信 LLM 传进来的。
    #
    # `speaker` 是**客观事实**(声纹识别出的 user_id),不是模型能推断的东西。
    # 实测踩到的真实缺陷(多人场景黄金用例):
    #   男主人说"我同事张伟是后端工程师"
    #     → LLM 调 resolve_person(..., speaker="u_female")  ← **传错了**
    #   结果图里多出一条假边:张伟 --IS_COLLEAGUE_OF--> 李女士
    #   后果:女主人问"我同事是谁",管家答"您的同事是张伟" —— 串台。
    #
    # 有运行时上下文 → 用它(客观、不会错)。
    # 没有(单测 / 非对话场景)→ 退回 LLM 传的值(老行为)。
    ctx_speaker = get_current_speaker()
    if ctx_speaker:
        if ctx_speaker != speaker:
            logger.warning(
                "resolve_person.speaker_override llm_speaker=%s ctx_speaker=%s "
                "—— 以运行时上下文为准",
                speaker, ctx_speaker,
            )
        speaker = ctx_speaker

    if not speaker:
        return {"status": "error", "message": "speaker 不能为空"}

    # ⚠️ **不能拿"自己"当对方** —— display_name 必须是**另一个人**。
    #
    # 🆕 2026-12-04 探针实测:LLM 会把 speaker 自己的名字/自称传进来
    # (``display_name="我"``)。后果是:
    #   - 建出 ``person:<speaker>`` 节点并给它写上**别人的关系**
    #   - 甚至覆盖掉说话人节点的真实名字(方案 A 刚换上的显示名
    #     被"我"顶掉)→ 图里说话人节点又叫回"我"
    #   - fact 变成"我是我认识的"这种废话
    #
    # 所以这里直接拒绝 —— 说话人自己的关系由 LLM 抽图那条通路负责。
    if _is_self_reference(name, speaker):
        logger.warning(
            "resolve_person.reject_self_reference display_name=%s speaker=%s",
            name, speaker,
        )
        return {
            "status": "error",
            "message": (
                f"display_name 不能是说话人自己({name!r})—— "
                "请传对方(另一个人)的名字"
            ),
        }

    # 🆕 2026-12-06:**问句不产生事实** —— 门槛与 ``enroll_speaker`` 的
    # ``confirm`` 硬门槛同级(宁可漏登记,不可登记不存在的人)。
    #
    # 实测:用户问"我认识的人里有个叫陈磊的吗" → LLM 调本工具登记陈磊
    # → 图里多了一个用户从没提过的人。
    #
    # ⚠️ 问句里**提到**某人 ≠ 用户**说**了某人。
    utterance = get_current_utterance()
    if _is_question_utterance(utterance):
        logger.warning(
            "resolve_person.reject_question utterance=%r display_name=%s",
            utterance[:60], name,
        )
        return {
            "status": "error",
            "message": (
                "当前这句话是疑问句,不构成人物事实登记—— "
                "只有用户**明确说出**某人及其关系时才登记。"
                "请直接回答用户的问题,不要登记人物。"
            ),
        }

    try:
        # 目标节点的身份信息(声纹 user_id)—— 声纹命中时才有。
        # 建节点时必须带上,别把已知身份的人标成"没声纹"。
        target_user_id = ""

        # ---- 第二轮:用户已确认是哪个候选人 ----
        if candidate_node_id:
            node = _graph_store.get_node(candidate_node_id)
            if node is None:
                return {
                    "status": "error",
                    "message": f"候选节点不存在: {candidate_node_id}",
                }
            target_id = candidate_node_id
            target_user_id = node.user_id or ""
            known = True
        else:
            # ---- 第一轮:解析 / 消歧 ----
            #
            # ⚠️ **同名候选 ≠ 一定要问** —— 要区分两种情况:
            #
            # 1. 候选**已经和 speaker 有边**(或关系类型一致)→ 很可能就是同一个人
            #    (用户之前就提过"我同事张伟",现在又说"张伟帮我改个方案")
            #    → 直接复用,不再打扰用户
            # 2. 候选**和 speaker 没有边** → 可能是另一个人(同名)
            #    → 询问用户
            #
            # 不区分的话,用户每提一次"张伟"就要被问一次"是不是这个人",
            # 第二次以后就是纯噪音。
            #
            # 🆕 2026-12-03:**先查声纹档案(路径 A)**。
            # 若这个人已经录了声纹,声纹库里有他的 user_id —— 那是
            # **最权威的身份**,比"图里有几个叫张伟的"可靠得多。
            # 走路径 A 能直接拿到 ``person:spk_xxx``(他的真身节点),
            # 不需要问用户,也不会张冠李戴。
            voice_node = await _resolver.resolve_by_voice(name)
            if voice_node is not None:
                target_id = voice_node.node_id
                target_user_id = voice_node.user_id or ""
                known = True
                # 🆕 2026-12-04(方案 A):**用声纹档案里的显示名建节点**。
                #
                # 声纹档案是**最权威**的名字来源 —— 比 LLM 传进来的
                # ``display_name`` 更可靠(LLM 可能传"我"、可能漏字、
                # 可能用错称呼)。
                #
                # ⚠️ **不能用 ``voice_node.name``** —— 那可能是**库里
                # 已有节点的名字**,而那个节点的名字可能是历史遗留的
                # "我"(老数据)。用它会把正确的名字覆盖成"我",
                # 而且**永远改不回来**(下次 resolve_by_voice 走
                # "图里已有该 user_id 的节点"分支,直接返回这个坏节点)。
                #
                # 所以要从**声纹档案**拿名字(权威、且不受图里脏数据影响)。
                voice_display = await _voice_display_name(target_user_id)
                if voice_display and voice_display != name:
                    name = voice_display
                logger.info(
                    "resolve_person.voice_resolved name=%s node_id=%s",
                    name, target_id,
                )
            else:
                target_user_id = ""
                all_candidates = _resolver.find_candidates(name)
                reusable = _filter_reusable(all_candidates, speaker, rel)
                if reusable:
                    # 命中"同一个人" → 直接复用,不问
                    target_id = reusable[0].node_id
                    target_user_id = reusable[0].user_id or ""
                    known = True
                elif all_candidates:
                    # ⚠️ 同名但不是同一个人 → 需要向用户确认(不建边)
                    payload = [
                        {
                            "node_id": c.node_id,
                            "name": c.name,
                            "summary": c.summary,
                            "voice_bound": c.voice_bound,
                        }
                        for c in all_candidates
                    ]
                    logger.info(
                        "resolve_person.needs_confirmation name=%s candidates=%s",
                        name, len(payload),
                    )
                    return {
                        "status": "needs_confirmation",
                        "display_name": name,
                        "candidates": payload,
                        "message": (
                            f"图里已有名为'{name}'的人,请先向用户确认是哪一个。"
                        ),
                    }
                else:
                    node = await _resolver.resolve(name)
                    if node is None:
                        return {"status": "error", "message": "无法解析该人物"}
                    target_id = node.node_id
                    target_user_id = node.user_id or ""
                    known = False

        # ---- 建节点 + 建边 ----
        edge_created = await _build_edge(
            speaker=speaker,
            target_id=target_id,
            relation_type=rel,
            display_name=name,
            target_user_id=target_user_id,
        )

        target = _graph_store.get_node(target_id)
        return {
            "status": "ok",
            "person": {
                "node_id": target_id,
                "name": target.name if target else name,
                "voice_bound": bool(target.voice_bound) if target else False,
            },
            "edge_created": edge_created,
            "known": known,
        }

    except Exception as e:  # noqa: BLE001
        logger.warning("resolve_person.failed name=%s err=%s", name, e)
        return {"status": "error", "message": f"操作失败: {e}"}


#: 第一人称自称 —— 指代说话人本人
_SELF_REFERENCE_NAMES = frozenset({"我", "本人", "我自己", "咱", "俺"})


def _is_self_reference(name: str, speaker: str) -> bool:
    """判断 ``display_name`` 是不是在指代说话人自己。

    🆕 2026-12-04:LLM 偶尔会把 speaker 的自称传进 ``display_name``
    (``"我"``)—— 这时建出来的是"自己和自己的关系",而且会**覆盖掉**
    说话人节点的真实名字(方案 A 刚换上的显示名被顶回"我")。

    Args:
        name: LLM 传进来的名字。
        speaker: 说话人 user_id。

    Returns:
        True = 指代说话人自己,应该拒绝。
    """
    if not name:
        return False
    if name in _SELF_REFERENCE_NAMES:
        return True
    return bool(speaker) and name == speaker.strip()


#: 中文疑问标记(与 ``extractor._QUESTION_MARKERS`` 保持一致)
_QUESTION_MARKERS = ("吗", "呢", "?", "？")


def _is_question_utterance(text: str) -> bool:
    """判断当前这句话是不是**问句**。

    🆕 2026-12-06:实测真实缺陷(黄金用例 person_identification)

        用户问:"我认识的人里有个叫陈磊的吗"
        → LLM 调 resolve_person(display_name="陈磊", relation_type="KNOWS")
        → 图里多了一个**用户从没提过**的人:

            节点:陈磊 (summary 为空)
            边:  陈磊 --KNOWS--> 我, task_ids=[]

        用户只是**问**,不是**说** —— 问句不产生事实。

    ⚠️ 这道门槛必须在**代码**侧,不能只靠 prompt:
    LLM 会"顺手"把问句里提到的人登记进去(它觉得"用户提到了陈磊"),
    prompt 约束不住。

    判据与 ``extractor._is_question_fact`` 一致(句尾疑问标记)。

    Args:
        text: 当前话语原文。

    Returns:
        True = 这是问句,不该产生人物登记。
    """
    if not text:
        return False
    body = text.strip().rstrip("。.!！;；")
    if not body:
        return False
    if body[-1] in ("?", "？"):
        return True
    return body.endswith(("吗", "呢"))


async def _voice_display_name(user_id: str) -> str:
    """按 user_id 从**声纹档案**取显示名。

    ⚠️ 和 ``_speaker_display_name`` 的区别:
    - ``_speaker_display_name``:取**说话人**的名字(建说话人节点用)
    - ``_voice_display_name``:取**目标人物**的名字(建目标节点用)

    两者都只认**声纹档案**里的名字 —— 绝不读图里节点的名字。
    原因是图里可能残留历史脏数据(比如所有说话人节点都叫"我"),
    拿它当名字会把正确的名字覆盖成脏值,而且**改不回来**
    (下次解析直接命中那个坏节点)。

    Args:
        user_id: 声纹 user_id。

    Returns:
        显示名;查不到返回空串。
    """
    if not user_id or _resolver is None:
        return ""
    getter = getattr(_resolver, "display_name_for", None)
    if getter is None:
        return ""
    try:
        return await getter(user_id) or ""
    except Exception as e:  # noqa: BLE001
        logger.warning(
            "resolve_person.voice_display_name_failed user_id=%s err=%s",
            user_id, e,
        )
        return ""


async def _speaker_display_name(speaker: str) -> str:
    """说话人的真实显示名(查声纹档案)。

    🆕 2026-12-04(方案 A):说话人节点用真实名字,不再一律叫"我"。

    ⚠️ 所有说话人节点都叫"我" → 多用户场景下图里有一堆同名"我"
    节点 → 召回时按名字匹配会**同时命中所有说话人节点**,
    把别人的关系串台进来。

    查不到就回退成"我"(保留旧行为,总比写成 user_id 强)。
    """
    if not speaker or _resolver is None:
        return "我"
    getter = getattr(_resolver, "display_name_for", None)
    if getter is None:
        return "我"
    try:
        name = await getter(speaker)
    except Exception as e:  # noqa: BLE001
        logger.warning(
            "resolve_person.display_name_failed user_id=%s err=%s", speaker, e,
        )
        return "我"
    return name or "我"


def _filter_reusable(
    candidates: list[Any],
    speaker: str,
    relation_type: str,
) -> list[Any]:
    """从同名候选里挑出"很可能就是同一个人"的。

    判据(任一命中即认为可复用):
    1. 候选节点**已经和 speaker 有边** → 用户之前提过这个人
    2. 该边的关系类型**与本次相同** → 明显是同一个人

    为什么需要这个区分:
    - "我同事张伟" → "张伟帮我改方案" → 应该是同一个人,**复用**
    - "我同事张伟" → "客户张伟" → 可能是另一个人,**要问**

    不区分的话,用户每提一次"张伟"就要被问一次"是不是这个人",
    第二次以后就是纯噪音 —— 用户会直接忽略,机制就废了。

    Args:
        candidates: 同名候选节点列表。
        speaker: 说话人 user_id。
        relation_type: 本次要建立的关系类型。

    Returns:
        可复用的候选子集(空列表 = 都需要问用户)。
    """
    if _graph_store is None:
        return []
    reusable: list[Any] = []
    for cand in candidates:
        edges = _graph_store.find_edges_for_node(cand.node_id, only_active=True)
        for e in edges:
            if e.source_id == f"person:{speaker}" or e.target_id == f"person:{speaker}":
                # 已有 speaker 的边 —— 是同一个人
                reusable.append(cand)
                break
            if e.relation_type == relation_type:
                # 关系类型一致 —— 很可能是同一个人
                reusable.append(cand)
                break
    return reusable


async def _build_edge(    *,
    speaker: str,
    target_id: str,
    relation_type: str,
    display_name: str,
    target_user_id: str = "",
) -> bool:
    """建边(幂等)。

    Args:
        speaker: 说话人 user_id。
        target_id: 目标节点 id。
        relation_type: 关系类型。
        display_name: 目标名字(生成 fact 句用)。
        target_user_id: 目标的声纹 user_id(声纹档案命中时才有)。
            建节点时带上它,别把已知身份的人标成"没声纹"。

    Returns:
        True = 新建了边;False = 边已存在(幂等)。
    """
    from smartbutler.emotion.memory.graph.models import GraphEdge, GraphNode, make_edge_id

    # 源节点:说话人对应的节点(找不到就按 user_id 建一个)
    source = _graph_store.find_node_by_user_id(speaker)
    if source is None:
        source_id = f"person:{speaker}"
        # 🆕 2026-12-04(方案 A):用真实显示名,不要一律叫"我"。
        # 所有说话人节点都叫"我" → 多用户下召回会串台。
        # 查不到就回退成"我"(保留旧行为)。
        _graph_store.upsert_node(
            GraphNode(
                node_id=source_id,
                name=await _speaker_display_name(speaker),
                user_id=speaker,
                voice_bound=True,
            )
        )
    else:
        source_id = source.node_id
        # 🆕 老数据兜底:节点名是"我" → 顺手升级成真实显示名
        #
        # ⚠️ **别用 `display_name` 这个名字** —— 它是**函数参数**
        # (对方的名字)!这里赋值会把"对方是谁"覆盖成"说话人是谁",
        # 于是 fact 变成"我是我的同事"这种废话、节点名也被写错。
        if source.name == "我":
            speaker_name = await _speaker_display_name(speaker)
            if speaker_name and speaker_name != source.name:
                source.name = speaker_name
                _graph_store.upsert_node(source)

    # ⚠️ 目标节点必须先落库 —— 否则"边"指向一个不存在的节点,
    # 下一轮 find_candidates 就找不到它,同一个人会被当成陌生人重新建。
    #
    # 🆕 2026-12-03:**必须带上声纹信息**。走到这里说明我们已经知道
    # 这个人的 user_id(声纹档案命中)—— 如果按普通名字节点建,
    # 就丢了 ``user_id`` / ``voice_bound``,后果是:
    #   - 图里明明知道张伟是谁,却标成"没声纹的人"
    #   - 之后 ``find_node_by_user_id`` 查不到他 → 声纹识别路径失效
    target = _graph_store.get_node(target_id)
    if target is None:
        _graph_store.upsert_node(
            GraphNode(
                node_id=target_id,
                name=display_name,
                user_id=target_user_id or "",
                voice_bound=bool(target_user_id),
            )
        )

    # ⚠️ 方向必须和 LLM 抽图侧一致(见 writer._canonical_direction):
    #    - 亲属关系:「对方 --谓词--> 我」
    #    - 对称关系:按 node_id 字典序固定
    #    否则同一个关系在两条通路里是两个方向 → 两条边并存。
    src_id, tgt_id = _canonical_direction(
        relation_type, source_id, target_id, speaker,
    )

    fact = _build_fact(display_name, relation_type)
    edge_id = make_edge_id(src_id, relation_type, tgt_id)
    edge = GraphEdge(
        edge_id=edge_id,
        source_id=src_id,
        target_id=tgt_id,
        relation_type=relation_type,
        fact=fact,
        speaker=speaker,
        created_at=_now_iso(),
        task_ids=[],
    )
    return _graph_store.upsert_edge(edge)


#: 亲属类谓词 —— 方向有语义,统一存成「对方 --谓词--> 说话人」
_FAMILY_PREDICATES = frozenset({
    "IS_MOTHER_OF",
    "IS_FATHER_OF",
    "IS_PARENT_OF",
    "IS_CHILD_OF",
    "IS_SIBLING_OF",
    "IS_SPOUSE_OF",
    "IS_PARTNER_OF",
    "IS_FAMILY_OF",
})


def _canonical_direction(
    relation_type: str,
    source_id: str,
    target_id: str,
    speaker: str,
) -> tuple[str, str]:
    """边的方向归一 —— 必须和 ``writer._canonical_direction`` 一致。

    ⚠️ 两条通路(LLM 抽图 / 本 tool)必须给出**同一个方向**,
    否则同一个关系会有两条边(不同 edge_id)。

    - 对称谓词 → 按 node_id 字典序固定
    - 亲属谓词 → 「对方 --谓词--> 说话人」
    - 其他     → 原样

    🆕 2026-12-03:直接复用 writer 里的实现 —— 之前两边各写一份,
    现在 writer 那份会按 **user_id** 识别说话人(说话人节点可能是
    名字锚点形态,不是 ``person:<user_id>``)。两边必须同步。
    """
    from smartbutler.emotion.memory.graph.writer import (
        _canonical_direction as _writer_canonical,
    )

    return _writer_canonical(
        relation_type, source_id, target_id, speaker, _graph_store,
    )


def _now_iso() -> str:
    from datetime import UTC, datetime

    return datetime.now(UTC).isoformat()


# ---------------------------------------------------------------------------
# fact 句生成
# ---------------------------------------------------------------------------

# 谓词 → 中文短语(用于生成**自然语言** fact 句)
#
# 🆕 为什么不能直接拼 ``f"{name}和我的关系是{relation_type}"``(2026-12-02 修):
# 那样生成的 fact 是 "王秀英和我的关系是IS_MOTHER_OF" ——
# - 节点 summary 就是拿活跃边的 fact 拼的 → summary 变成一堆
#   "X 和我的关系是 Y"的废话,而 summary 的用途是**向用户描述这个人**
#   ("是不是这个人:张伟,我的同事,在XX公司工作?")
# - 而且这条 fact 里塞着 SCREAMING_SNAKE 常量,语义上完全冗余
#   (谓词字段已经表达了同样的信息)
#
# 所以这里生成**人话**:关系类型翻成中文短语,拼成一句完整的话。
_RELATION_PHRASES: dict[str, str] = {
    "IS_FAMILY_OF": "是我的家人",
    "IS_MOTHER_OF": "是我的母亲",
    "IS_FATHER_OF": "是我的父亲",
    "IS_PARENT_OF": "是我的父母",
    "IS_CHILD_OF": "是我的子女",
    "IS_SIBLING_OF": "是我的兄弟姐妹",
    "IS_SPOUSE_OF": "是我的配偶",
    "IS_PARTNER_OF": "是我的伴侣",
    "IS_FRIEND_OF": "是我的朋友",
    "KNOWS": "是我认识的人",
    "WORKS_WITH": "是我的同事",
    "REPORTS_TO": "是我的上司",
    "IS_COLLEAGUE_OF": "是我的同事",
    "MANAGES": "是我的下属",
}


def _build_fact(display_name: str, relation_type: str) -> str:
    """生成自然语言的 fact 句。

    Args:
        display_name: 对方名字。
        relation_type: 关系类型(大写下划线)。

    Returns:
        一句完整的中文事实句,如 "王秀英是我的母亲"。
    """
    phrase = _RELATION_PHRASES.get(relation_type)
    if phrase is None:
        # 未知谓词:不暴露 SCREAMING_SNAKE 常量,降级成中性描述
        return f"{display_name}和我有关系"
    return f"{display_name}{phrase}"


__all__ = [
    "clear_graph_dependencies",
    "resolve_person",
    "set_graph_dependencies",
]
