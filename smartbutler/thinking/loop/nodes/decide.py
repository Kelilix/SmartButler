"""管家 LangGraph 循环节点。

设计原则（参考 TECHNICAL_DESIGN.md §3.2.5 + ADR-005）：
1. **LangGraph 原生 StateGraph + ToolNode**：不自己写 decide→invoke→collect 状态机，
   只保留一个 decide 业务节点，其余由 LangGraph 框架处理。
2. **decide_node 是唯一业务节点**：调 LLM → 产 AI message（含 tool_calls 或 final）。
3. **iteration_count 自增防御死循环**：由 decide 节点写入 state，
   should_continue 条件边据此判断是否强制结束。
"""
from __future__ import annotations

from collections.abc import Awaitable, Callable
from typing import Any

import contextvars
import structlog
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)

from smartbutler.thinking.loop.state import (
    DEFAULT_MAX_ITERATIONS,
    ButlerState,
)

_logger = structlog.get_logger(__name__)

# LLM 工厂:接受 messages+tools,返回 AIMessage。
# 由 ButlerGraphBuilder 在 build() 时注入,避免节点直接 import LangChain 客户端。
LLMCallable = Callable[[list[BaseMessage], list[Any] | None], Awaitable[AIMessage]]


def make_decide_node(
    llm_with_tools: BaseChatModel,
    *,
    system_prompt: str,
    max_iterations: int = DEFAULT_MAX_ITERATIONS,
) -> Callable[[ButlerState], Awaitable[dict[str, Any]]]:
    """工厂:返回真正的 decide_node 函数,绑定 LLM + system prompt。

    工厂模式而非闭包全局变量,便于:
    1. 单测里随便换 FakeChatModel。
    2. 多实例 ButlerGraphBuilder 各自有独立 LLM。

    Args:
        llm_with_tools: 已 bind_tools() 过的 LangChain BaseChatModel。
        system_prompt: 管家固定人设 + Skills(由 ButlerPromptBuilder.build() 产出)。
        max_iterations: 单请求 decide→tools 循环硬上限,默认 10。

    Returns:
        async decide_node(state) -> dict(state 增量)
    """

    async def decide_node(state: ButlerState) -> dict[str, Any]:  # noqa: ARG001
        """decide 节点:调 LLM,返回 AIMessage + iteration_count 自增。"""
        # iteration_count 自增(从 0 开始,首次 decide 后变 1)
        prev_count = int(state.get("iteration_count", 0))
        new_count = prev_count + 1

        # 🆕 2026-11-01: "当前会话上下文"段**每轮动态渲染**。
        #
        # 为什么不能只放在编译期的 system prompt 里:
        #   system prompt 是 build() 时拼好的,塞进闭包。而"当前在跟谁说话"
        #   是每轮变化的 —— 爸爸说完妈妈说,同一条 thread 里 user_id 一直在变。
        #   之前只改 orchestrator._current_user_id 而不重建 graph,
        #   prompt 里就停留在上一轮的值 → LLM 被告知"你在跟爸爸说话",
        #   实际是妈妈在说话。
        #
        # 现在从 state 每轮读,永远和本轮 user_id 一致。
        session_context = _render_session_context(
            current_user_id=state.get("current_user_id", ""),
            current_user_name=state.get("current_user_name", ""),
        )

        # 拼 messages:system prompt + session context + state.messages
        # state.messages 第一条通常是 user,系统 prompt 由本节点前置
        state_messages = state.get("messages", [])
        if not state_messages:
            _logger.warning("decide_node.empty_state_messages")            # 防御:不该发生(state schema 必有 messages)
            return {
                "messages": [
                    AIMessage(content="(内部错误: 输入消息为空,请重试。)"),
                ],
                "iteration_count": new_count,
            }

        # 🆕 2026-12-05: **保留所有人的对话**(全局记忆原则)
        #
        # ## 背景(这里踩过一个坑,值得记下来)
        #
        # 最初的做法是"按说话人过滤历史"—— 别人的发言整条丢掉。
        # 实测确实修好了串台(女主人不再把男主人说的"我同事张伟"
        # 当成自己的),**但那是用隔离换的正确性,违背了项目原则**:
        #
        #   > 管家是面向所有用户的单一实体,记忆池是全局的,
        #   > 不按说话人分箱。(facade.recall 的 2026-10-12 决策)
        #
        # 隔离的代价:女主人问"张伟是谁"时,管家能召回张伟的记忆、
        # 也能查到图里的张伟节点,但**看不到"张伟是谁的同事"** ——
        # 因为那句话被切掉了。全局记忆在最后一层被削平。
        #
        # ## 真正的病根
        #
        # 不是"别人的话可见",而是**指代**:
        #   男主人说:"我同事张伟是后端工程师"  ← "我"= 男主人
        #   管家答 :"张伟先生——**您的同事**"    ← "您"= 提问者(错!)
        #
        # 管家用第二人称复述时,把一个**具体的人的私域信息**
        # 固化成了**对任意提问者都成立的断言**。女主人读到就以为
        # 那是自己的同事。
        #
        # 所以修法是**改写指代**,不是**切掉内容**:
        # 管家回复里的"您" → 换成**当时那位说话人的名字**。
        # 这样女主人读到的是"张伟先生——张先生的同事" ——
        # 既看得见全部信息,又不会被误导。
        #
        # 📍 改写发生在 :func:`_rewrite_history_referents`。
        state_messages = _rewrite_history_referents(
            state_messages,
            current_user_id=state.get("current_user_id", ""),
            current_user_name=state.get("current_user_name", ""),
        )

        # system prompt 复用检测:state 不持有 system prompt,
        # 但 state_messages 第一个若已经是 SystemMessage 且内容一致就跳过
        llm_messages: list[BaseMessage] = []
        if (
            state_messages
            and isinstance(state_messages[0], SystemMessage)
            and state_messages[0].content == system_prompt
        ):
            llm_messages = list(state_messages)
        else:
            llm_messages = [SystemMessage(content=system_prompt), *state_messages]

        # 把"当前会话上下文"插在 system prompt 之后、用户消息之前。
        # ⚠️ 不能追加到 messages 末尾 —— 那会变成"用户说完话之后管家才被告知
        # 用户是谁",LLM 读到的顺序就反了。
        if session_context:
            llm_messages = [
                llm_messages[0],
                SystemMessage(content=session_context),
                *llm_messages[1:],
            ]

        # 调 LLM —— 错误回流(异常包成 AIMessage),让 LangGraph 走到 END 不再循环
        try:
            raw: BaseMessage = await llm_with_tools.ainvoke(llm_messages)
        except Exception as exc:  # noqa: BLE001
            _logger.error("decide_node.llm_failed", error=str(exc), exc_type=type(exc).__name__)
            return {
                "messages": [
                    AIMessage(content=f"(LLM 调用失败: {type(exc).__name__}: {exc})"),
                ],
                "iteration_count": new_count,
            }

        # ainvoke 返回 BaseMessage(我们故意放宽),cast 回 AIMessage 拿 tool_calls
        if not isinstance(raw, AIMessage):
            # 理论上 LangGraph chat model 一定返回 AIMessage,防御性 fallback
            ai_message = AIMessage(content=str(getattr(raw, "content", "")))
        else:
            ai_message = raw

        # 防御:超过 max_iterations 还没收敛,强制终止
        if new_count >= max_iterations and ai_message.tool_calls:
            _logger.warning(
                "decide_node.max_iterations_reached",
                iteration_count=new_count,
                max_iterations=max_iterations,
            )
            # 去掉 tool_calls,改成道歉
            ai_message = AIMessage(
                content=(
                    "抱歉,这个问题需要的步骤太多,管家已自动终止。"
                    "请换一种更简单的描述,或拆成几个小问题。"
                ),
                # 显式置空 tool_calls,LangGraph 看到空 tool_calls 会走 END
            )

        # 记录关键诊断
        _logger.info(
            "decide_node.complete",
            iteration=new_count,
            has_tool_calls=bool(ai_message.tool_calls),
            tool_count=len(ai_message.tool_calls) if ai_message.tool_calls else 0,
            content_len=len(ai_message.content or ""),
        )

        # 🆕 2026-12-05: 给管家的回复**打上说话人标记**。
        #
        # ## 为什么需要
        #
        # 管家对男主人说:"张伟先生——**您的同事**"。
        # 这句话会被存进 checkpointer,之后**女主人**也读得到。
        #
        # 全局记忆原则下我们**不丢弃**这句话(那等于隔离),
        # 但要能**改写**它里面的指代 → 必须知道它是对谁说的。
        #
        # 所以管家的话必须**带上它是对谁说的**,改写时才能把
        # "您的同事"换成"张先生的同事"。
        #
        # ## 为什么标记是客观的
        #
        # ``current_user_id`` 来自声纹识别(不是 LLM 填的),
        # 管家这一轮就是在回这个人 → 归属可靠。
        # ⚠️ 同时写 ``user_id`` 和 ``spoken_to`` —— 管家的话"属于"
        # 当前说话人,"说给"当前说话人,两者一致。
        # ⚠️ 改写时靠**消息类型**区分"用户的话"和"管家的话"
        # (管家消息两个字段都有,只看 user_id 会走错分支)。
        speaker_id = (state.get("current_user_id", "") or "").strip()
        if speaker_id and not (ai_message.additional_kwargs or {}).get("user_id"):
            ai_message.additional_kwargs["user_id"] = speaker_id
            ai_message.additional_kwargs["spoken_to"] = speaker_id

        return {
            "messages": [ai_message],
            "iteration_count": new_count,
        }

    return decide_node


def _rewrite_history_referents(
    messages: list[BaseMessage],
    *,
    current_user_id: str,
    current_user_name: str = "",
) -> list[BaseMessage]:
    """改写历史里**别人**发言中的指代(2026-12-05)。

    ## 原则: 全局记忆,**不隔离**

    管家是面向所有用户的单一实体,记忆池是全局的 —— 别人的发言
    **必须可见**(见 :meth:`MemoryFacade.recall` 的 2026-10-12 决策)。
    女主人问"张伟是谁"时,管家就该看得见男主人说过张伟。

    所以这里**不丢弃任何消息**,只做一件事:
    **把别人的发言里的第一人称,换成那个人的名字**。

    ## 为什么这是必须的

    实测缺陷(多人黄金用例 ``multi_speaker``):

        [u_male]   我同事张伟是后端工程师
        [管家]     已记下,女士。张伟先生——**您的同事**,后端工程师
        [u_female] 我同事是谁
        [管家]     **您的同事是张伟先生**   ← 串台

    病根不是"别人的话可见",而是**指代**:
    管家用第二人称复述时,把一个**具体的人的私域信息**
    ("我同事张伟")固化成了**对任意提问者都成立的断言**("您的同事")。

    换个提问者,这个断言就变成假的了。

    ## 改写规则

    - 别人的**发言**:里面的"我/我的/我们"→ 那个人(如"张先生")
    - 管家对别人的**回复**:里面的"您/你的"→ 那个人(如"张先生")
    - 管家对**当前说话人**的回复:不动(那确实是"您")
    - **当前说话人**自己的发言:不动
    - 没有归属信息的消息:不动(老数据不猜)

    改写后女主人读到的是::

        张先生同事张伟是后端工程师
        已记下,张先生。张伟先生——张先生的同事,后端工程师

    既看得见全部信息,又不会被误导。

    ⚠️ 改写只动**渲染给 LLM 的视图**,不改 checkpointer 里的原文
    (原文要留给 task 切分 / 记忆抽取 / 审计)。

    Args:
        messages: state 里的全量消息(含历史)。
        current_user_id: 本轮说话人的 user_id。
        current_user_name: 本轮说话人的显示名(如"李女士")。

    Returns:
        改写后的消息列表(**不丢任何消息**)。
    """
    if not current_user_id:
        return messages

    name_resolver = _CURRENT_USER_NAME_RESOLVER.get()
    out: list[BaseMessage] = []
    changed = 0

    for msg in messages:
        owner = _message_owner_user_id(msg)
        spoken_to = _message_spoken_to_user_id(msg)

        # ⚠️ 管家的消息 **owner 和 spoken_to 都是当前说话人**
        # (decide_node 打标时两个都写了)→ 归属要靠 **类型** 判断,
        # 不能靠 `owner or spoken_to`(那会让 assistant 永远走用户分支)。
        is_assistant = isinstance(msg, AIMessage)

        # 这条消息"是关于谁"的:
        # - 用户的话 → 说话人 owner
        # - 管家的话 → 它回复的对象 spoken_to
        holder_id = spoken_to if is_assistant else owner
        if not holder_id or holder_id == current_user_id:
            # 当前说话人的 → 不动
            out.append(msg)
            continue

        who = _display_name_for(holder_id, name_resolver)
        if not who:
            out.append(msg)
            continue

        new_text = _rewrite_referents(msg.content, who, is_assistant=is_assistant)
        if new_text != msg.content:
            changed += 1
            # ⚠️ 不改原消息(不能改 checkpointer 里的对象)→ 复制一份
            out.append(_clone_message_with_content(msg, new_text))
        else:
            out.append(msg)

    if changed:
        _logger.info(
            "decide_node.history_referents_rewritten",
            current=current_user_id,
            changed=changed,
            total=len(messages),
        )
    return out


#: 解析 user_id → 显示名 的回调(由 orchestrator 在每轮 ainvoke 时设置)。
#:
#: 用 contextvars 而不是普通全局变量 —— asyncio 里并发请求不会互相串。
_CURRENT_USER_NAME_RESOLVER: contextvars.ContextVar[Any] = contextvars.ContextVar(
    "butler_user_name_resolver", default=None,
)


def set_user_name_resolver(resolver: Any) -> contextvars.Token:
    """设置 user_id → 显示名 的解析器(返回 token,用于还原)。"""
    return _CURRENT_USER_NAME_RESOLVER.set(resolver)


def reset_user_name_resolver(token: contextvars.Token) -> None:
    """还原 user_id → 显示名 的解析器。"""
    _CURRENT_USER_NAME_RESOLVER.reset(token)


def _display_name_for(user_id: str, resolver: Any) -> str:
    """user_id → 显示名(解析失败回退到 user_id)。"""
    if not user_id:
        return ""
    if resolver is None:
        return user_id
    try:
        name = resolver(user_id)
    except Exception as e:  # noqa: BLE001
        _logger.debug("decide_node.name_resolver_failed user_id=%s err=%s", user_id, e)
        return user_id
    return name or user_id


def _rewrite_referents(text: str, who: str, *, is_assistant: bool) -> str:
    """把一段话里的指代替换成具体人名。

    Args:
        text: 原文。
        who: 替换成的人名(如"张先生")。
        is_assistant: True = 管家的话(改第二人称"您"),
            False = 用户的话(改第一人称"我")。

    Returns:
        改写后的文本(没有可改的地方就原样返回)。
    """
    if not text or not who:
        return text

    out = text
    if is_assistant:
        # 管家的话:第二人称 → 具体人名。
        # ⚠️ "您的"要变成"张先生的"而不是"张先生您的" → 先长后短。
        for marker in ("您们", "您的", "您", "你"):
            if marker in out:
                out = out.replace(marker, _with_possessive(marker, who))
        return out

    # 用户的话:第一人称 → 具体人名
    for marker in ("我们", "我的", "我"):
        if marker in out:
            out = out.replace(marker, _with_possessive(marker, who))
    return out


def _with_possessive(marker: str, who: str) -> str:
    """按需给替换结果加"的"。

    "您" → "张先生";"您的" → "张先生的";"我" → "张先生";"我的" → "张先生的"。
    """
    if marker in ("您的", "我的", "你的"):
        return f"{who}的"
    return who


def _clone_message_with_content(msg: BaseMessage, content: str) -> BaseMessage:
    """复制一条消息,只换 content(**不改原对象**)。

    ⚠️ 不能直接改原消息 —— 它躺在 checkpointer 的 state 里,
    改了会污染 task 切分 / 记忆抽取看到的原文。
    """
    kwargs = dict(getattr(msg, "additional_kwargs", None) or {})
    if isinstance(msg, AIMessage):
        return AIMessage(
            content=content,
            additional_kwargs=kwargs,
            tool_calls=list(getattr(msg, "tool_calls", None) or []),
            invalid_tool_calls=list(getattr(msg, "invalid_tool_calls", None) or []),
            response_metadata=dict(getattr(msg, "response_metadata", None) or {}),
            id=getattr(msg, "id", None),
        )
    if isinstance(msg, HumanMessage):
        return HumanMessage(
            content=content, additional_kwargs=kwargs, id=getattr(msg, "id", None),
        )
    if isinstance(msg, ToolMessage):
        return ToolMessage(
            content=content,
            tool_call_id=getattr(msg, "tool_call_id", "") or "",
            additional_kwargs=kwargs,
            id=getattr(msg, "id", None),
        )
    # 兜底:未知类型 → 尽力复制
    try:
        return msg.model_copy(update={"content": content})
    except Exception:  # noqa: BLE001
        return msg


def _message_tool_call_ids(msg: BaseMessage) -> set[str]:
    """取一条消息带出的 tool_call id 集合。

    ⚠️ LangChain 的 ``AIMessage.tool_calls`` 里存的是 **dict**
    (``{"name","args","id","type"}``),不是对象 —— 所以要用 ``.get("id")``,
    不能用 ``getattr(tc, "id")``(那样永远取不到)。

    老版本 LangChain 可能存对象 → 两种都试。
    """
    ids: set[str] = set()
    for tc in getattr(msg, "tool_calls", None) or []:
        call_id = None
        if isinstance(tc, dict):
            call_id = tc.get("id")
        else:
            call_id = getattr(tc, "id", None)
        if call_id:
            ids.add(str(call_id))
    return ids


def _message_spoken_to_user_id(msg: BaseMessage) -> str:
    """取一条消息"是对谁说的"的 user_id(取不到返回 "")。

    只有**管家**的消息有 ``additional_kwargs["spoken_to"]`` ——
    由 decide_node 在产出回复时打的标(见该处注释)。

    ⚠️ 老数据 / 工具消息没有 → 返回 "" → 保留。
    """
    kwargs = getattr(msg, "additional_kwargs", None)
    if not isinstance(kwargs, dict):
        return ""
    uid = kwargs.get("spoken_to")
    if not uid or not isinstance(uid, str):
        return ""
    return uid.strip()


def _message_owner_user_id(msg: BaseMessage) -> str:
    """取一条消息的说话人 user_id(取不到返回 "")。

    只认 ``additional_kwargs["user_id"]`` —— 那是 orchestrator 写进去的
    **客观**归属(声纹识别出的 user_id),不是 LLM 填的。

    ⚠️ 工具消息(ToolMessage)没有 user_id → 返回 "" → 保留。
    """
    kwargs = getattr(msg, "additional_kwargs", None)
    if not isinstance(kwargs, dict):
        return ""
    uid = kwargs.get("user_id")
    if not uid or not isinstance(uid, str):
        return ""
    return uid.strip()


def _render_session_context(
    *, current_user_id: str, current_user_name: str = ""
) -> str:
    """渲染"当前会话上下文"段(2026-11-01)。

    🆕 从编译期的 system prompt 挪到**每轮 state 驱动**。

    为什么:system prompt 是 build() 时拼死的,而"当前在跟谁说话"每轮都在变
    (爸爸说完妈妈说)。只改 orchestrator._current_user_id 而不重建 graph,
    prompt 里就停留在上一轮的值 —— LLM 被告知"你在跟爸爸说话",
    实际是妈妈在说话。现在每轮从 state 读,永远一致。

    Args:
        current_user_id: 本轮说话人的 user_id(如 ``speaker_xxx``)。
        current_user_name: 本轮说话人的可读姓名(如 ``"爸爸"``)。

    Returns:
        渲染后的 markdown 段;current_user_id 为空时返回 ""(不注入)。
    """
    if not current_user_id or not current_user_id.strip():
        return ""

    who = current_user_name.strip() or current_user_id
    return (
        "## 当前会话上下文\n"
        f"- 当前对话用户: **{who}** (user_id: {current_user_id})\n"
        f"- **重要**:你正在和【{who}】对话,不要把其他人说过的话当成眼前用户的身份。\n"
        "  历史记忆里每条都有 \"[xxx 说]\" 前缀,这是信息来源标记——如果前缀不是【"
        f"{who}】,那说明这条记忆是别人说的,与当前对话用户无关。"
    )


__all__ = ["make_decide_node", "LLMCallable"]
