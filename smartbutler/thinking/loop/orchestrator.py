"""ButlerOrchestrator —— 面向业务的高层 API。

职责:
1. 集成 ``ButlerPromptBuilder`` + ``ButlerGraphBuilder`` + ToolRegistry + AgentManager。
2. 暴露简单 ``ainvoke(user_input) -> str`` 接口,业务方不用关心 LangGraph 细节。
3. 支持 skill_prompt_snippets 注入(Phase 5 占位,Phase 4 接 list[str])。
4. 支持 per-call config 覆盖(temperature / max_iterations 等)。
5. **Phase 5+**:暴露 ``proactive_tick(event) -> ProactiveResult`` 主动循环入口
   (参考 ADR-009)。

设计原则(参考 TECHNICAL_DESIGN.md §3.2.5):
- **业务层零 LangChain**: 业务方只看到 ``ainvoke`` / ``astream`` / ``proactive_tick``,
  不 import ``StateGraph`` / ``ToolNode``。
- **可单测**: orchestrator 接受 ``ButlerGraphBuilder`` 注入,
  单测里换成 mock 编译图。
- **可演进**: Phase 5/6 在这里追加 Skill / Personality 注入,不动 Graph。
- **Proactive 不污染 Reactive** (ADR-009 §5.9.7):
  ``ainvoke()`` 签名零修改(新增可选参数 ``enable_advice``),
  ``proactive_tick()`` 是新方法,两条入口独立。
"""
from __future__ import annotations

from collections.abc import AsyncIterator, Sequence
from datetime import UTC, datetime
from typing import Any

import structlog
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage

from smartbutler.agents.manager.manager import AgentManager
from smartbutler.capabilities.llm.base import BaseLLM
from smartbutler.capabilities.llm.langgraph_adapter import ButlerChatModelAdapter
from smartbutler.capabilities.tools.registry import ToolRegistry
from smartbutler.context.speaker_context import (
    reset_current_speaker,
    reset_current_utterance,
    set_current_speaker,
    set_current_utterance,
)
from smartbutler.events.core.event import BaseEvent
from smartbutler.thinking.loop.graph import ButlerGraphBuilder
from smartbutler.thinking.loop.nodes.decide import (
    reset_user_name_resolver,
    set_user_name_resolver,
)
from smartbutler.thinking.loop.proactive_loop import ProactiveLoop
from smartbutler.thinking.loop.state import (
    DEFAULT_MAX_ITERATIONS,
    ButlerState,
)
from smartbutler.thinking.proactive import ProactiveReasoning, ProactiveResult
from smartbutler.thinking.prompt.builder import ButlerPromptBuilder
from smartbutler.thinking.skills.runtime import SkillRuntime

_logger = structlog.get_logger(__name__)

# Reactive → Proactive 内部调用的规则触发模式(参考 ADR-009 §5.9.6)
# Phase 5 简化:字符串前缀匹配,后续可换 LLM 判定
_PROACTIVE_TRIGGER_PREFIXES: tuple[str, ...] = (
    "该吃",
    "该做",
    "该喝",
    "吃什么",
    "做什么",
    "喝什么",
    "怎么办",
    "我该",
)


def _should_request_proactive(user_msg: str) -> bool:
    """Reactive 链尾是否应该追加 Proactive 建议(参考 ADR-009 §5.9.6)。

    规则(不调 LLM,避免开销):
    - 用户消息以"该吃/该做/吃什么/怎么办"等开头 → 触发
    - 其他 → 不触发

    Phase 6 emotion 上线后,这里可升级为 Persona 驱动判断。
    """
    if not user_msg or not user_msg.strip():
        return False
    msg = user_msg.strip()
    return any(msg.startswith(prefix) for prefix in _PROACTIVE_TRIGGER_PREFIXES)


class ButlerOrchestrator:
    """管家编排器:面向业务的高层 API。

    用法::

        llm = create_llm(load_llm_settings())
        orch = ButlerOrchestrator(llm=llm)
        answer = await orch.ainvoke("现在北京时间几点?")
        print(answer)

    默认行为:
    - 从 ``ToolRegistry.get_default()`` 收集 global tool,
      再从 ``AgentManager.get_default()`` 收集 delegate tool。
    - 用 ``ButlerPromptBuilder`` 拼 system prompt。
    - 启动时一次性 build graph(避免每次调用重复编译)。
    """

    def __init__(
        self,
        *,
        llm: BaseLLM,
        tool_registry: ToolRegistry | None = None,
        agent_manager: AgentManager | None = None,
        llm_settings: Any = None,
        graph_builder: ButlerGraphBuilder | None = None,
        proactive_reasoning: ProactiveReasoning | None = None,
        enable_proactive_advice: bool = False,
        skill_runtime: SkillRuntime | None = None,
        memory_facade: Any | None = None,
        short_term: Any | None = None,
        personality: Any | None = None,
    ) -> None:
        """构造 orchestrator。

        Args:
            llm: Phase 1 ``BaseLLM`` 实例(必填,双后端兼容)。
            tool_registry: 工具注册表,默认 ``ToolRegistry.get_default()``。
            agent_manager: Sub-Agent 管理器,默认 ``AgentManager.get_default()``。
            llm_settings: 可选,用于构造 ``ButlerChatModelAdapter`` 时读 model/api_key/base_url。
                允许 None,此时会从 ``llm`` 实例反射。
            graph_builder: 可选,注入自定义 builder(测试用)。
            proactive_reasoning: 🆕 Phase 5+,主动循环的触发判断逻辑。
                None → ProactiveLoop 内部默认 ``RuleBasedProactiveReasoning``。
            enable_proactive_advice: 🆕 Phase 5+,是否在 ``ainvoke`` 链尾追加
                Proactive 主动建议。**默认 False**——保持现有 e2e 测试零修改。
                调成 True 后,Reactive 链尾会按规则触发 Proactive 建议追加。
            skill_runtime: 🆕 Phase 5,Skill 子系统运行时句柄。
                注入后,管家自动获得 6 个文件工具(read_file/write_file/edit_file/
                delete_file/ls/grep/glob)+ skill list 注入 system prompt。
                None → 不注入 skill 能力(老行为,零影响)。
            memory_facade: 🆕 Phase 6.2 P0,``MemoryFacade`` 实例(thinking 接入层)。
                注入后,管家在 ``decide_node`` 召回相关历史并注入 system prompt。
                None → 不注入 memory 能力(老行为,零影响)。
            short_term: 🆕 Phase 6.2 P0,``ShortTermMemory`` 实例。
                注入后,LangGraph checkpointer 改用 SqliteSaver,重启不丢短期上下文。
                None → 用默认 InMemorySaver(重启即丢,Phase 6.2 P0 前行为)。
            personality: 🆕 Phase 6.6,``Personality`` 实例(见 ``emotion/personality/traits.py``)。
                注入后,管家 system prompt 改用 Personality 渲染(含 trait 数值 + 行为准则),
                不再使用内置 ``_BUTLER_PERSONA``。
                None → 不注入 personality(老行为,走内置默认人设,零影响)。
        """
        self._llm = llm
        self._tool_registry = tool_registry or ToolRegistry.get_default()
        self._agent_manager = agent_manager or AgentManager.get_default()
        self._llm_settings = llm_settings
        self._graph_builder_factory = graph_builder or ButlerGraphBuilder()

        # 工具 + agent 视图缓存
        self._all_tools: list[Any] = []
        self._skill_prompt_snippets: list[str] = []
        self._compiled: Any = None  # CompiledStateGraph,首次 ainvoke 时 lazy 构建
        self._chat_adapter: ButlerChatModelAdapter | None = None

        # Phase 5+: Proactive 主动循环
        self._proactive_reasoning = proactive_reasoning
        self._proactive_loop: ProactiveLoop | None = None  # 懒构建
        self._enable_proactive_advice = enable_proactive_advice

        # Phase 5+: Skill 子系统
        self._skill_runtime = skill_runtime
        if skill_runtime is not None:
            # 注册 6 个文件工具到 default registry(幂等)
            from smartbutler.capabilities.tools.types import ToolAlreadyRegisteredError

            for tool in skill_runtime.build_file_tools():
                try:
                    self._tool_registry.register(tool)
                except ToolAlreadyRegisteredError:
                    # 单测 / 重入场景:跳过
                    pass

        # Phase 6.2 P0: Memory 接入层
        self._memory_facade = memory_facade
        self._current_memory_block: str = ""  # 每次 ainvoke 时刷新
        # 🆕 2026-11-02: 记忆系统句柄(由 attach_memory_system 注入)
        self._memory_system: Any = None

        # Phase 6.2 P0: Short-term memory checkpointer(SqliteSaver)
        self._short_term = short_term
        self._short_term_saver_cache: Any | None = None  # 缓存已初始化的 saver 实例

        # Phase 6.4 P1: 当前对话用户(由 ainvoke/astream 设置,build graph 时注入 prompt)
        self._current_user_id: str = ""
        # 🆕 2026-12-05: 当前用户的**显示名**(如"李女士")。
        #
        # 为什么需要:记忆块每条前缀是 `- **[李女士 说]** ...`,
        # 用的是**显示名**。如果 prompt 里只给 user_id("u_female"),
        # LLM 对不上前缀 → 把别人的记忆当成当前用户的。
        #
        # 实测踩到的真实缺陷:妻子问"我同事是谁",管家把丈夫说的
        # "我同事是张伟"当成了她自己的 —— 跨说话人串台。
        self._current_user_name: str = ""

        # Phase 6.6: Personality(由 loader 解析 personality.md 注入,或 None 走默认人设)
        self._personality = personality
        # 缓存 Personality 渲染结果(避免每次 _build_graph_builder 都重渲染)
        self._current_personality_block: str = ""

    # ---------- 记忆系统注入(2026-11-02) ----------

    @property
    def memory_system(self) -> Any:
        """已装配的记忆系统句柄(None = 未注入)。

        供 :class:`~smartbutler.server.runtime.ButlerServer` 在优雅关停时
        停掉 task judge 后台调度器。
        """
        return self._memory_system

    def attach_memory_system(self, memory_system: Any) -> None:
        """注入已装配好的记忆系统。

        🆕 2026-11-02。装配逻辑在
        :mod:`smartbutler.emotion.memory.wiring` 里,这里只负责把它
        接进 thinking 层。

        做什么:
        1. ``_memory_facade`` —— 召回 + 注入 prompt
        2. ``_short_term``  —— LangGraph checkpointer(重启不丢短期上下文)
        3. 标记 graph 需要重建(system prompt 会带上记忆块)

        Args:
            memory_system: :class:`~smartbutler.emotion.memory.wiring.MemorySystem`。
        """
        if memory_system is None:
            return
        self._memory_system = memory_system
        facade = getattr(memory_system, "facade", None)
        if facade is not None:
            self._memory_facade = facade
        short_term = getattr(memory_system, "short_term", None)
        if short_term is not None:
            self._short_term = short_term
        # system prompt 需要重建(记忆块要重新注入)
        self._compiled = None
        _logger.info(
            "orchestrator.attach_memory_system",
            facade=facade is not None, short_term=short_term is not None,
        )

    # ---------- Skill 注入(Phase 5 占位) ----------

    def add_skill_prompt_snippet(self, snippet: str) -> None:
        """Phase 5 入口:由 SkillRuntime 调用,把 Skill body 追加进 system prompt。

        Phase 4 用法::

            orch.add_skill_prompt_snippet("# pdf-summary\\n...步骤...")
        """
        if not snippet or not snippet.strip():
            return
        self._skill_prompt_snippets.append(snippet.strip())
        # 标记需要重建 graph
        self._compiled = None

    def clear_skill_prompt_snippets(self) -> None:
        self._skill_prompt_snippets.clear()
        self._compiled = None

    # ---------- 工具视图 ----------

    def _collect_tools(self) -> list[Any]:
        """收集所有可用工具:管家可见 tool + Sub-Agent delegate tool。

        返回值已是 LangChain ``StructuredTool`` 列表(统一形态),
        不暴露内部 ``BaseTool`` / ``FunctionTool``。

        范围说明(2026-10-09 改):
        之前用 get_global() 只拿 scope=GLOBAL/COMMON 的 tool,
        会漏掉 BUTLER scope 的 tool(如 reload_skills)。
        改成 get_butler() → 覆盖 GLOBAL + COMMON + BUTLER + SKILL,
        排除 AGENT(子 agent 私有,管家通过 delegate_to_* 调用)。
        """
        from smartbutler.capabilities.tools.langchain_adapter import collect_langchain_tools

        # 1. 管家可见的普通 tool:BaseTool → StructuredTool
        tools: list[Any] = collect_langchain_tools(
            list(self._tool_registry.get_butler()),
        )
        # 2. Sub-Agent delegate tool:BaseAgent.to_langchain_tool() 直接返回 StructuredTool
        tools.extend(self._agent_manager.get_delegate_tools())
        return tools

    # ---------- Phase 6.2 P0 : Memory 注入 ----------

    def _build_memory_block_sync(self) -> str:
        """读缓存的 ``_current_memory_block``。

        缓存由 ``ainvoke`` 在调 LLM 前用 ``format_for_prompt`` 刷新。
        任何失败/无 facade → 返回空字符串(thinking 继续工作)。
        """
        if self._memory_facade is None:
            return ""
        return self._current_memory_block or ""

    # ---------- Phase 6.6 : Personality 注入 ----------

    def _user_name_resolver(self):
        """返回一个 ``user_id → 显示名`` 的同步解析器。

        🆕 2026-12-05:给 decide_node 的**指代改写**用。

        为什么需要:历史里别人的发言写着"我同事张伟"、管家回复写着
        "您的同事" —— 这些第二人称对**提问者**就是错的。

        全局记忆原则下**不能**把别人的发言从历史里切掉,那等于按人隔离。
        正确做法是把指代换成具体人名("张先生的同事")—— 信息全在,
        但不会被误读成"您的"。

        解析器来自 memory_facade 的 ``_name_resolver``(声纹库 display_name),
        与记忆块前缀 ``- **[李女士 说]** ...`` 用的是同一套名字,
        所以 LLM 能把改写后的文本和记忆块对上。

        Returns:
            解析器 callable,或 None(拿不到就不改写)。
        """
        facade = self._memory_facade
        if facade is None:
            return None
        return getattr(facade, "_name_resolver", None)

    def _resolve_current_user_name(self) -> str:
        """解析当前用户的显示名(用于记忆前缀对齐)。

        ⚠️ **为什么必须有**:记忆块里每条是 ``- **[李女士 说]** ...``,
        用的是**显示名**。prompt 里如果只有 user_id("u_female"),
        LLM 对不上前缀 → 把别人的记忆当成当前用户的。

        实测踩到的真实缺陷:妻子问"我同事是谁",管家把丈夫说的
        "我同事是张伟"当成她自己的 —— 跨说话人串台。

        解析顺序:
        1. 记忆 facade 的 ``_name_resolver``(声纹档案库)
        2. 拿不到 → 空串(退回只给 user_id,老行为)

        Returns:
            显示名;拿不到返回 ""。
        """
        if not self._current_user_id:
            return ""
        if self._current_user_name:
            return self._current_user_name
        facade = self._memory_facade
        if facade is None:
            return ""
        resolver = getattr(facade, "_name_resolver", None)
        if resolver is None:
            return ""
        try:
            name = resolver(self._current_user_id)
        except Exception as e:  # noqa: BLE001
            _logger.debug("orchestrator.name_resolver_failed err=%s", e)
            return ""
        return str(name) if name else ""

    def _build_personality_block_sync(self) -> str:
        """Phase 6.6:把 Personality 渲染成 system prompt 片段。

        - ``self._personality is None`` → 返空字符串(走 ButlerPromptBuilder 内置默认人设)
        - 有 Personality → 调 ``render_persona_block`` 渲染

        渲染失败(序列化错之类)→ 返空字符串,管家继续工作(降级闭合)。
        """
        if self._personality is None:
            return ""
        if self._current_personality_block:
            return self._current_personality_block
        try:
            from smartbutler.emotion.personality.injector import render_persona_block
            self._current_personality_block = render_persona_block(self._personality)
            return self._current_personality_block
        except Exception as e:  # noqa: BLE001
            _logger.exception(
                "orchestrator.personality_render_failed", error=str(e),
            )
            return ""

    def reload_personality(self, personality: Any) -> None:
        """Phase 6.6 / 6.7:Learn 改完 Personality 后调这个,刷缓存+重建 graph。

        典型用法::

            orch.reload_personality(new_personality)
            # 下次 ainvoke 会拿新的 system prompt
        """
        self._personality = personality
        self._current_personality_block = ""  # 强制重渲染
        self._compiled = None  # 强制 graph lazy rebuild

    # ---------- Graph 懒构建 ----------

    def _ensure_graph(self) -> Any:
        """首次 ainvoke / astream 时构造 graph,后续复用(同步路径)。

        仅在无 event loop 的场景下使用(如同步单测),或着 short_term 为 None 的场景。
        真实 ainvoke / astream 走 :meth:`_ensure_graph_async`。
        """
        if self._compiled is not None:
            return self._compiled
        compiled = self._build_graph_builder(saver=self._get_sync_saver())
        self._compiled = compiled.build()
        return self._compiled

    async def _ensure_graph_async(self) -> Any:
        """异步版 lazy 图构建(Phase 6.2 P0)。

        与 :meth:`_ensure_graph` 的区别:
        - 短记忆用 ``get_async_saver()`` 拿到 ``AsyncSqliteSaver``(LangGraph async 路径唯一
          可用的 saver,同步 ``SqliteSaver.aget_tuple`` 会抛 ``NotImplementedError``)。
        - 缓存到 ``self._short_term_saver_cache``,避免每次 ``ainvoke`` 都重建 saver。
        """
        if self._compiled is not None:
            # 已有 compiled —— 但要确认它绑定的是 async saver(避免 sync 路径污染)。
            cache = self._short_term_saver_cache
            if cache is None or hasattr(cache, "aget_tuple"):
                return self._compiled
            # 否则:缓存的 compiled 绑了 sync saver,需要重建
        saver = await self._get_async_saver()
        compiled = self._build_graph_builder(saver=saver)
        self._compiled = compiled.build()
        return self._compiled

    def _get_sync_saver(self) -> Any | None:
        """同步 saver 获取器。short_term 为 None 时返回 None,走 InMemorySaver。"""
        if self._short_term is None:
            return None
        if self._short_term_saver_cache is None:
            self._short_term_saver_cache = self._short_term.get_sync_saver()
        return self._short_term_saver_cache

    async def _get_async_saver(self) -> Any | None:
        """异步 saver 获取器(Phase 6.2 P0)。

        防御性:如果缓存里是同步 ``SqliteSaver``(同步路径留下的脏数据),
        重新走 ``get_async_saver()`` 拿异步版本,否则 ainvoke 会撞
        ``NotImplementedError``。
        """
        if self._short_term is None:
            return None
        cache = self._short_term_saver_cache
        # AsyncSqliteSaver 有 aget_tuple / aput;同步 SqliteSaver 没有。
        if cache is not None and hasattr(cache, "aget_tuple"):
            return cache
        if cache is not None and not hasattr(cache, "aget_tuple"):
            # 同步缓存(可能是同步路径留下的,或是 InMemorySaver 之外的 sync 类)
            # 重置,走 async 路径
            self._short_term_saver_cache = None
            await self._short_term.aclose()  # 释放旧 held(若有)
        self._short_term_saver_cache = await self._short_term.get_async_saver()
        return self._short_term_saver_cache

    def _build_graph_builder(self, *, saver: Any | None = None) -> Any:
        """构造 graph builder,统一 LLM 装配 + 工具收集 + prompt 拼装。

        Args:
            saver: 已实例化的 checkpointer(同步或异步),None → 走 InMemorySaver。
                同步路径传 ``self._get_sync_saver()`` 的结果,异步路径传
                ``await self._get_async_saver()`` 的结果。
        """
        # 1. 构造 LangChain 适配器
        self._chat_adapter = self._make_chat_adapter()
        # 2. 收集工具
        self._all_tools = self._collect_tools()
        # 🐛 2026-11-01 加日志:管家实际能看到的工具清单。
        #
        # 为什么必须打:工具"注册了但 LLM 看不见"是**静默失效** ——
        # registry 里有 3 个,get_butler() 只返回 2 个,不报错不告警,
        # 表现只是 LLM 从不调用那个工具。之前只有 tool_count=2 这个数字,
        # 没有名字列表,对不上账根本看不出来。
        #
        # 有了这行日志,"enroll_speaker 消失了"会变成一眼可见。
        _logger.info(
            "orchestrator.visible_tools",
            count=len(self._all_tools),
            names=[getattr(t, "name", str(t)) for t in self._all_tools],
        )
        # 3. 拼 system prompt(含 skill list 注入 + memory 注入)
        skill_snippets = list(self._skill_prompt_snippets)
        if self._skill_runtime is not None:
            skill_list_prompt = self._skill_runtime.render_prompt_snippet()
            if skill_list_prompt:
                skill_snippets.append(skill_list_prompt)
        # 3a. 🆕 Phase 6.2 P0: 召回相关历史并格式化为 system prompt 片段
        memory_block = self._build_memory_block_sync()
        # 3b. 🆕 Phase 6.6: 把 Personality 渲染成 system prompt 片段(覆盖默认人设)
        personality_block = self._build_personality_block_sync()
        system_prompt = ButlerPromptBuilder().build(
            tool_specs=self._all_tools,
            skill_prompt_snippets=skill_snippets,
            memory_block=memory_block,
            personality_block=personality_block,
            current_user_id=self._current_user_id,
            current_user_name=self._current_user_name,
        )
        compiled = (
            self._graph_builder_factory.with_llm(self._chat_adapter)
            .with_tools(self._all_tools)
            .with_system_prompt(system_prompt)
            .with_max_iterations(DEFAULT_MAX_ITERATIONS)
        )
        if saver is not None:
            compiled = compiled.with_checkpointer(saver)
        return compiled

    def _make_chat_adapter(self) -> ButlerChatModelAdapter:
        """从 ``BaseLLM`` + settings 构造 ``ButlerChatModelAdapter``。

        Provider 字段映射(``LLMSettings`` 按 provider 拆开存,这里统一抽到通用字段):
        - openai_*  →  api_key / base_url
        - anthropic_*  →  暂不映射(Phase 4 优先支持 OpenAI 协议)
        - ollama_*  →  暂不映射
        """
        settings = self._llm_settings
        if settings is None:
            # 反射:从 LLM 实例拿 settings
            settings = self._reflect_settings_from_llm()

        # 解析 api_key / base_url:按 provider 选对应字段,缺则报错
        provider = getattr(settings, "provider", "openai")
        if provider == "openai":
            api_key = getattr(settings, "openai_api_key", None)
            base_url = getattr(settings, "openai_base_url", None) or "https://api.openai.com/v1"
        else:
            # Phase 4 暂不支持非 openai 协议
            msg = (
                f"ButlerOrchestrator 当前只支持 openai 协议 provider,"
                f"收到 provider={provider!r}。Phase 4 仅做 Phase 4 范围,"
                f"多 provider 适配留到后续阶段。"
            )
            raise NotImplementedError(msg)

        if not api_key:
            msg = (
                f"未配置 {provider} api_key(LLMSettings.{provider}_api_key)。"
                "请在 .env 里设 SMARTBUTLER_LLM_OPENAI_API_KEY 等。"
            )
            raise ValueError(msg)

        return ButlerChatModelAdapter(
            base_llm=self._llm,
            api_key=api_key,
            base_url=base_url,
            model=getattr(settings, "model", "gpt-4o-mini"),
            temperature=getattr(settings, "temperature", 0.7) or 0.7,
            max_tokens=getattr(settings, "max_tokens", None),
            timeout=getattr(settings, "timeout", 60.0) or 60.0,
            max_retries=getattr(settings, "max_retries", 2) or 2,
        )

    def _reflect_settings_from_llm(self) -> Any:
        """从 ``BaseLLM`` 实例反射出 settings(LangChainLLMAdapter 一定有 _settings 字段)。"""
        for attr in ("_settings", "settings"):
            s = getattr(self._llm, attr, None)
            if s is not None:
                return s
        msg = (
            "ButlerOrchestrator 无法反射 LLM settings。"
            "请显式传 llm_settings=...,或在 BaseLLM 子类上加 _settings 属性。"
        )
        raise RuntimeError(msg)

    # ---------- 高层 API ----------

    async def ainvoke(
        self,
        user_input: str,
        *,
        user_id: str = "user",
        session_id: str = "default",
        parent_agent: str = "user",
        enable_advice: bool | None = None,
        spoken_at: datetime | None = None,
        speakers: list[Any] | None = None,
    ) -> str:
        """同步阻塞调用,返回最终回复的 content 字符串。

        Args:
            user_input: 用户消息文本。
            user_id: 用户 ID(透传到 state)。
                7.6 声纹扩展:每轮 ainvoke 一个 user 在说话(单值 user_id),
                多 user 场景(TOTHINK 1.1)通过多轮 ainvoke 切换 user_id。
            session_id: 会话 ID(checkpointer 用)。
            parent_agent: 父调用方标识(默认 ``"user"``)。
            enable_advice: 🆕 本次调用是否允许追加 Proactive 建议。
                ``None`` → 用构造时的 ``enable_proactive_advice`` 默认值;
                ``True/False`` → 显式覆盖。
            spoken_at: 🆕 Phase 6.4 P1,本条 user 消息的实际发生时间(ISO 8601)。
                None → 用当下 UTC(默认行为)。传进来的目的是让"管家事后回灌
                历史消息"也能正确标时间。**写入 ``HumanMessage.additional_kwargs['spoken_at']``**,
                TaskSegmenter / 抽取器据此拼"who/when"。
            speakers: 🆕 7.6 声纹扩展(2026-10-15),本轮的声纹识别结果
                (VoiceEvent.speakers 的 list[SpeakerInfo])。落 ``additional_kwargs["speakers"]``,
                SqliteSaver 持久化,Sub-Agent / 记忆系统 / Phase 8 情绪治理消费。
                7.5 阶段:不传 = None(协议占位,7.6 真正声纹模型启动时由 VoiceAdapter 注入)。

        Returns:
            最终回复文本(可能包含 Proactive 追加的建议)。
        """
        if not user_input or not user_input.strip():
            return ""

        # 🆕 Phase 6.4 P1: 刷 memory_block + 记录当前 user_id
        if self._memory_facade is not None:
            try:
                from smartbutler.emotion.memory.facade import MemoryContext

                # 🆕 2026-11-02: source = 当前说话人 user_id
                #
                # 归属链路:voiceprint → user_id → ctx.source → `source:` tag。
                # 召回侧**不按** source 过滤(全局召回 + 归属标注),
                # 这个 tag 的作用是让 CLI / 人工排查能按人翻查。
                ctx = MemoryContext(
                    user_id=user_id,
                    source=user_id or "",
                    session_id=session_id,
                )
                _logger.info(
                    "orchestrator.ainvoke memory_block_refresh",
                    user=user_id, session=session_id,
                )
                self._current_memory_block = await self._memory_facade.format_for_prompt(
                    query=user_input.strip(), ctx=ctx, k=5, max_chars=2000,
                )
                _logger.info(
                    "orchestrator.ainvoke memory_block_ready",
                    length=len(self._current_memory_block),
                )
                # 缓存失效:让 _ensure_graph_async 重新拼 system_prompt
                self._compiled = None
            except Exception as e:  # noqa: BLE001
                _logger.exception("orchestrator.ainvoke memory_block_failed", error=str(e))
                self._current_memory_block = ""
                # 缓存不变,无需重建
        # 🆕 Phase 6.4 P1: 记录当前 user_id(供 _build_graph_builder 注入 session context)
        self._current_user_id = user_id
        # 🆕 2026-12-05: 解析显示名(记忆前缀用显示名,得对上才能分清谁说的)
        self._current_user_name = self._resolve_current_user_name()

        compiled = await self._ensure_graph_async()
        # 🆕 Phase 6.4 P1: per-message metadata — 写进 additional_kwargs
        # SqliteSaver 落盘时透传,TaskSegmenter / 抽取器据此拼"who/when"
        effective_spoken_at = spoken_at or datetime.now(UTC)
        # 🆕 7.6 声纹扩展:speakers 转 dict 存 HumanMessage.additional_kwargs
        # Pydantic BaseModel 需 .model_dump() 转可序列化 dict
        speakers_dicts: list[dict[str, Any]] | None = None
        if speakers:
            speakers_dicts = [
                sp.model_dump() if hasattr(sp, "model_dump") else dict(sp)
                for sp in speakers
            ]
        human_kwargs: dict[str, Any] = {
            "user_id": user_id,
            "spoken_at": effective_spoken_at.isoformat(),
        }
        if speakers_dicts is not None:
            human_kwargs["speakers"] = speakers_dicts
        # 🆕 2026-11-01: 解析本轮说话人的可读姓名(声纹库 display_name)。
        current_user_name = self._resolve_user_name(speakers)
        initial_state: ButlerState = {
            "messages": [HumanMessage(content=user_input.strip(), additional_kwargs=human_kwargs)],
            "user_id": user_id,
            "session_id": session_id,
            "parent_agent": parent_agent,
            "skill_prompt_snippets": list(self._skill_prompt_snippets),
            "iteration_count": 0,
            "max_iterations": DEFAULT_MAX_ITERATIONS,
            # 🆕 每轮动态注入 —— decide_node 据此渲染"当前会话上下文"
            "current_user_id": user_id,
            "current_user_name": current_user_name,
        }
        config: dict[str, Any] = {"configurable": {"thread_id": session_id}}
        # 🆕 2026-12-05: 设置**运行时说话人上下文**。
        #
        # 工具(如 resolve_person)需要知道"现在是谁在说话" ——
        # 这是**客观事实**(声纹识别出的 user_id),不该让 LLM 填。
        #
        # 实测踩到的真实缺陷:男主人说"我同事张伟",LLM 调 resolve_person
        # 时把 speaker 填成了"u_female" → 图里多出一条假边
        # (张伟 --IS_COLLEAGUE_OF--> 李女士)→ 女主人问"我同事是谁"
        # 管家答"您的同事是张伟" —— 串台。
        #
        # 用 contextvars 而不是普通全局变量:asyncio 里并发请求不会互相串。
        speaker_token = set_current_speaker(user_id)
        # 🆕 2026-12-06: 当前话语原文 —— 让工具能判断"这次调用是不是问句触发的"
        # (见 ``resolve_person`` 的疑问句门槛)。
        utterance_token = set_current_utterance(user_input)
        # 🆕 2026-12-05: 指代改写用的名字解析器(全局记忆,不改可见性)
        name_token = set_user_name_resolver(self._user_name_resolver())
        try:
            result = await compiled.ainvoke(initial_state, config=config)
        finally:
            reset_current_speaker(speaker_token)
            reset_current_utterance(utterance_token)
            reset_user_name_resolver(name_token)
        base_answer = _extract_final_content(result)

        # 链尾挂载点:Proactive 主动建议(默认 disabled,零影响)
        effective_enable = (
            enable_advice if enable_advice is not None else self._enable_proactive_advice
        )
        if effective_enable and _should_request_proactive(user_input):
            advice = await self._request_proactive_advice(
                user_input=user_input,
                base_answer=base_answer,
                user_id=user_id,
            )
            if advice:
                return f"{base_answer}\n\n💡 {advice}"

        return base_answer

    async def astream(
        self,
        user_input: str,
        *,
        user_id: str = "user",
        session_id: str = "default",
        parent_agent: str = "user",
        spoken_at: datetime | None = None,
        speakers: list[Any] | None = None,
    ) -> AsyncIterator[BaseMessage]:
        """流式:每个 token chunk 走 ``BaseMessage``。"""
        if not user_input or not user_input.strip():
            return

        # 🆕 Phase 6.2 P0: 同 ainvoke
        if self._memory_facade is not None:
            try:
                from smartbutler.emotion.memory.facade import MemoryContext

                # 🆕 2026-11-02: source = 当前说话人 user_id(同 ainvoke)
                ctx = MemoryContext(
                    user_id=user_id,
                    source=user_id or "",
                    session_id=session_id,
                )
                self._current_memory_block = await self._memory_facade.format_for_prompt(
                    query=user_input.strip(), ctx=ctx, k=5, max_chars=2000,
                )
                _logger.info(
                    "orchestrator.astream memory_block_ready",
                    length=len(self._current_memory_block),
                )
                self._compiled = None
            except Exception as e:  # noqa: BLE001
                _logger.exception("orchestrator.astream memory_block_failed", error=str(e))
                self._current_memory_block = ""
        # 🆕 Phase 6.4 P1: 记录当前 user_id(供 _build_graph_builder 注入 session context)
        self._current_user_id = user_id
        # 🆕 2026-12-05: 解析显示名(记忆前缀用显示名,得对上才能分清谁说的)
        self._current_user_name = self._resolve_current_user_name()

        compiled = await self._ensure_graph_async()
        # 🆕 Phase 6.4 P1: per-message metadata(同 ainvoke)
        effective_spoken_at = spoken_at or datetime.now(UTC)
        # 🆕 7.6 声纹扩展(同 ainvoke):speakers 落 HumanMessage.additional_kwargs
        speakers_dicts: list[dict[str, Any]] | None = None
        if speakers:
            speakers_dicts = [
                sp.model_dump() if hasattr(sp, "model_dump") else dict(sp)
                for sp in speakers
            ]
        human_kwargs_a: dict[str, Any] = {
            "user_id": user_id,
            "spoken_at": effective_spoken_at.isoformat(),
        }
        if speakers_dicts is not None:
            human_kwargs_a["speakers"] = speakers_dicts
        # 🆕 2026-11-01: 解析本轮说话人的可读姓名(声纹库 display_name)
        current_user_name = self._resolve_user_name(speakers)
        initial_state: ButlerState = {
            "messages": [HumanMessage(content=user_input.strip(), additional_kwargs=human_kwargs_a)],
            "user_id": user_id,
            "session_id": session_id,
            "parent_agent": parent_agent,
            "skill_prompt_snippets": list(self._skill_prompt_snippets),
            "iteration_count": 0,
            "max_iterations": DEFAULT_MAX_ITERATIONS,
            # 🆕 每轮动态注入 —— decide_node 据此渲染"当前会话上下文"
            "current_user_id": user_id,
            "current_user_name": current_user_name,
        }
        config: dict[str, Any] = {"configurable": {"thread_id": session_id}}
        # 🆕 2026-12-05: 运行时说话人上下文(同 ainvoke)
        speaker_token = set_current_speaker(user_id)
        # 🆕 2026-12-06: 当前话语原文(同 ainvoke)
        utterance_token = set_current_utterance(user_input)
        # 🆕 2026-12-05: 指代改写用的名字解析器(全局记忆,不改可见性)
        name_token = set_user_name_resolver(self._user_name_resolver())
        try:
            async for event in compiled.astream(
                initial_state, config=config, stream_mode="values"
            ):
                # event 是 state 字典
                messages: Sequence[BaseMessage] = event.get("messages", [])
                if messages:
                    yield messages[-1]
        finally:
            reset_current_speaker(speaker_token)
            reset_current_utterance(utterance_token)
            reset_user_name_resolver(name_token)

    async def astream_tokens(
        self,
        user_input: str,
        *,
        user_id: str = "user",
        session_id: str = "default",
        parent_agent: str = "user",
        spoken_at: datetime | None = None,
        speakers: list[Any] | None = None,
    ) -> AsyncIterator[str]:
        """🆕 2026-11-12:token 级流式 —— 边生成边吐文本。

        ## 与 ``astream()`` 的区别

        - ``astream()``:``stream_mode="values"`` → 每次 yield 整个 state 的最后一条消息。
          也就是"**整轮回答算完了**"才 yield 一次。**没有流式收益**。
        - ``astream_tokens()``:``stream_mode="messages"`` → 每次 yield LLM 的
          **token 碎片**。首 token 到达即可开始 TTS。

        ## 为什么这对语音延迟很关键

        实测(2026-11-11):LLM 首轮从请求到完整返回约 2100ms。
        其中**首 token 到达只需 ~300~500ms** —— 剩下 1600ms 是在等
        剩余 token。

        流式把这 1600ms 变成"边等边播":第一句话说完就立刻合成音频,
        用户不用等整段回答生成完。

        ## tool 循环的处理

        ``stream_mode="messages"`` 会把 **ToolMessage** 也吐出来。
        那些是工具返回值,不是给用户听的 → 必须过滤掉,
        否则会把 ``get_current_time`` 的原始返回值念出来。

        只有 **AIMessage 的 content** 才是要播的文本。

        Yields:
            LLM 生成的文本碎片(可能是半个字)。
        """
        if not user_input or not user_input.strip():
            return

        # 🆕 2026-11-12:记忆准备逻辑与 ainvoke/astream 完全一致。
        if self._memory_facade is not None:
            try:
                from smartbutler.emotion.memory.facade import MemoryContext

                ctx = MemoryContext(
                    user_id=user_id,
                    source=user_id or "",
                    session_id=session_id,
                )
                self._current_memory_block = await self._memory_facade.format_for_prompt(
                    query=user_input.strip(), ctx=ctx, k=5, max_chars=2000,
                )
                _logger.info(
                    "orchestrator.astream_tokens memory_block_ready",
                    length=len(self._current_memory_block),
                )
                self._compiled = None
            except Exception as e:  # noqa: BLE001
                _logger.exception("orchestrator.astream_tokens memory_block_failed", error=str(e))
                self._current_memory_block = ""

        self._current_user_id = user_id
        # 🆕 2026-12-05: 解析显示名(记忆前缀用显示名,得对上才能分清谁说的)
        self._current_user_name = self._resolve_current_user_name()

        compiled = await self._ensure_graph_async()
        effective_spoken_at = spoken_at or datetime.now(UTC)
        speakers_dicts: list[dict[str, Any]] | None = None
        if speakers:
            speakers_dicts = [
                sp.model_dump() if hasattr(sp, "model_dump") else dict(sp)
                for sp in speakers
            ]
        human_kwargs_a: dict[str, Any] = {
            "user_id": user_id,
            "spoken_at": effective_spoken_at.isoformat(),
        }
        if speakers_dicts is not None:
            human_kwargs_a["speakers"] = speakers_dicts
        current_user_name = self._resolve_user_name(speakers)
        initial_state: ButlerState = {
            "messages": [HumanMessage(content=user_input.strip(), additional_kwargs=human_kwargs_a)],
            "user_id": user_id,
            "session_id": session_id,
            "parent_agent": parent_agent,
            "skill_prompt_snippets": list(self._skill_prompt_snippets),
            "iteration_count": 0,
            "max_iterations": DEFAULT_MAX_ITERATIONS,
            "current_user_id": user_id,
            "current_user_name": current_user_name,
        }
        config: dict[str, Any] = {"configurable": {"thread_id": session_id}}

        # 🆕 2026-12-05: 运行时说话人上下文(同 ainvoke)
        speaker_token = set_current_speaker(user_id)
        # 🆕 2026-12-06: 当前话语原文(同 ainvoke)
        utterance_token = set_current_utterance(user_input)
        # 🆕 2026-12-05: 指代改写用的名字解析器(全局记忆,不改可见性)
        name_token = set_user_name_resolver(self._user_name_resolver())
        try:
            async for event in compiled.astream(
                initial_state, config=config, stream_mode="messages"
            ):
                # event 形如 (message_chunk, metadata)
                if isinstance(event, tuple) and len(event) == 2:
                    message = event[0]
                else:
                    message = event

                # ⚠️ 只取 AIMessage 的 content。
                # ToolMessage(工具返回值)不能念出来。
                if not isinstance(message, AIMessage):
                    continue

                content = message.content
                if isinstance(content, str) and content:
                    yield content
                elif isinstance(content, list):
                    # 多模态 content:取其中的 text 块
                    for block in content:
                        if isinstance(block, str):
                            yield block
                        elif isinstance(block, dict) and block.get("type") == "text":
                            text = block.get("text")
                            if isinstance(text, str) and text:
                                yield text
        finally:
            reset_current_speaker(speaker_token)
            reset_current_utterance(utterance_token)
            reset_user_name_resolver(name_token)

    # ---------- Phase 5+ : Proactive 主动循环入口 ----------

    async def proactive_tick(
        self,
        event: BaseEvent,
        *,
        user_id: str | None = None,
    ) -> ProactiveResult:
        """Proactive 主动循环入口(参考 ADR-009 §5.9.4)。

        接收一个归一化后的事件,产出 ``ProactiveResult``:
        - ``acted=False`` —— 沉默
        - ``acted=True`` —— 主动推送,message 字段填推送内容

        Args:
            event: 归一化后的事件(来自 EventNormalizer)。
            user_id: 覆盖默认 user_id(默认从 event.user_id 拿)。
                🆕 7.6:event.speakers 非空时,可显式传 speakers 里 confidence 最高的 user_id。

        Returns:
            ProactiveResult(不可变,带 acted / message / urgency / silence_reason)。
        """
        effective_user_id = user_id or event.user_id
        loop = await self._get_or_build_proactive_loop(
            user_id=effective_user_id,
            session_id=f"proactive-{event.event_id}",
        )
        return await loop.tick(event)

    @staticmethod
    def _resolve_user_name(speakers: list[Any] | None) -> str:
        """从 speakers 里取本轮说话人的可读姓名(2026-11-01)。

        声纹库里有 ``display_name``(爸爸/妈妈),但 :class:`SpeakerInfo`
        只带 ``user_id`` + ``confidence`` + ``is_known``。所以这里
        从 ``user_id`` 反查 registry 拿姓名。

        拿不到就返回 "" —— decide_node 会退化成只显示 user_id。

        Args:
            speakers: 本轮声纹识别结果。

        Returns:
            姓名(如"爸爸");拿不到时返回 ""。
        """
        if not speakers:
            return ""
        sp = speakers[0]
        if not getattr(sp, "is_known", False):
            # 陌生人:没有档案,拿不到姓名
            return ""

        user_id = getattr(sp, "user_id", "")
        if not user_id:
            return ""

        # SpeakerInfo 上可能已经带了 display_name(有就用)
        direct = getattr(sp, "display_name", "")
        if direct:
            return str(direct)

        return ""

    async def _get_or_build_proactive_loop(
        self,
        *,
        user_id: str,
        session_id: str,
    ) -> ProactiveLoop:
        """懒构建 ProactiveLoop(首次调用时构造,后续复用)。"""
        if self._proactive_loop is None:
            # ProactiveLoop 需要 graph;优先用 _ensure_graph_async 出来的 compiled
            await self._ensure_graph_async()
            graph = self._compiled
            self._proactive_loop = ProactiveLoop(
                reasoning=self._proactive_reasoning,
                graph=graph,
                user_id=user_id,
                session_id=session_id,
            )
        return self._proactive_loop

    async def _request_proactive_advice(
        self,
        *,
        user_input: str,
        base_answer: str,
        user_id: str,
    ) -> str | None:
        """Reactive → Proactive 内部通道(参考 ADR-009 §5.9.6)。

        规则触发时调 ProactiveLoop 拿"主动建议"文本。
        Phase 5 占位:构造一个虚拟的 BaseEvent 给 ProactiveLoop。
        Phase 6 emotion 上线后,可基于 user_input / base_answer 拼更丰富的 context。
        """
        from datetime import UTC, datetime

        from smartbutler.events.core.event import EventPriority, EventSource

        # 构造一个虚拟的 BaseEvent 走 ProactiveLoop 触发判断
        # 注意:user/interface 不在 EventBus 里,这里是 Reactive 内部调用,
        # 所以走 ProactiveLoop 拿"主动建议"——这个 event 是合成事件。
        # Phase 5:用 DEVICE 兜底(ProactiveLoop 关心的是 payload,不是 source)。
        synthetic_event = BaseEvent(
            event_id=f"advice-{datetime.now(UTC).strftime('%Y%m%d_%H%M%S_%f')}",
            source=EventSource.DEVICE,
            topic="internal.reactive.advice_request",
            user_id=user_id,
            timestamp=datetime.now(UTC),
            priority=EventPriority.NORMAL,
            payload={"user_input": user_input, "base_answer": base_answer},
        )
        loop = await self._get_or_build_proactive_loop(
            user_id=user_id,
            session_id=f"advice-{synthetic_event.event_id}",
        )
        result = await loop.tick(synthetic_event)
        if result.acted and result.message:
            return result.message
        return None


def _extract_final_content(result: dict[str, Any]) -> str:
    """从 LangGraph 返回的 state 字典里提取最后一条 AIMessage 的 content。"""
    messages: Sequence[BaseMessage] = result.get("messages", [])
    if not messages:
        return ""
    # 反向找最后一条 AIMessage(可能有 ToolMessage 跟在其后)
    for msg in reversed(messages):
        if isinstance(msg, AIMessage):
            return msg.content if isinstance(msg.content, str) else ""
    return ""


__all__ = [
    "ButlerOrchestrator",
    "_should_request_proactive",
    "_PROACTIVE_TRIGGER_PREFIXES",
]
