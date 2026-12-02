"""ButlerPromptBuilder —— 管家 system prompt 组装器。

职责:
1. 拼装管家人设(PERSONA)。
2. 注入 Skill snippets(Phase 5 占位,Phase 4 接 list[str])。
3. 告知 LLM 可用工具列表(name + description,LLM 据此路由)。

不做什么:
- 不做情感层(personality / memory),那些是 Phase 6 注入。
- 不做意图识别,那是 decide 节点的事,不是 prompt 层的事。

设计原则(参考 TECHNICAL_DESIGN.md §3.2.5):
1. **零业务耦合**: 本类不知道具体 Sub-Agent / Tool,只接受 list 注入。
2. **可单测**: build() 纯函数,无副作用。
3. **可演进**: 后续 Phase 6 注入 personality / memory 时,在 PERSONA 段后面追加即可。
"""
from __future__ import annotations

from langchain_core.tools import BaseTool

# 管家固定人设 —— 简短、有性格、不啰嗦。
# 后续 Phase 6 会用 Personality 注入器动态改写,这里只保留骨架。
# 注意:当调用方传 ``personality_block`` 时,这一段被 Personality 替代(更丰富、含 trait 数值)
# —— 老行为(不传 personality_block)继续走这一段,保证现有单测零修改。
_BUTLER_PERSONA = """\
你是 SmartButler 管家,一个**有性格、有记忆、懂上下文**的智能助手。
你的目标:以最自然的方式帮用户解决问题,而不是机械地列工具。

回答原则:
1. **简洁优先**:能一句话说清就别写三段。
2. **承认不知道**:信息不足时,直接问用户,不要瞎猜。
3. **优先自己回答**:能直接答的(常识、闲聊、简单计算)就直接答,**不要**无意义调工具。
4. **工具调用要果断**:确实需要外部信息 / 操作时,选最合适的工具,一次只调一个。""".strip()

_TOOL_AWARENESS_TEMPLATE = """\
## 可用工具

你有以下工具可用。**只在确实需要时**调用:
{tool_lines}""".strip()

_SKILL_SNIPPETS_HEADER = """\
## 已加载 Skills(按需遵循)

以下 Skills 已加载,内容会指导你处理特定类型任务时该怎么做。**不是**所有任务都要用,看场景。"""

# 🆕 2026-11-01 (Phase 7.6.1): 声纹登记指引。
#
# 为什么需要:陌生人说话时,VoiceEvent 会带 "[可询问登记声纹:...]" 标记。
# LLM 必须知道:
#   1. 这个标记只是"**可以问**",不是"必须问",也不是"已采集"
#   2. 必须拿到**明确同意**才能调 enroll_speaker
#   3. 询问时顺便问出名字(否则注册进去叫"陌生人",人物表没意义)
#
# 不写这段的话,LLM 有两种典型跑偏:
#   - 看到标记就直接调工具 → 未经同意就录音(隐私问题)
#   - 永远不问 → 陌生人永远记不住
_VOICEPRINT_ENROLLMENT_GUIDE = """\
## 声纹登记(记住某个人的声音)

当用户输入里出现 `[可询问登记声纹:...]` 标记时,表示:
**当前说话人的声音是陌生的,且音频质量可用,你可以考虑记住他。**

⚠️ 这个标记**只代表"可以问"**,不代表用户已经同意,更不代表已经在录音。

### 你有两个选择

1. **忽略** —— 对方只是随口一问 / 当前对话更重要 → 正常回答,不提这件事。
   (打扰用户是很重的代价,不确定时就当没看见。)

2. **询问** —— 用**一句自然的话**问,例如:
   > "你好,方便告诉我你的名字、让我记住你的声音吗?"

   询问时**顺便问出对方的名字** —— 否则声纹建档后会一直叫"陌生人",
   人物表就没有意义了。

### 拿到回答后

系统会开一个 5 秒的确认窗口,用户的回答会以
`[声纹采集确认] ... 的回答是:"xxx"` 的形式发给你。请据此判断:

- **同意**(要 / 好 / 可以 / 行 / yes 等)→ 调用
  `enroll_speaker(display_name="对方的名字", confirm=true)`
- **拒绝**(不用 / 不要 / 算了 / no 等)→ 调用
  `decline_speaker_enrollment(user_id="对方的 user_id")`
  并礼貌回应(如"好的,那就不打扰你了")。**不要追问原因。**
- **无法判断** → 不要调用任何相关工具,继续正常对话。

⚠️ 拒绝时**必须**调 `decline_speaker_enrollment` —— 它负责记下"用户拒绝了",
这样今天系统就不会再问这个人了。不调用的话,用户会被反复打扰。

### 铁律

- 🚫 **用户未明确同意前,严禁调用 `enroll_speaker`。**
- 🚫 调用 `enroll_speaker` 时**必须**传 `confirm=true`,否则系统会拒绝采集。
- 🚫 不要在采集完成前反复调用(系统会自动注册并播报结果)。"""

# 🆕 2026-11-19 (Phase 9 C): 人物节点兜底指引。
#
# 为什么需要:LLM 默认把"我妈/我同事李雷"当成普通定语跳过，
# 图里永远没人。之前"我妈"那轮 has_tool_calls=False 就是这么漏的。
# 这段只在**有 resolve_person 工具可用时**才注入。
_PERSON_GRAPH_GUIDE = """\
## 人物登记(图记忆节点)

用户提到**任何人**（亲属称谓如"我妈/我爸"，名字如"李雷/张女士"，
泛指如"我同事/我朋友"带具体所指）时，按这套兜底走：

1. **先查图** —— 调 `resolve_person(display_name="对方称呼", relation_type="关系", speaker="当前说话人user_id")`。
   relation_type 实在判断不出就用 KNOWS，不要因为想不出谓词就不调。
2. **找到了直接用** —— 返回 ok 且 known=true，说明是老熟人，
   直接用它继续办事，不要再问"是谁"。
3. **没找到必须问** —— 返回 ok 且 known=false（新建了无声纹节点），
   或 needs_confirmation（图里有同名），必须用自然话术追问一句：
   "你说的妈妈是……？" / "是不是这个人：张伟，我的同事？"
   等用户回答后再调一次（是→带 candidate_node_id，不是→不带再调一次建区分节点）。
4. **问不到也不要空过** —— 用户不耐烦/说不清时，保留已建的无 user_id 节点
   （待以后采到声纹再挂接），不要删边、不要编造全名。
5. **声纹采集时顺带挂接** —— 问声纹名字时，先想想图里有没有同名无声纹节点，
   有就优先绑过去（调 enroll_speaker 传已知 user_id，或事后绑定），
   不要每次都新建一张皮。

### 铁律

- 🚫 **提到人必须先调 `resolve_person` 再办事**，不要跳过查图直接回正文。
- 🚫 不要编造 display_name（没听清就问，不要猜全名）。
- 🚫 needs_confirmation 时不要自己选边，必须问用户、等第二轮。"""
_SESSION_CONTEXT_TEMPLATE = """\
## 当前会话上下文
- 当前对话用户: **{current_user_id}**
- **重要**:你正在和【{current_user_id}】对话,不要把其他人说过的话当成眼前用户的身份。
  历史记忆里每条都有 "[xxx 说]" 前缀,这是信息来源标记——如果前缀不是【{current_user_id}】,
  那说明这条记忆是别人说的,与当前对话用户无关。"""


class ButlerPromptBuilder:
    """管家 system prompt 组装器。

    用法::

        builder = ButlerPromptBuilder()
        prompt = builder.build(
            tool_specs=[tool1.to_tool_spec(), tool2.to_langchain_tool()],
            skill_prompt_snippets=["# pdf-summary\\n...步骤..."],
            memory_block="## 相关历史\\n...",
            personality_block="你是「小管家」,管家的性格画像如下:...",
        )
        llm_with_tools = llm.bind_tools(tool_specs)
        # 把 prompt 作为第一条 system message 喂给 LLM
    """

    def build(
        self,
        *,
        tool_specs: list[BaseTool] | None = None,
        skill_prompt_snippets: list[str] | None = None,
        memory_block: str = "",
        personality_block: str = "",
        current_user_id: str = "",
    ) -> str:
        """组装管家 system prompt。

        Args:
            tool_specs: 可用工具列表(BaseTool 实例或 LangChain StructuredTool)。
                兼容 BaseTool(取 name/description)和 LangChain tool(也取 name/description)。
            skill_prompt_snippets: Phase 5 注入的 Skill system_prompt 片段。
            memory_block: 🆕 Phase 6.2 P0,MemoryFacade.format_for_prompt() 的输出。
                空字符串 = 拼"无相关历史";非空 = 拼"## 相关历史记忆\n{block}"。
            personality_block: 🆕 Phase 6.6,Personality 渲染出的 system prompt 片段。
                空字符串 = 用默认 ``_BUTLER_PERSONA``(老行为,零影响);
                非空 = 拼 Personality 段(覆盖默认人设,优先级最高)。
            current_user_id: 🆕 Phase 6.4 P1,当前对话用户的 user_id。
                非空时在人格段后面注入会话上下文,告知 LLM 当前在和谁对话。
                空 = 不注入(老行为向后兼容)。

        Returns:
            最终 system prompt 字符串。
        """
        # 优先级: personality_block(若非空) > _BUTLER_PERSONA
        parts: list[str] = []
        if personality_block and personality_block.strip():
            parts.append(personality_block.strip())
        else:
            parts.append(_BUTLER_PERSONA)

        if current_user_id:
            parts.append(_SESSION_CONTEXT_TEMPLATE.format(current_user_id=current_user_id))

        if tool_specs:
            parts.append(self._render_tool_awareness(tool_specs))

        # 🆕 2026-11-01 (Phase 7.6.1): 声纹登记指引。
        #
        # 只在**有 enroll_speaker 工具可用时**才注入 —— 没这个工具时
        # 讲"怎么调用它"纯属浪费 token,还会让 LLM 幻觉出工具名。
        if tool_specs and any(
            getattr(t, "name", "") == "enroll_speaker" for t in tool_specs
        ):
            parts.append(_VOICEPRINT_ENROLLMENT_GUIDE)

        # 🆕 2026-11-19 (Phase 9 C): 人物节点兜底。
        # 只在**有 resolve_person 工具可用时**才注入。
        if tool_specs and any(
            getattr(t, "name", "") == "resolve_person" for t in tool_specs
        ):
            parts.append(_PERSON_GRAPH_GUIDE)

        if memory_block:
            parts.append(f"## 相关历史记忆\n\n{memory_block.strip()}")
        else:
            parts.append("## 相关历史记忆\n\n(无相关历史)")

        if skill_prompt_snippets:
            parts.append(self._render_skill_snippets(skill_prompt_snippets))

        return "\n\n".join(parts)

    @staticmethod
    def _render_tool_awareness(tool_specs: list[BaseTool]) -> str:
        lines: list[str] = []
        for tool in tool_specs:
            name = getattr(tool, "name", "<unknown>")
            desc = (getattr(tool, "description", "") or "").strip()
            # 截断过长 description,避免 prompt 爆炸
            if len(desc) > 240:
                desc = desc[:237] + "..."
            lines.append(f"- **{name}**: {desc}")
        return _TOOL_AWARENESS_TEMPLATE.format(tool_lines="\n".join(lines))

    @staticmethod
    def _render_skill_snippets(snippets: list[str]) -> str:
        body = "\n\n---\n\n".join(s.strip() for s in snippets if s and s.strip())
        return f"{_SKILL_SNIPPETS_HEADER}\n\n{body}" if body else ""


__all__ = ["ButlerPromptBuilder"]
