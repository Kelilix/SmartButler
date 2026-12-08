"""MemoryFacade —— thinking 层唯一入口(Phase 6.2 P0 核心 + 6.3 P1 扩展)。

设计原则:
1. **thinking 只 import facade** —— 不感知底层 Embedder / Retriever / Hooks / LongTerm / Forgetting / Vacuum
2. **所有方法非阻塞 async** —— 任何环节失败快速降级,管家不崩
3. **内部统一调 MemoryHooks** —— 扩展能力的接入点
4. **source 隔离(问题 10)** —— remember 自动写 ``source:xxx`` tag,
   recall 自动按 source tag 过滤(后续 6.3 加 ``user_id`` payload 做强隔离)

关键接口:
- ``MemoryContext``: ``user_id``(可空) + ``source``(说话人) + ``session_id``(跨 thread 标识)
- ``remember()``: 存长期记忆
- ``recall()``: 召回相关记忆
- ``format_for_prompt()``: 召回 + 格式化成可注入 system prompt 的 markdown 片段
- ``consolidate()``: 6.3 触发 consolidation 升格
- ``forget()``: 6.3 主动遗忘(5 类之一)
- ``restore()``: 6.3 恢复软删除
- ``list_deleted()``: 6.3 列软删除
- ``purge_now()``: 6.3 立即物理删
- ``vacuum_stats()``: 6.3 容量统计
"""

from __future__ import annotations

import asyncio
import re
from dataclasses import dataclass
from typing import Any

from smartbutler.capabilities.embedding.base import Embedder
from smartbutler.emotion.memory.forgetting import ForgetResult
from smartbutler.emotion.memory.hooks import MemoryEventType, MemoryHooks
from smartbutler.emotion.memory.levels import (
    CATEGORY_LABELS,
    INVALIDATES_TAG,
    parse_invalid_at,
    parse_participants_tag,
    parse_spoken_at,
    parse_task_tags,
    parse_valid_at,
)
from smartbutler.emotion.memory.long_term import LongTermStore
from smartbutler.emotion.memory.retrieval import MemoryRetriever
from smartbutler.emotion.memory.temporal import (
    is_valid_at_active,
    is_valid_at_pending,
)
from smartbutler.utils.logging import get_logger

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# 🆕 Phase 9: 图通道辅助
# ---------------------------------------------------------------------------

#: 谓词 → 中文标签(给 LLM 看的关系描述)
_RELATION_LABELS: dict[str, str] = {
    "IS_FAMILY_OF": "是家人",
    "IS_MOTHER_OF": "是母亲",
    "IS_FATHER_OF": "是父亲",
    "IS_PARENT_OF": "是父母",
    "IS_CHILD_OF": "是子女",
    "IS_SIBLING_OF": "是兄弟姐妹",
    "IS_SPOUSE_OF": "是配偶",
    "IS_PARTNER_OF": "是伴侣",
    "IS_FRIEND_OF": "是朋友",
    "KNOWS": "认识",
    "WORKS_WITH": "是同事",
    "REPORTS_TO": "是上级",
    "IS_COLLEAGUE_OF": "是同事",
    "MANAGES": "是管理者",
    "RELATES_TO": "有关系",
}

#: 🆕 2026-12-07 属性键 → 中文标签(给 LLM 看的属性名)
#:
#: 从 extractor 的白名单导入,保证两处一致。
_ATTRIBUTE_LABELS: dict[str, str] = {
    "age": "年龄",
    "birthday": "生日",
    "birth_year": "出生年份",
    "gender": "性别",
    "height": "身高",
    "city": "所在城市",
    "address": "住址",
    "hometown": "家乡",
    "job": "职业",
    "company": "公司",
    "title": "职位",
    "education": "学历",
    "school": "毕业院校",
    "phone": "电话",
    "email": "邮箱",
    "hobby": "爱好",
    "dietary": "忌口",
    "allergy": "过敏",
    "health": "健康状况",
    "pet": "宠物",
    "vehicle": "车辆",
    "religion": "宗教",
    "nationality": "国籍",
}


#: 任务类别 → 中文标签(给 LLM 看的**客观分类**)
#:
#: 🆕 2026-12-05。为什么要亮出分类:
#:
#: 实测(黄金用例 task_with_chitchat)——
#:   用户:"明天出差,帮我订票" → "对了今天周几" → "帮我看看明天天气"
#:   问  :"我明天要办几件事"
#:   管家答:"两件:出差、查看明日天气"   ← **闲聊被算成一件正事**
#:
#: 召回块里三条 fact 长得一模一样(都是 `- **[主人 说]** ...`),
#: LLM 分不出"正事"和"随口一问"。但客观分类**本来就有** ——
#: 每条 fact 的 tag 里带着 ``category:booking`` / ``category:chitchat`` /
#: ``category:web_parse``(任务分类器给的)。
#:
#: ⚠️ 这里**只陈述事实**("这三条分别是 正事 / 闲聊 / 临时查询"),
#: 不下指令("所以你应该答一件")—— 怎么回答仍然由 LLM 判断。
#:
#: 📍 定义在 :data:`smartbutler.emotion.memory.levels.CATEGORY_LABELS`
#:    (短期块也要用同一份,避免两处说法不一致)。
_CATEGORY_LABELS = CATEGORY_LABELS


def _resolve_max_fact_chars() -> int | None:
    """从 :class:`MemorySettings` 读单条 fact 注入上限,0 → ``None``(不截断)。

    🆕 2026-10-12:原先是模块常量 ``_MAX_FACT_CHARS``,改读 ``.env``:
    ``SMARTBUTLER_MEMORY_MAX_FACT_CHARS``,默认 0 = 不截断
    (用户决策:召回优先于 prompt 预算,详见 :mod:`smartbutler.config.memory`)。

    读取失败(比如 pydantic_settings 不可用)→ 退化为不截断,
    保证"配置坏了也不能让记忆内容丢失"。
    """
    try:
        from smartbutler.config.memory import load_memory_settings

        value = load_memory_settings().max_fact_chars
    except Exception as e:  # noqa: BLE001
        logger.warning("facade.max_fact_chars_load_failed,按不截断处理: %s", e)
        return None
    return value or None


def _truncate_middle(text: str, limit: int | None) -> str:
    """超长文本截断:**保留首尾**,砍掉中间。``limit=None`` → 原样返回。

    为什么不是直接 ``text[:limit]``:fact 是多轮对话流拼接,关键事实
    可能在任意轮次(宠物 case 里在第 5 轮 / 位置 1279)。只保留头部
    会把结论整段丢掉,LLM 就会答"我没记录过"。

    首尾各留一半,中间用 ``...(\\n[省略 N 字符]\\n...)`` 标记,
    让 LLM 知道这里有省略、不是用户没说过。

    当前默认上限为 ``None``(不截断),本函数在重新启用预算时才生效;
    保留它是为了不必重写。
    """
    if limit is None or len(text) <= limit:
        return text

    marker_budget = 40
    keep = limit - marker_budget
    head = keep // 2
    tail = keep - head
    dropped = len(text) - keep
    marker = f"...\n[省略中间 {dropped} 字符]\n..."

    return text[:head] + marker + text[-tail:]


#: 正文里的原始 user 前缀(抽取阶段加的)。
#: 渲染阶段要剥掉 —— 显示名已经在行首说清楚了,留原始 id 是噪音。
_RAW_USER_PREFIX_RE = re.compile(r"^\[user=[^\]]*\]\s*", re.MULTILINE)


def _strip_raw_user_prefix(content: str) -> str:
    """剥掉正文里的 ``[user=xxx]`` 前缀。

    🆕 2026-12-05。

    抽取阶段(auto_extract._group_by_speaker)给每行加 ``[user=xxx]``,
    这样**抽取器**知道谁说的。但渲染成 prompt 时行首已经有
    ``- **[张先生 说]**`` —— 再带一个原始 id 就是冗余。

    冗余不只是啰嗦,还**有害**:LLM 看到两个标识(显示名 + 原始 id),
    可能以为是两个人说的。实测踩到过:女主人问"我同事是谁",
    管家把丈夫那条当成她自己的记忆(跨说话人串台)。

    Args:
        content: fact 正文。

    Returns:
        去掉原始前缀的正文。
    """
    if not content or "[user=" not in content:
        return content
    return _RAW_USER_PREFIX_RE.sub("", content).strip()


#: 🆕 2026-12-07 —— "我"后面跟这些开头时,**不能**补"的"。
#:
#: 补"的"只对**名词/定语**成立("我同事" → "张先生的同事")。
#: 动词、副词、形容词、代词前面补"的"会语法崩:
#:     "我今年55岁"  → "主人的今年55岁"   ❌
#:     "我住在上海"  → "主人的住在上海"   ❌
#:     "我喜欢钓鱼"  → "主人的喜欢钓鱼"   ❌
#:
#: 语法崩了不只是难看 —— 实测(黄金用例 node_attributes):
#:     召回块: "- **[主人 说]** 主人的今年55岁了,住在上海。"
#:     → LLM 读着别扭,就顺着"您"答了
#:     → "女士,您今年五十五岁"  ← 归属错了
#:
#: 所以这里列**不能补"的"的开头**(动词/副词/形容词/数量词)。
#: 剩下的默认补 —— 宁可偶尔多一个"的",也不要语法崩(实测崩了就串台)。
_NON_NOUN_LIKE_HEADS = (
    # 数量/时间(后接量词或数字)
    "今年", "明年", "去年", "刚才", "现在", "马上", "已经", "曾经", "以前",
    "从小", "今年", "今年", "几岁", "多大", "多少",
    # 动词
    "住", "在", "叫", "是", "有", "没有", "去", "来", "回", "走", "说",
    "看", "想", "要", "会", "能", "可以", "应该", "喜欢", "讨厌", "觉得",
    "认识", "知道", "记", "忘", "用", "做", "吃", "喝", "买", "卖", "学",
    "工作", "上班", "下班", "开会", "出差", "旅行", "结婚", "离婚",
    # 代词/量词
    "他", "她", "它", "们", "自己", "这", "那", "个", "位", "只", "条",
    # 副词
    "很", "太", "最", "挺", "比较", "特别", "非常", "不", "没",
)


def _starts_with_noun_like(text: str) -> bool:
    """判断 "我" 后面是不是**名词/定语**(该补"的")。

    Args:
        text: "我"后面的部分(如 "今年55岁了" / "同事张伟是…")。

    Returns:
        True = 该补"的";False = 不该补(动词/副词等)。
    """
    if not text:
        return False
    for head in _NON_NOUN_LIKE_HEADS:
        if text.startswith(head):
            return False
    return True


def _extract_user_id_from_hit(hit: dict[str, Any]) -> str:
    """从 recall hit 中提取 user_id。

    优先顺序:
    1. tags 中的 ``user:xxx`` —— 2026-10-13 auto_extract 写入
    2. tags 中的 ``source:xxx`` —— 旧路径(2.5.1 时代)写入
    3. content 文本前缀 ``[user=xxx]`` —— 兜底:即便 tag 缺失,
       从内容头部也能反查;这条是**最可靠的兜底**,因为 content 是
       auto_extract._collect_user_content 实打实拼的。
    4. hit["key"] 解析 —— 旧 ``mem:user_id:uuid`` 格式,**当前代码
       已不再写此格式**,但保留解析以兼容历史数据
    5. hit["user_id"] 显式字段 —— 兜底
    6. 全部 miss → "未知"
    """
    # 1. tags.user:
    for tag in hit.get("tags", []) or []:
        if tag.startswith("user:"):
            uid = tag[len("user:") :]
            if uid:
                return uid

    # 2. tags.source:
    for tag in hit.get("tags", []) or []:
        if tag.startswith("source:"):
            uid = tag[len("source:") :]
            if uid:
                return uid

    # 3. content 文本前缀 [user=xxx]
    content = hit.get("content", "") or ""
    m = re.match(r"^\[user=([^\]]+)\]", content)
    if m:
        return m.group(1).strip()

    # 4. key 解析(兼容旧 mem:user_id:uuid)
    key = hit.get("key", "") or ""
    if key:
        parts = key.split(":")
        if len(parts) >= 2 and parts[0] == "mem":
            uid = parts[1]
            if uid and uid != "unknown":
                return uid

    # 5. 显式 user_id 字段
    uid = hit.get("user_id") or ""
    if uid:
        return uid

    return "未知"


@dataclass
class MemoryContext:
    """调用方提供的上下文(全部可空,空 = 单用户模式)。"""

    user_id: str | None = None
    source: str = ""
    session_id: str | None = None


class MemoryFacade:
    """Memory 高级 API —— thinking 层唯一入口。"""

    def __init__(
        self,
        retriever: MemoryRetriever,
        hooks: MemoryHooks,
        long_term: LongTermStore,
        embedder: Embedder,
        *,
        n_completed_tasks: int = 3,
        n_chitchat_tasks: int = 30,
        n_prior_tasks: int = 3,
    ) -> None:
        self._retriever = retriever
        self._hooks = hooks
        self._long_term = long_term
        self._embedder = embedder
        # 6.3 子服务(可选注入,None 时 6.3 API 不可用)
        self._forgetting: Any = None
        self._consolidator: Any = None
        self._vacuum: Any = None
        # 🆕 Phase 6.3 P2: 短期库视图(可选,None 时 format_for_prompt 跳过短库)
        self._short_term_view: Any = None
        # 🆕 Phase 6.3 P2: 短库锚点比例(短库 block 占总 max_chars 的比例)
        self._short_term_ratio: float = 0.4
        # 🆕 Phase 6.4 P2: 短库窗口切窗 N 值(可被 bind 覆盖)
        self._n_completed_tasks = n_completed_tasks
        self._n_chitchat_tasks = n_chitchat_tasks
        self._n_prior_tasks = n_prior_tasks
        # 🆕 Phase 6.4 P2: 任务调度器(可空,空则不主动触发)
        self._task_scheduler: Any = None
        # 🆕 recall 相似度下限(默认 0=不过滤;由 wiring 层按
        # MemorySettings.recall_min_score 注入,避免每个调用点都要传参)
        self._min_score: float = 0.0
        # 🆕 2026-11-02: user_id → 显示名解析器(可选)
        #
        # 归属 tag 里存的是 user_id(如 ``speaker_a3f2b1c``),直接注入 prompt
        # 用户看不懂。注入一个回调把 user_id 换成显示名(如"高天禹")。
        # 签名: ``Callable[[str], str]`` —— 传 user_id,返回可读名字。
        # 由 wiring 层绑定声纹库(voiceprint registry)。
        self._name_resolver: Any = None
        # 🆕 Phase 9: 记忆图存储(可选,None 时无图通道)
        self._graph_store: Any = None
        self._graph_max_edges: int = 10

    def set_min_score(self, min_score: float) -> None:
        """设置 recall 默认相似度下限(0-1,由 wiring 层调一次)。"""
        self._min_score = min_score

    def bind_name_resolver(self, resolver: Any) -> None:
        """绑定 user_id → 显示名解析器(由 wiring 层调)。

        Args:
            resolver: 可调用对象 ``fn(user_id) -> display_name``;
                None = 解绑(回退到直接显示 user_id)。
        """
        self._name_resolver = resolver

    def _display_name(self, user_id: str) -> str:
        """把 user_id 解析成显示名(解析失败回退到原值)。

        解析器抛异常时**不能**影响召回渲染 —— 显示成裸 user_id 仍然
        是可用的(甚至更安全,不会泄露错误的姓名)。
        """
        if not user_id:
            return "未知"
        if self._name_resolver is None:
            return user_id
        try:
            name = self._name_resolver(user_id)
        except Exception as e:  # noqa: BLE001
            logger.debug("facade.name_resolver_failed user_id=%s err=%s", user_id, e)
            return user_id
        return name or user_id

    # ------------------- 6.3 子服务注入(可选) -------------------

    def bind_forgetting(self, service: Any) -> None:
        """注入 5 类遗忘服务(由 wiring 层调)。"""
        self._forgetting = service

    def bind_consolidator(self, service: Any) -> None:
        """注入 consolidation 服务(由 wiring 层调)。"""
        self._consolidator = service

    def bind_vacuum(self, service: Any) -> None:
        """注入 vacuum 服务(由 wiring 层调)。"""
        self._vacuum = service

    def bind_short_term_view(self, view: Any) -> None:
        """注入短期库视图(Phase 6.3 P2,2.5.1.2 task 边界+滑窗)。

        注入后,``format_for_prompt`` 会先读短库构造 task window,再拼到 prompt。
        None = 老行为(只 recall 长期)。
        """
        self._short_term_view = view

    def bind_graph_store(self, store: Any, *, max_edges: int = 10) -> None:
        """🆕 Phase 9: 注入记忆图存储(人物关系图通道)。

        注入后,``format_for_prompt`` 会在长期 recall 之外**追加**一段
        人物关系块(见 ``_render_graph_block``)。

        图通道是**补充**不是替代 —— 它解决向量召回解决不了的问题:
        "我妈是谁""谁是我同事""我朋友的老婆是谁"这类**关系型**问题,
        向量检索命中的是"张女士是我朋友"这种**文本**,不是关系本身。

        Args:
            store: :class:`GraphStore` 实例;None = 关闭图通道(老行为)。
            max_edges: 注入 prompt 的边条数上限。
        """
        self._graph_store = store
        self._graph_max_edges = max_edges

    def bind_short_term_factory(self, factory: Any) -> None:
        """注入异步 saver 工厂(Phase 6.3 P2,2.5.1.2)。

        给 orchestrator 用:每次 ainvoke 时调 ``await factory()`` 拿 ``AsyncSqliteSaver``。
        优先于 ``bind_short_term_view``(后者是直接绑 view 实例)。
        """
        self._short_term_factory = factory

    def bind_task_index(self, task_index: Any) -> None:
        """🆕 Phase 6.4 P1: 注入 task 索引,使 short_term_view 走 LLM judge 路径。

        None = 老行为(实时规则 boundary + 扫所有 thread)。
        注入后,``_ensure_short_term_view`` 构造的 view 会拿这个 task_index,
        ``build_window`` 从 task_index 读 active task(更准)。
        """
        self._task_index = task_index

    def bind_task_scheduler(self, scheduler: Any) -> None:
        """🆕 Phase 6.4 P2: 注入任务调度器(供 orchestrator 通知消息触发 judge)。

        注入后,``notify_message_received()`` 会转调 ``scheduler.on_message_received()``。
        None = 老行为(仅依赖周期扫描)。
        """
        self._task_scheduler = scheduler

    async def notify_message_received(self, *, thread_id: str | None = None) -> dict[str, Any] | None:
        """🆕 Phase 6.4 P2: 通知 facade 有新 user 消息(供 thinking 层调)。

        内部转调 ``TaskScheduler.on_message_received``(有开关 + 频率限制)。
        scheduler 未注入时直接返 None(不抛)。
        """
        if self._task_scheduler is None:
            return None
        return await self._task_scheduler.on_message_received(thread_id=thread_id)

    async def _ensure_short_term_view(self) -> Any:
        """懒构造 short_term_view(短库 saver 是 async 句柄,复用现有)。"""
        if self._short_term_view is not None:
            return self._short_term_view
        factory = getattr(self, "_short_term_factory", None)
        if factory is None:
            return None
        try:
            short_term = factory()
            logger.debug("facade.ensure_short_term_view factory_called path=%s",
                         getattr(short_term, "_path", "?"))
            saver = await short_term.get_async_saver()
            logger.info(
                "facade.ensure_short_term_view saver_ready type=%s",
                type(saver).__name__,
            )
            from smartbutler.emotion.memory.short_term_view import ShortTermView
            from smartbutler.emotion.memory.task_boundary import TaskBoundaryDetector
            view = ShortTermView(
                saver=saver, detector=TaskBoundaryDetector(),
                task_index=getattr(self, "_task_index", None),
                n_completed_tasks=self._n_completed_tasks,
                n_chitchat_tasks=self._n_chitchat_tasks,
                n_prior_tasks=self._n_prior_tasks,
            )
            # 缓存:同一 saver 复用
            self._short_term_view = view
            return view
        except Exception as e:  # noqa: BLE001
            logger.warning("facade.ensure_short_term_view failed: %s", e)
            return None

    # ------------------- 暴露给 thinking 层的依赖 -------------------

    @property
    def embedder(self) -> Embedder:
        """暴露 embedder,供 thinking 直接 embed(预留,P0 阶段不调)。"""
        return self._embedder

    @property
    def retriever(self) -> MemoryRetriever:
        return self._retriever

    @property
    def long_term(self) -> LongTermStore:
        """暴露 LongTermStore(供 6.3 list_deleted 等用)。"""
        return self._long_term

    @property
    def hooks(self) -> MemoryHooks:
        return self._hooks

    # ------------------- P0 已有方法(签名零修改) -------------------

    async def remember(
        self,
        content: str,
        *,
        ctx: MemoryContext | None = None,
        tags: list[str] | None = None,
        importance: float | None = None,
        # 🆕 7.4 多模态扩展位(默认 None 不存字段,7.6/7.8 传值)
        image_ref: str | None = None,
        audio_ref: str | None = None,
    ) -> str:
        """存一条长期记忆。返回 key。

        🆕 7.4 扩展:支持多模态 ref(image_ref / audio_ref)。
        - image_ref: 原始图片文件路径,7.8 CameraAdapter 传入
        - audio_ref: 原始音频文件路径,7.6 VoiceAdapter 传入
        - 7.4-7.8 只存 Qdrant payload 字段,不做向量化
        - 7.9 启动时由 EmbeddingGemma2Embedder 补 image_embedding
        - 老调用(只传 content / ctx / tags / importance)零修改,完全兼容
        """
        if not content or not content.strip():
            raise ValueError("content 不能为空")
        source = ctx.source if ctx else ""
        key = await self._retriever.remember(
            content,
            tags=list(tags) if tags else None,
            source=source,
            importance=importance,
            image_ref=image_ref,  # 🆕 7.4 透传
            audio_ref=audio_ref,  # 🆕 7.4 透传
        )
        self._hooks.trigger(MemoryEventType.ON_STORE, key=key, content=content)
        logger.debug(
            "facade.remember key=%s source=%s image_ref=%s audio_ref=%s",
            key, source, image_ref, audio_ref,
        )
        return key

    async def recall(
        self,
        query: str,
        *,
        ctx: MemoryContext | None = None,
        k: int = 5,
        min_importance: float = 0.3,
        min_score: float | None = None,
    ) -> list[dict[str, Any]]:
        """召回相关记忆。语义检索 + 重要性过滤 + 时间衰减。

        🆕 2026-10-12: **不再按 ``ctx.source`` 过滤**。

        原因:管家是**面向所有用户的单一实体**,记忆池是全局的,
        不按说话人分箱。正确的语义是——
        male 用户说"下周三去上海"、female 用户说"下周三去北京",
        任一方问"行程"时都应该召回**两条**,由 LLM 综合判断并追问
        "male 说过下周三去上海,要改成北京吗?"。

        旧实现用 ``tag=f"source:{ctx.source}"`` 过滤,导致:
        - A 用户存的事实,B 用户(哪怕问的是同一件事)召不回
        - 实测踩坑:``--user u-male`` 问"火龙果培训内容",
          库里存的是 ``source=u-male-v3-b-default``,tag 对不上 → 召回为空
        - 同一个人换个 user_id 命名(如测试脚本 vs 正式跑)就"失忆"

        ``ctx.source`` 仍会写进 tags(供**人工排查/CLI 按 source 翻查**用,
        见 ``memory_cli recall --source``),只是不再参与召回过滤。

        Args:
            min_score: 相似度下限(0-1,作用在归一化 raw_norm)。
                低于此值丢弃,避免噪声进 prompt。
                ``None``(默认)= 用 :attr:`_min_score`(wiring 层从
                ``MemorySettings.recall_min_score`` 注入)。
        """
        if not query or not query.strip():
            return []
        if min_score is None:
            min_score = self._min_score
        logger.info("facade.recall start query=%r k=%d min_importance=%.2f min_score=%.2f",
                    query[:50], k, min_importance, min_score)
        hits = await self._retriever.recall(
            query,
            k=k,
            min_importance=min_importance,
            # ⚠️ tag 恒为 None —— 管家记忆是全局池,不按 source 分箱(2026-10-12)。
            # 要按 source 查请走 memory_cli recall --source(CLI 层显式传 tag)。
            tag=None,
            min_score=min_score,
            # 🆕 2026-12-05: 说话人亲和度加权 —— 当前说话人自己说的
            # 排前面。别人的记忆仍有价值,只是不该占首位
            # (实测:问"我同事是谁"时,语义最像的是别人说的"我同事张伟")。
            speaker=(getattr(ctx, "user_id", "") or "") if ctx else "",
        )
        for h in hits:
            self._hooks.trigger(
                MemoryEventType.ON_RECALL,
                key=h["key"],
                score=h.get("score", 0.0),
            )
        logger.info("facade.recall done hit_count=%d", len(hits))
        return hits

    # ⚠️ 2026-12-05: 这里曾有"第一人称问句 → 只保留提问者自己的事实"的过滤
    #    (``_is_first_person_query`` + ``_filter_first_person_hits``),
    #    已**移除** —— 那等于按说话人隔离记忆,违背"全局记忆"原则。
    #    详见 recall() 与 _build_long_block 的注释。

    async def format_for_prompt(
        self,
        query: str,
        *,
        ctx: MemoryContext | None = None,
        k: int = 5,
        max_chars: int = 2000,
    ) -> str:
        """召回 + 格式化成可注入 system prompt 的 markdown 片段。

        先拼短库 task 窗口,再拼长期 recall。短库 / 长期任一失败 →
        跳过该部分,不抛。

        🆕 2026-10-12:**不做总预算截断**(召回优先于 prompt 预算)。
        ``max_chars`` 保留仅为签名兼容 + 将来重新引入预算控制时使用,
        当前不参与裁剪 —— 实测按 max_chars 裁剪会把 fact 中段的关键事实
        砍掉(详细踩坑记录见 :func:`_resolve_max_fact_chars`)。
        单条 fact 的上限由 ``SMARTBUTLER_MEMORY_MAX_FACT_CHARS`` 控制,
        默认 0 = 不截断。
        """
        # ---- 1 & 2. 短期库 view + 长期库 recall(🆕 2026-11-11 并行化)----
        #
        # ## 为什么并行
        # 实测日志(2026-11-11)显示这两个步骤串行时:
        #     short_term_view.build_window  →  2ms
        #     facade.recall                  →  180ms(含 embedding HTTP 往返)
        #
        # 两者**互不依赖**(一个查 SQLite,一个查 Qdrant + 调 embedding API),
        # 串行等于白等。并行后长期召回的 180ms 能被短期窗口"藏"掉。
        #
        # 对语音场景的意义:每次回复前的记忆准备耗时从 ~200ms 降到 ~180ms,
        # 且短期窗口变慢时不再叠加。
        short_block = ""
        logger.info("facade.format_for_prompt start session=%s has_ctx=%s",
                    ctx.session_id if ctx else None, ctx is not None)

        async def _build_short_block() -> str:
            """短期窗口(SQLite + LLM 边界判定)。"""
            block = ""
            view = await self._ensure_short_term_view()
            if view is not None and ctx and ctx.session_id:
                try:
                    from smartbutler.emotion.memory.short_term_view import (
                        build_short_term_prompt_block,
                    )
                    window = await view.build_window(
                        current_session_id=ctx.session_id,
                        current_user_input=query,
                        # ⚠️ 不要在这里传 n_prior_tasks / n_completed_tasks /
                        # n_chitchat_tasks —— build_window 的 call-time 参数优先级
                        # 高于构造参数(``n_prior if n_prior_tasks is None else ...``),
                        # 一旦在这里写死,facade 构造时收到的
                        # MemorySettings.{n_prior_tasks,n_completed_tasks,n_chitchat_tasks}
                        # 会被静默丢弃,.env 改了也不生效(踩过)。
                        # 不传 → 走 ShortTermView 构造时注入的那组值。
                        user_id=ctx.user_id,
                    )
                    block = build_short_term_prompt_block(window)
                    logger.info(
                        "facade.format_for_prompt short_block len=%d", len(block)
                    )
                except Exception as e:  # noqa: BLE001
                    logger.warning("facade.short_term_block_failed: %s", e)
                    block = ""
            elif view is None:
                logger.warning("facade.format_for_prompt short_view_unavailable")
            elif not ctx or not ctx.session_id:
                logger.warning("facade.format_for_prompt no_session_id_in_ctx")
            return block

        async def _build_long_block() -> str:
            """长期召回(Qdrant + embedding API)。"""
            try:
                hits = await self.recall(query, ctx=ctx, k=k)
            except Exception as e:  # noqa: BLE001
                logger.warning("facade.long_recall_failed: %s", e)
                return ""
            speaker = (getattr(ctx, "user_id", "") or "") if ctx else ""
            # 🆕 2026-12-05: **不再按第一人称过滤**(全局记忆原则)
            #
            # 旧实现在这里把"第一人称问句"的结果限制为提问者自己的事实,
            # 动机是修"女主人问'我同事是谁' → 管家答成丈夫的同事"。
            #
            # 但那等于**按人隔离记忆**,违背项目原则:
            #   > 管家是面向所有用户的单一实体,记忆池是全局的,
            #   > 不按说话人分箱。(本文件 recall() 的 2026-10-12 决策)
            #
            # 全局语义下正确的行为是:**把别人的事实也召回**,
            # 让 LLM 看到完整信息,并结合事实的归属(user 标签)
            # 自己判断"这是张先生的同事,不是您的"。
            #
            # 归属信息不丢 —— 见 _render_long_block 里给每条 fact
            # 加的 "[user=xxx]" 前缀,以及 recaller 的 speaker 加权。
            return self._render_long_block(hits, speaker=speaker) if hits else ""

        short_block, long_block = await asyncio.gather(
            _build_short_block(),
            _build_long_block(),
        )

        # ---- 3. 🆕 Phase 9: 图通道(人物关系)----
        graph_block = self._render_graph_block(query, ctx=ctx)

        # ---- 4. 拼装 ----
        #
        # 🆕 2026-10-12 用户决策:**召回优先于 prompt 预算**。
        # 原来这里按 `max_chars` 拆分 short/long 配额再各自截断,但实测会
        # 把 fact 中段的关键事实砍掉(宠物 case:足展/年龄在位置 1279,
        # long_budget=1200 直接砍没),LLM 于是答"没记录"。
        #
        # 所以现在**不做总预算裁剪**:召回到的内容原样注入,保证完整。
        # `max_chars` 参数保留(签名兼容 + 将来重新引入预算时用),
        # 当前不参与裁剪;单条 fact 的上限另由 .env 控制
        # (`SMARTBUTLER_MEMORY_MAX_FACT_CHARS`,默认 0=不截断)。
        parts: list[str] = []
        if short_block:
            parts.append(short_block)
        if long_block:
            parts.append(long_block)
        if graph_block:
            parts.append(graph_block)
        return "\n\n".join(parts)

    def _render_graph_block(
        self,
        query: str,
        *,
        ctx: MemoryContext | None = None,
    ) -> str:
        """🆕 Phase 9: 渲染人物关系块。

        图通道解决向量召回解决不了的问题:

        - "我妈是谁" → 需要**关系边**,不是相似文本
        - "谁是我同事" → 同上
        - "我朋友的老婆是谁" → 需要 2 跳遍历

        向量检索命中的是"张女士是我朋友"这种**文本**,而不是关系本身;
        而且这类问题往往没有足够的语义相似度(问的是"我妈",库里写的是
        "我妈妈")。图能精确回答。

        渲染成自然语言(不是节点/边的 JSON)—— LLM 读自然语言最准。

        Args:
            query: 用户 query(用于挑选相关节点)。
            ctx: 记忆上下文(拿 user_id)。

        Returns:
            markdown 字符串(没有可用边时返回 "")。
        """
        if self._graph_store is None:
            return ""
        try:
            edges = self._collect_graph_edges(query, ctx=ctx)
            attr_block = self._render_graph_attributes(query, ctx=ctx, edges=edges)
            if not edges and not attr_block:
                return ""
            lines: list[str] = []
            if edges:
                lines.append("### 人物关系")
                for edge in edges:
                    lines.append(f"- {self._render_graph_edge(edge)}")
            if attr_block:
                lines.append(attr_block)
            return "\n".join(lines)
        except Exception as e:  # noqa: BLE001
            logger.warning("facade.graph_block_failed: %s", e)
            return ""

    def _render_graph_attributes(
        self,
        query: str,
        *,
        ctx: MemoryContext | None = None,
        edges: list[Any] | None = None,
    ) -> str:
        """🆕 2026-12-07 渲染**节点属性**块。

        属性是**节点自己**的性质(年龄/住址/职业…),不是边。

        ## 为什么单独渲染

        问"我今年多大了" → 图里**没有对应的边**(年龄不是人-人关系),
        但用户节点上有 ``age=55`` 属性。不渲染的话属性存了也白存。

        ## 渲染哪些节点的属性

        1. **召回边涉及的节点** —— 它们已经和 query 相关了
        2. **说话人自己** —— "我多大了""我住哪"这类问题
        3. **query 里点名的人** —— "张伟多大了"

        Args:
            query: 用户 query。
            ctx: 记忆上下文(拿 user_id)。
            edges: 已召回的边(用来定位相关节点)。

        Returns:
            markdown 字符串(没有属性时返回 "")。
        """
        if self._graph_store is None:
            return ""

        try:
            user_id = getattr(ctx, "user_id", "") if ctx else ""
            speaker_node_id = ""
            speaker_node = None
            if user_id:
                speaker_node = self._graph_store.find_node_by_user_id(user_id)
                if speaker_node is not None:
                    speaker_node_id = speaker_node.node_id

            # 候选节点:召回边涉及的 + 说话人自己 + query 点名的
            #
            # ⚠️ **必须过滤掉别的说话人的节点** ——
            # 否则 u_female 问"我今年多大了"时,
            # 会把 u_main 的 age=55 渲染出来 → **属性串台**。
            #
            # 实测(2026-12-07 黄金用例 node_attributes):
            #   u_main 说"我今年55岁" → person:u_main 有 age=55
            #   u_female 问"我今年多大了" → 管家答"您今年五十有五" ❌
            #
            # 判据和 ``_collect_graph_edges`` 路径 2 一致:
            # 节点带 user_id 且**不是当前说话人** → 别人的 → 跳过。
            node_ids: list[str] = []
            seen_ids: set[str] = set()

            def _push(nid: str) -> None:
                if not nid or nid in seen_ids:
                    return
                node = self._graph_store.get_node(nid)
                if node is None:
                    return
                # ⚠️ 别人的节点 → 跳过
                if node.user_id and node.user_id != user_id:
                    return
                seen_ids.add(nid)
                node_ids.append(nid)

            for e in edges or []:
                _push(e.source_id)
                _push(e.target_id)
            if speaker_node_id:
                _push(speaker_node_id)
            for node in self._iter_all_nodes():
                if not node.name:
                    continue
                if node.user_id and node.user_id != user_id:
                    continue
                if node.name in query:
                    _push(node.node_id)

            lines: list[str] = []
            for nid in node_ids:
                node = self._graph_store.get_node(nid)
                if node is None or not node.attributes:
                    continue
                attrs = node.attribute_values()
                if not attrs:
                    continue
                readable = "、".join(
                    f"{_ATTRIBUTE_LABELS.get(k, k)}={v}" for k, v in attrs.items()
                )
                lines.append(f"- {node.name}: {readable}")

            if not lines:
                return ""
            header = "### 人物属性"
            # ⚠️ **全局记忆下的归属提示**(2026-12-07)
            #
            # 记忆池是全局的 —— u_female 问"我今年多大了"时,
            # 长期召回会带出 u_main 的原文"我今年55岁了"。
            # LLM 看到第一人称原文**容易误解成在问提问者**。
            #
            # 所以这里明确标注"这是谁的属性",让 LLM 能做归属判断:
            #     - 主人: 年龄=55
            # 而不是让它自己去猜"主人"是谁。
            if speaker_node is not None and speaker_node.name:
                header += f"(以下为「{speaker_node.name}」及其他人的属性)"
            return header + "\n" + "\n".join(lines)
        except Exception as e:  # noqa: BLE001
            logger.warning("facade.graph_attribute_block_failed: %s", e)
            return ""

    def _collect_graph_edges(
        self,
        query: str,
        *,
        ctx: MemoryContext | None = None,
    ) -> list[Any]:
        """收集与 query 相关的图边。

        策略:
        1. **说话人锚定** —— 优先取当前用户(user_id)关联的边
           (问"我妈是谁"时,答案就在"我"的关系里)
        2. **名字匹配** —— query 里提到的人名 → 查该节点的边
        3. 合并去重,按关联度排序,截断到上限

        Args:
            query: 用户 query。
            ctx: 记忆上下文。

        Returns:
            边列表(活跃边)。
        """
        if self._graph_store is None:
            return []

        edges: list[Any] = []
        seen: set[str] = set()

        # 1) 说话人锚定
        user_id = getattr(ctx, "user_id", "") if ctx else ""
        speaker_node_id = ""
        if user_id:
            node = self._graph_store.find_node_by_user_id(user_id)
            if node is not None:
                speaker_node_id = node.node_id
                for e in self._graph_store.find_edges_for_node(
                    node.node_id, only_active=True, limit=self._graph_max_edges * 2
                ):
                    if e.edge_id not in seen:
                        seen.add(e.edge_id)
                        edges.append(e)

        # 2) query 里出现**图里已有的人名**
        #
        # ⚠️ **不从 query 里猜人名** —— 中文没有空格,纯正则分不出
        # "张伟最近怎么样" 里的"张伟"和"最近"。猜错会拉出无关关系。
        #
        # 反过来做:遍历图里的节点,看它的名字是否出现在 query 里。
        # 图里有哪些人我们是知道的 —— 这比猜准得多。
        #
        # 🆕 2026-12-04(方案 C):**跳过"别的说话人"的节点**。
        #
        # 路径 2 的职责是"补充 query 里提到的**别人**的关系";
        # 当前说话人自己的关系路径 1 已经全给了。不排除的话:
        #   - 说话人节点名叫"我" → 任何含"我"的 query 都会命中它
        #   - 多用户场景下所有说话人节点都叫"我" → **全部命中**
        #     → 把别人的关系串台进来
        #
        # ⚠️ **判据是"这条边属于谁",不是"节点叫什么"**:
        # 节点名"我"只是**旧数据**的产物(方案 A 之后说话人节点用
        # 真实显示名)。真正要排除的是**其他用户**的说话人节点。
        #
        # 判据:节点带 ``user_id`` 且**不是当前说话人** → 它是别人的
        # 说话人节点 → 跳过。带 ``user_id`` 但没有 ``user_id`` 的节点
        # (老数据 / 只被提到过的人)→ 保留,否则"我妈是谁"这种问句
        # 就再也召回不了母亲的边了。
        for node in self._iter_all_nodes():
            if not node.name:
                continue
            if speaker_node_id and node.node_id == speaker_node_id:
                continue
            # ⚠️ 别人的说话人节点 → 跳过(它的关系跟当前问句无关)
            if node.user_id and node.user_id != user_id:
                continue
            if node.name not in query:
                continue
            for e in self._graph_store.find_edges_for_node(
                node.node_id, only_active=True, limit=self._graph_max_edges
            ):
                if e.edge_id not in seen:
                    seen.add(e.edge_id)
                    edges.append(e)

        return edges[: self._graph_max_edges]

    def _iter_all_nodes(self) -> list[Any]:
        """遍历图里所有节点(召回时找名字用)。

        图规模小(个人管家场景几百个节点),直接全扫最简单可靠 ——
        不需要额外的索引维护。
        """
        try:
            return self._graph_store.list_nodes()
        except Exception as e:  # noqa: BLE001
            logger.warning("facade.iter_graph_nodes_failed: %s", e)
            return []

    def _render_graph_edge(self, edge: Any) -> str:
        """把一条边渲染成一句自然语言。

        ``"我 --IS_MOTHER_OF--> 妈妈(事实上:我妈妈是我的母亲)"``
        """
        source = self._graph_store.get_node(edge.source_id)
        target = self._graph_store.get_node(edge.target_id)
        src_name = source.name if source else edge.source_id
        tgt_name = target.name if target else edge.target_id

        rel_cn = _RELATION_LABELS.get(edge.relation_type, edge.relation_type)
        text = f"{src_name} —{rel_cn}→ {tgt_name}"
        if edge.fact and edge.fact not in text:
            text = f"{text}({edge.fact})"
        if edge.valid_at:
            text = f"{text}[关系成立于 {edge.valid_at}]"
        return text

    def _render_long_block(
        self,
        hits: list[dict[str, Any]],
        *,
        speaker: str = "",
    ) -> str:
        """把长期记忆命中渲染成 prompt 块 —— **按 task 分组**。

        🆕 2026-11-02。设计依据:用户决策"记忆以 task 维度组织,
        让 LLM 知道最近大家在做什么,力求 task 闭环"。

        旧实现是平铺的 ``- [user 说] content``,LLM 看到的是一堆零散事实,
        拼不出"这件事进展到哪了"。现在按 ``task:`` tag 分组:

            ### 相关历史记忆(共 N 条,3 个任务)

            **【订上海机票】**(高天禹)
            - **[高天禹 说]** 我明天要去上海
            - **[妈妈 说]** 我也去

            **【看房】**(高天禹、妈妈)
            - **[高天禹 说]** 周末看房

        归属用**显示名**(经 ``_name_resolver`` 解析),解析不了则显示 user_id。
        没有 task 归属的 fact(老数据)归到"其他"组。

        Args:
            hits: :meth:`recall` 的结果。

        Returns:
            markdown 字符串(无 hits 时返回 "")。
        """
        if not hits:
            return ""

        # 🆕 2026-11-04:算出"本轮被修正的旧 fact"。
        #
        # 为什么需要:Step 1 还不知道"张女士不再是我朋友了"具体否定的是
        # **哪一条**(那要实体消解 + 图,属 Step 3)。但如果**同一 task 内**
        # 同时召回了:
        #     旧:"张女士是我朋友"              (无标记)
        #     新:"张女士不再是我朋友了,我们掰了"  (invalidates:1)
        # 那么旧的那条**就是**被修正的对象 —— 至少在同一 task 范围内成立。
        #
        # 为什么要限定"同一 task":不同 task 的两条 fact 可能是**不同主题**
        # (task A 说"张女士是我朋友",task B 说"张女士不再是我朋友了"其实
        # 指另一个张女士?)。跨 task 乱标会把不相关的事实打成"已修正",
        # 比不标更糟。
        #
        # 限定 task 是 Step 1 能做到的最保守、最安全的推断。
        superseded_keys = self._compute_superseded_keys(hits)

        # 按 task 分组(保持首次出现顺序)
        groups: dict[str, list[dict[str, Any]]] = {}
        order: list[str] = []
        for h in hits:
            tids = parse_task_tags(h.get("tags", []) or [])
            tid = tids[0] if tids else ""
            if tid not in groups:
                groups[tid] = []
                order.append(tid)
            groups[tid].append(h)

        n_tasks = len([t for t in order if t])
        header = f"### 相关历史记忆(共 {len(hits)} 条"
        header += f",{n_tasks} 个任务)" if n_tasks else ")"

        lines: list[str] = [header]
        # 🆕 2026-12-05: **分成"我说的"和"别人说的"两段**。
        #
        # 为什么必须分(实测踩到的真实缺陷,多人场景黄金用例):
        #   女主人问"我同事是谁"
        #   → 召回命中的是**丈夫**说的"我同事张伟是后端工程师"
        #     (语义最像"同事",而且女主人自己没提过同事)
        #   → LLM 把它当成女主人自己的记忆 → 答"您的同事是张伟" —— 串台
        #
        # 光靠"每条前面标了谁说的"不够 —— 那还是一堆平铺的事实,
        # LLM 很容易抓错那一条。**分段**是强信号:
        #   「以下是当前用户自己说过的」 vs 「以下是别人说过的(仅供参考)」
        #
        # ⚠️ 只在**说话人已知**时分组。查不到说话人 → 保持原样(平铺)。
        if speaker:
            mine: list[dict[str, Any]] = []
            others: list[dict[str, Any]] = []
            for h in hits:
                owner = _extract_user_id_from_hit(h)
                if owner and owner == speaker:
                    mine.append(h)
                else:
                    others.append(h)

            if mine or others:
                mine_block = self._render_hits_group(mine, superseded_keys) if mine else ""
                others_block = self._render_hits_group(others, superseded_keys) if others else ""
                my_name = self._display_name(speaker)
                out: list[str] = [header]
                if mine_block:
                    out.append(f"\n**以下是【{my_name}】自己说过的:**")
                    out.append(mine_block)
                if others_block:
                    # 🆕 2026-12-07:当前用户**自己没说过任何话**时,
                    # 别人说的那一段必须**明确点名**是谁说的。
                    #
                    # 实测真实缺陷(黄金用例 node_attributes):
                    #   u_main 说"我今年55岁了"
                    #   u_female 问"我今年多大了"  ← 她自己没说过任何话
                    #   → "我的"那一段是空的 → LLM 只看到一段
                    #     "我今年55岁了" → 以为那是提问者说的
                    #   → 答"您今年五十五岁。这是您先前亲口告诉我的" ❌
                    #
                    # 修法:把每个人的名字点出来,而不是只写"别人说的"。
                    # LLM 看到"【主人 说】我今年55岁了"就不会当成女士说的。
                    if mine_block:
                        out.append(
                            "\n**以下是别人说的(不是当前用户的,仅作背景参考):**"
                        )
                    else:
                        names = sorted(
                            {
                                self._display_name(p)
                                for p in {
                                    _extract_user_id_from_hit(h) or "某人"
                                    for h in others
                                }
                            }
                        )
                        who = "、".join(n for n in names if n)
                        who = f"【{who}】" if who else ""
                        out.append(
                            f"\n**以下是{who}说的(当前用户自己没说过这些,"
                            "仅作背景参考):**"
                        )
                    out.append(others_block)
                return "\n".join(out)

        for tid in order:
            items = groups[tid]
            if tid:
                # 段落标题:task id + 该组的参与者
                parts = set()
                for h in items:
                    parts.update(parse_participants_tag(h.get("tags", []) or []))
                if not parts:
                    for h in items:
                        uid = _extract_user_id_from_hit(h)
                        if uid:
                            parts.add(uid)
                who = "、".join(
                    sorted(self._display_name(p) for p in parts)
                )
                lines.append(f"\n**【{tid}】**" + (f"({who})" if who else ""))
            else:
                lines.append("\n**【其他】**")
            for h in items:
                lines.append(self._render_hit_line(h, superseded=superseded_keys))

        return "\n".join(lines)

    def _render_hit_line(
        self,
        hit: dict[str, Any],
        *,
        superseded: set[str] | None = None,
    ) -> str:
        """把一条命中渲染成一行 markdown。"""
        content = hit.get("content", "")
        content = _truncate_middle(content, _resolve_max_fact_chars())
        user_id = _extract_user_id_from_hit(hit)
        name = self._display_name(user_id)
        # 🆕 2026-12-05: 去掉正文里的原始 ``[user=xxx]`` 前缀。
        #
        # 为什么:渲染出来的行已经有 ``- **[张先生 说]**`` 前缀了,
        # 正文里再带一个 ``[user=u_male]`` 就是**冗余且有害**:
        #
        #   - **[张先生 说]** [user=u_male] 我同事张伟是后端工程师
        #
        # LLM 看到两个不同的标识(显示名 + 原始 id),容易以为
        # 那是两个人说的 —— 实测踩到过:女主人问"我同事是谁",
        # 管家把这条当成她自己的记忆(串台)。
        #
        # 原始 id 在**抽取阶段**有用(要知道是谁说的),
        # 在**渲染阶段**是噪音 —— 显示名已经说清楚了。
        content = _strip_raw_user_prefix(content)
        content = self._resolve_first_person(content, name)
        return (
            f"- **[{name} 说]** {content}"
            f"{self._render_time_hint(hit, superseded=superseded)}"
        )

    def _render_hits_group(
        self,
        hits: list[dict[str, Any]],
        superseded_keys: set[str],
    ) -> str:
        """渲染一组命中(按 task 分组)。"""
        groups: dict[str, list[dict[str, Any]]] = {}
        order: list[str] = []
        for h in hits:
            tids = parse_task_tags(h.get("tags", []) or [])
            tid = tids[0] if tids else ""
            if tid not in groups:
                groups[tid] = []
                order.append(tid)
            groups[tid].append(h)

        lines: list[str] = []
        for tid in order:
            items = groups[tid]
            if tid:
                parts = set()
                for h in items:
                    parts.update(parse_participants_tag(h.get("tags", []) or []))
                if not parts:
                    for h in items:
                        uid = _extract_user_id_from_hit(h)
                        if uid:
                            parts.add(uid)
                who = "、".join(sorted(self._display_name(p) for p in parts))
                header = f"\n**【{tid}】**" + (f"({who})" if who else "")
                # 🆕 2026-12-05: 标出**任务类别**。
                #
                # ## 为什么必须标
                #
                # 实测(黄金用例 task_with_chitchat):
                #   用户:"明天出差,帮我订票" → "对了今天周几" → "帮我看看明天天气"
                #   问  :"我明天要办几件事"
                #   管家答:"两件:出差、查看明日天气"  ← **闲聊被算成一件正事**
                #
                # 根因:召回块里三条 fact 长得**一模一样** ——
                # 都是 `- **[主人 说]** ...`,LLM 分不出哪条是"要办的事"、
                # 哪条只是随口一问。
                #
                # 而客观判据**本来就有** —— 每条 fact 的 tag 里带着
                # ``category:booking`` / ``category:chitchat`` /
                # ``category:web_parse``(任务分类器给的)。
                # 把这个客观分类亮出来,LLM 就能分清"正事"和"闲聊"。
                #
                # ⚠️ 这是**给出事实**而不是**下指令** —— 最终怎么回答
                # 仍然由 LLM 判断,但它至少看得见客观分类。
                category = self._hit_category(items)
                if category:
                    header += f" — {category}"
                lines.append(header)
            else:
                lines.append("\n**【其他】**")
            for h in items:
                lines.append(self._render_hit_line(h, superseded=superseded_keys))
        return "\n".join(lines)

    @staticmethod
    def _hit_category(hits: list[dict[str, Any]]) -> str:
        """取这组命中的任务类别(取不到返回 "")。

        类别名 → 中文说明。**闲聊/临时查询**要显式说明"不算正事" ——
        这正是 task_with_chitchat 用例要防的污染。
        """
        cats: set[str] = set()
        for h in hits:
            for tag in h.get("tags", []) or []:
                if tag.startswith("category:"):
                    val = tag[len("category:") :].strip()
                    if val:
                        cats.add(val)
        if not cats:
            return ""
        # 一组里通常只有一个类别;多个就都列出来
        labels = [_CATEGORY_LABELS.get(c, c) for c in sorted(cats)]
        return "、".join(labels)

    @staticmethod
    def _resolve_first_person(content: str, name: str) -> str:
        """把正文里的自称"我"替换成说话人的显示名。

        🆕 2026-12-05。

        ## 为什么必须做

        记忆条目渲染出来是这样:

            - **[张先生 说]** 我同事张伟是后端工程师

        这里面的"我"**指张先生**,不是当前在提问的人。但 LLM 读的是
        一个扁平字符串 —— 它很容易把"我"当成**用户**(用户问的是"我同事是谁")。

        实测踩到的真实缺陷(多人场景黄金用例):

            女主人问"我同事是谁"
            → 管家答"您的同事是张伟先生,后端工程师"

        实际上张伟是**丈夫**的同事,女主人从没提过任何同事。
        这是**跨说话人串台** —— 用户看到的是完全错误的信息。

        prompt 里已经写了"记忆里的'我'指的是说话人",但那只是
        **软性指引**,LLM 仍会犯错。**能消除歧义就别靠提示词。**

        ## 怎么改

        把开头的"我"换成说话人的名字(补上"的"让它读起来自然):

            - **[张先生 说]** 张先生的同事张伟是后端工程师

        这样"我"消失了,语义无歧义 —— 不管 LLM 怎么理解都不串台。

        ## 只改句首

        只替换**句首**的"我"(以及"我的"),不动句中的。
        句中的"我"往往是转述内容的一部分
        ("他说他比我妈还操心"),乱改会破坏语义。
        """
        if not content or not name:
            return content

        out = content
        # "我的同事张伟" → "张先生的同事张伟"
        if out.startswith("我的"):
            return f"{name}的{out[2:]}"
        # "我同事张伟" → "张先生的同事张伟"
        # ("我" 后面直接跟名词时补"的",读起来才自然)
        #
        # 🆕 2026-12-07:**动词/副词前不能补"的"** ——
        #   "我今年55岁" → "主人**的**今年55岁"  ← 语法崩了
        #   "我住在上海" → "主人**的**住在上海"  ← 语法崩了
        #
        # 语法崩了不只是难看 —— 实测(黄金用例 node_attributes):
        #   u_female 问"我今年多大了" → 召回块渲染成
        #     "- **[主人 说]** 主人的今年55岁了,住在上海。"
        #   → LLM 读着别扭,就顺着"您"答了
        #     "女士,您今年五十五岁"  ← 归属错了
        #
        # 所以只在"我"后面是**名词/定语**时才补"的"。
        # 判断:动词/副词/形容词开头的常见开头 → 不补。
        if out.startswith("我"):
            rest = out[1:]
            if _starts_with_noun_like(rest):
                return f"{name}的{rest}"
            return f"{name}{rest}"
        return out
    @staticmethod
    def _render_time_hint(
        hit: dict[str, Any],
        *,
        superseded: set[str] | None = None,
    ) -> str:
        """给召回条目渲染时间提示(🆕 2026-11-04)。

        让 LLM 在读记忆正文时**同时看到时间语义**,能区分:
        - "2026-01-01 领证了" → 过去发生的事实
        - "张女士是我朋友(长期有效)" → 当前状态
        - "张女士不再是我朋友了(已失效/修正)" → 状态变更

        为什么必须显式给 LLM 看:
        正文里的"明天""下周一"在**抽取那一刻**已经绝对化过,
        但正文本身还是原话("我明天去上海")。只给正文,LLM 不知道
        "明天"指的是哪天 —— tag 里的绝对时间必须**翻译给 LLM**。

        Args:
            hit: 召回条目。
            superseded: **已被本轮其他 fact 修正**的 key 集合。
                命中 → 渲染成"已被修正",避免旧 fact 与新 fact 互相矛盾。

        返回空串表示没有时间信息(不添乱)。
        """
        tags = list(hit.get("tags", []) or [])
        valid = parse_valid_at(tags)
        invalid = parse_invalid_at(tags)
        is_superseded = bool(superseded) and hit.get("key", "") in superseded
        if not valid and not invalid and not is_superseded:
            return ""

        parts: list[str] = []
        if valid:
            parts.append(_describe_valid_at(valid))
        if invalid:
            parts.append(f"已于 {invalid} 失效")
        elif is_superseded:
            # 🆕 已被本轮修正 → 明确告诉 LLM "这条不再是当前状态"。
            #
            # 这是 Step 1 能在**不建图**的前提下解决矛盾的关键:
            # 旧 fact("张女士是我朋友")本身没有任何失效标记(我们还没法
            # 知道该给它打什么 invalid_at),但同一轮召回里出现了
            # "不再是我朋友了"这条修正 fact —— 那旧 fact 就是被修正的对象。
            #
            # 标记成"已被修正"而不是"长期有效",LLM 就不会把两条都当成
            # 当前状态,答案唯一。
            parts.append("已被后续说法修正")
        elif valid:
            # 🆕 2026-11-04:区分"尚未生效"与"当前已不适用"。
            #
            # 两者 ``is_valid_at_active`` 都是 False,但语义相反:
            # - 未来精确点("我明天去上海")→ **尚未生效**(计划中的事)
            # - 已过期的区间("我那阵子在杭州出差")→ **当前已不适用**(过去的事)
            #
            # 标错的话,LLM 会把用户明天的安排当成"已经作废"。
            if is_valid_at_pending(valid):
                parts.append("尚未生效")
            elif not is_valid_at_active(valid):
                parts.append("当前已不适用")
        if INVALIDATES_TAG in tags:
            parts.append("修正了此前的说法")
        if not parts:
            return ""
        return f"({'，'.join(parts)})"

    @staticmethod
    def _compute_superseded_keys(hits: list[dict[str, Any]]) -> set[str]:
        """算出本轮召回中**被修正 fact 覆盖**的旧 fact 的 key 集合。

        🆕 2026-11-04。Step 1 范围内解决"历史关系矛盾"的关键。

        规则(保守):
        1. 只看**带 ``invalidates:1``** 的 fact(明确说了"不再是/已终止")
        2. 只在**同一 task** 内找被覆盖的旧 fact
           (跨 task 可能是不同主题,乱标比不标更糟)
        3. 旧 fact 必须**说话时间更早**(修正总是发生在旧事实之后)
        4. 旧 fact 自己**不能**也是 invalidates fact

        为什么这些约束:
        - 规则 1:没把握的不要动
        - 规则 2:task 是我们已有的"工作单元"边界,是最保守的关联单位
        - 规则 3:防止把"后来的修正"标成"修正了后来的东西"
        - 规则 4:两条修正语句之间不该互相覆盖

        ⚠️ 这仍然是**启发式**,不是精确的实体消解。精确版要靠
        实体消解 + 图(Step 3)。当前实现的定位是:
        **在绝大多数"同一件事前后两次说法"的场景下让 LLM 拿到唯一答案**,
        而不是在所有场景下都正确。

        Args:
            hits: :meth:`recall` 的结果。

        Returns:
            被覆盖的旧 fact 的 key 集合(空集 = 没有可确定的覆盖关系)。
        """
        invalidated: list[tuple[str, str, str]] = []  # (key, task, spoken_at)
        for h in hits:
            tags = list(h.get("tags", []) or [])
            if INVALIDATES_TAG not in tags:
                continue
            tids = parse_task_tags(tags)
            invalidated.append((
                h.get("key", ""),
                tids[0] if tids else "",
                parse_spoken_at(tags),
            ))
        if not invalidated:
            return set()

        superseded: set[str] = set()
        for h in hits:
            tags = list(h.get("tags", []) or [])
            if INVALIDATES_TAG in tags:
                continue  # 修正 fact 本身不参与"被覆盖"
            key = h.get("key", "")
            tids = parse_task_tags(tags)
            task = tids[0] if tids else ""
            spoken = parse_spoken_at(tags)
            for _ikey, itask, ispoken in invalidated:
                # 必须同 task(两边都要有 task,且相同)
                if not task or not itask or task != itask:
                    continue
                # 旧 fact 的说话时间必须更早(或未知 —— 未知时不排除)
                if spoken and ispoken and spoken >= ispoken:
                    continue
                superseded.add(key)
                break
        return superseded

    # ------------------- 6.3 新增方法(6 个) -------------------

    async def consolidate(
        self,
        *,
        level: str = "daily",
    ) -> dict[str, Any]:
        """触发一次 consolidation(6.3 升格管道)。

        Args:
            level: "daily" / "weekly" / "monthly"。

        Returns:
            ConsolidationReport.to_dict()(空报告若 consolidator 未注入)。
        """
        if self._consolidator is None:
            logger.warning("facade.consolidate no_consolidator_bound")
            return {"level": level, "promoted": 0, "skipped": 0, "errors": []}
        report = await self._consolidator.consolidate(level=level)
        return {
            "level": report.level.value,
            "scanned": report.candidates_scanned,
            "promoted": report.promoted,
            "forgotten": report.forgotten,
            "skipped_low_importance": report.skipped_low_importance,
            "skipped_invalid_5w1h": report.skipped_invalid_5w1h,
            "new_keys": list(report.new_keys),
            "errors": list(report.errors),
        }

    async def forget(
        self,
        key: str,
        *,
        reason: str = "user_request",
    ) -> dict[str, Any]:
        """主动遗忘一条事实(6.3)。

        Args:
            key: 记忆 key。
            reason: 遗忘原因(``"user_request"``/``"key"``/``"ttl"``/``"conflict"``/``"promote"``)。

        Returns:
            ForgetResult.to_dict() 风格。
        """
        if self._forgetting is None:
            logger.warning("facade.forget no_forgetting_bound")
            return {"requested": 1, "forgotten": 0, "skipped": 1, "reason": reason}
        from smartbutler.emotion.memory.forgetting import ForgetReason
        try:
            fr = ForgetReason(reason)
        except ValueError:
            fr = ForgetReason.USER_REQUEST
        if fr == ForgetReason.TTL:
            result = await self._forgetting.forget_by_ttl()
        elif fr == ForgetReason.PROMOTE:
            # facade 不直接接 promote(consolidation 内部调),改走 key
            result = await self._forgetting.forget_by_user_request(key)
            result = ForgetResult(
                requested=result.requested, forgotten=result.forgotten,
                skipped=result.skipped, reason=fr,
                forgotten_keys=result.forgotten_keys,
                skipped_keys=result.skipped_keys,
            )
        elif fr == ForgetReason.CONFLICT:
            # facade 不接 conflict(需要新/旧 importance),改走 key
            result = await self._forgetting.forget_by_user_request(key)
        else:
            result = await self._forgetting.forget_by_user_request(key)
        return {
            "requested": result.requested,
            "forgotten": result.forgotten,
            "skipped": result.skipped,
            "reason": result.reason.value,
            "forgotten_keys": list(result.forgotten_keys),
            "skipped_keys": list(result.skipped_keys),
        }

    async def restore(self, key: str) -> bool:
        """恢复软删除的事实(6.3)。"""
        if self._forgetting is None and self._vacuum is None:
            logger.warning("facade.restore no_service_bound")
            return False
        # 优先 forgetting.restore(Qdrant 主体),fallback 到 vacuum.restore(archived)
        if self._forgetting is not None:
            ok = await self._forgetting.restore(key)
            if ok:
                return True
        if self._vacuum is not None:
            return self._vacuum.restore(key)
        return False

    async def list_deleted(
        self,
        *,
        level: str = "any",
        limit: int = 100,
        older_than_days: int = 0,
    ) -> list[dict[str, Any]]:
        """列软删除的事实(6.3)。"""
        if self._vacuum is None:
            logger.warning("facade.list_deleted no_vacuum_bound")
            return []
        items = self._vacuum.list_deleted(
            level=level, limit=limit, older_than_days=older_than_days,
        )
        return [it.to_dict() for it in items]

    async def purge_now(
        self,
        key: str,
        *,
        confirm: str = "no",
    ) -> bool:
        """立即物理删(6.3,跳过 7+30 天反悔期)。"""
        if self._vacuum is None:
            logger.warning("facade.purge_now no_vacuum_bound")
            return False
        return self._vacuum.purge_now(key, confirm=confirm)

    async def vacuum_stats(self) -> dict[str, int]:
        """返回容量统计(6.3)。"""
        if self._vacuum is None:
            logger.warning("facade.vacuum_stats no_vacuum_bound")
            return {}
        return self._vacuum.vacuum_stats()

    async def vacuum_once(
        self,
        *,
        dry_run: bool = False,
    ) -> dict[str, Any]:
        """跑一次 vacuum(6.3,默认 dry_run=True 推荐先看)。"""
        if self._vacuum is None:
            logger.warning("facade.vacuum_once no_vacuum_bound")
            return {"dry_run": dry_run, "scanned_total": 0, "to_archive": 0, "to_purge": 0}
        report = self._vacuum.vacuum_once(dry_run=dry_run)
        return report.to_dict()

    async def count_deleted_by_age(
        self,
        *,
        level: str = "any",
    ) -> dict[str, int]:
        """按软删除时长分桶统计(6.4 增强,见 CLI age-summary 子命令)。"""
        if self._vacuum is None:
            logger.warning("facade.count_deleted_by_age no_vacuum_bound")
            return {}
        return self._vacuum.count_deleted_by_age(level=level)

    async def bulk_purge_before(
        self,
        *,
        older_than_days: int,
        confirm: str = "no",
    ) -> dict[str, Any]:
        """按软删除时长批量物理删(6.4 增强,见 CLI purge-before 子命令)。"""
        if self._vacuum is None:
            logger.warning("facade.bulk_purge_before no_vacuum_bound")
            return {"requested": 0, "purged": 0, "skipped": 0, "errors": ["no_vacuum"], "dry_run": True}
        return self._vacuum.bulk_purge_before(
            older_than_days=older_than_days, confirm=confirm,
        )

    async def bulk_purge_archived(
        self,
        *,
        older_than_days: int = 30,
        confirm: str = "no",
    ) -> dict[str, Any]:
        """按 archived 时长批量物理删(6.4 增强,见 CLI purge-archived 子命令)。"""
        if self._vacuum is None:
            logger.warning("facade.bulk_purge_archived no_vacuum_bound")
            return {"requested": 0, "purged": 0, "errors": ["no_vacuum"], "dry_run": True}
        return self._vacuum.bulk_purge_archived(
            older_than_days=older_than_days, confirm=confirm,
        )


# ---------------------------------------------------------------------------
# 时间语义渲染辅助(🆕 2026-11-04)
# ---------------------------------------------------------------------------


def _describe_valid_at(valid_at: str) -> str:
    """把 valid_at 编码值翻译成**人能读、LLM 能懂**的一句话。

    编码值 → 中文描述:

    ==============================  ====================================
    编码                            描述
    ==============================  ====================================
    ``2026-01-01``                 "生效于 2026-01-01"
    ``2026-11-09/2026-11-15``      "生效于 2026-11-09 至 2026-11-15"
    ``recurring:01-29``            "每年 01-29 生效"
    ``permanent``                  "长期有效"
    ==============================  ====================================

    为什么给 LLM 看中文而不是原始编码:
    LLM 的语义理解基于自然语言。``recurring:01-29`` 这种自造编码
    对 LLM 来说是**弱语义**,翻译成"每年 01-29 生效"才真正起作用。
    """
    v = (valid_at or "").strip()
    if not v:
        return ""
    if v == "permanent":
        return "长期有效"
    if v.startswith("recurring:"):
        md = v[len("recurring:") :]
        return f"每年 {md} 生效"
    if "/" in v:
        start, _, end = v.partition("/")
        return f"生效于 {start} 至 {end}"
    return f"生效于 {v}"


__all__ = ["MemoryFacade", "MemoryContext"]
