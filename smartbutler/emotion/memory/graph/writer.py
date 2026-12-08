"""🆕 Phase 9:图的落库 —— 批内消解 + 单事务批写 + 幂等。

**批内消解为什么必须自己做**(design §5.4):

DeepWiki 对 Graphiti bulk 模式的诚实评价:

    Key constraint: bulk processing trades completeness of cross-episode
    temporal invalidation for throughput. Edge invalidation and deduplication
    happen per episode within the batch, but episodes within the same batch
    **do not see each other's newly added edges** during resolution.

我们的规避:task 内的边在**落库前**先在内存做一轮判重,再统一写库。

附注:Graphiti 至今有未修的 bug(#1872)—— bulk 路径下完全相同的 fact
会被写成两条边。说明这套机制本身不完美,批内消解要自己写对。
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import UTC, datetime
from typing import Any

from smartbutler.emotion.memory.graph.contradiction import ContradictionResolver
from smartbutler.emotion.memory.graph.extractor import ExtractionResult
from smartbutler.emotion.memory.graph.models import (
    SYMMETRIC_EDGE_TYPES,
    GraphEdge,
    GraphEdgeCandidate,
    GraphNode,
    NodeAttribute,
    make_edge_id,
)
from smartbutler.emotion.memory.graph.resolver import PersonResolver
from smartbutler.emotion.memory.graph.store import GraphStore
from smartbutler.utils.logging import get_logger

logger = get_logger(__name__)


def _now_iso() -> str:
    return datetime.now(UTC).isoformat()


#: 亲属类谓词 —— 方向有语义:"王秀英是我的母亲" = 王秀英 --IS_MOTHER_OF--> 我
#:
#: 这类谓词**不能**自由翻转(翻转语义就反了),所以统一存成
#: 「另一个人 --谓词--> 说话人」。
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


#: 🆕 2026-12-04:fact 里的"我儿子/我女儿"等**反向亲属说法** → 正确的谓词
#:
#: LLM 偶尔会把"张伟是我儿子"抽成 ``我 --IS_MOTHER_OF--> 张伟``。
#: 按谓词语义读作"我是张伟的母亲" —— **说反了**(我是他妈妈,
#: 没错;但这条边挂在"我"上,读图的人会理解成"张伟是我妈")。
#:
#: 正确写法是 ``张伟 --IS_CHILD_OF--> 我``。
#:
#: 这里做**纯字符串**的兜底修正 —— 不依赖 LLM 抽得对。
#: 判据:fact 里出现"我儿子/我女儿/我的儿子…"这类词,但谓词却是
#: 父母向的 → 换成子女向的谓词。
_INVERSE_CHILD_MARKERS = (
    "我儿子", "我女儿", "我的儿子", "我的女儿",
    "我孩子", "我的孩子", "我的子女",
)
_PARENT_PREDICATES = frozenset({"IS_MOTHER_OF", "IS_FATHER_OF", "IS_PARENT_OF"})


def _fix_inverse_child_predicate(relation_type: str, fact: str) -> str:
    """修正"子女向 fact 配父母向谓词"的方向错误。

    例:
        fact = "张伟是我儿子",relation_type = "IS_MOTHER_OF"
        → 返回 "IS_CHILD_OF"

    ⚠️ 只在 fact **明确出现子女说法**时才改 —— 不做更激进的
    语义推断(避免把正常的关系改坏)。

    Args:
        relation_type: 原谓词。
        fact: 事实句。

    Returns:
        修正后的谓词;没问题就原样返回。
    """
    if relation_type not in _PARENT_PREDICATES:
        return relation_type
    if not fact:
        return relation_type
    if not any(marker in fact for marker in _INVERSE_CHILD_MARKERS):
        return relation_type
    logger.info(
        "graph_writer.fix_inverse_child_predicate %s -> IS_CHILD_OF fact=%s",
        relation_type, fact,
    )
    return "IS_CHILD_OF"


def _canonical_direction(
    relation_type: str,
    source_id: str,
    target_id: str,
    speaker: str,
    store: Any | None = None,
) -> tuple[str, str]:
    """把边的方向归一成**唯一**的表示(同一关系只可能有一条边)。

    为什么需要(2026-12-02 探针实测):

    - LLM 抽图写的是 ``王秀英 --IS_MOTHER_OF--> 我``
    - ``resolve_person`` tool 写的是 ``我 --IS_MOTHER_OF--> 王秀英``

    同一个关系,两个方向 → 两个不同的 edge_id → 两条边并存。
    召回时"我认识的人"会重复,节点 summary 也会重复。

    归一规则(按优先级):

    1. **对称谓词**(朋友/同事/认识…):方向无意义 —— 按 node_id
       **字典序**固定成 ``min → max``,两条通路必然得到同一个方向。
    2. **亲属谓词**(母亲/父亲/配偶…):方向有语义 —— 固定存成
       「另一个人 --谓词--> 说话人」(跟 LLM 抽图的写法对齐)。
    3. 其他谓词:原样返回(方向本身携带信息,如 ``REPORTS_TO``)。

    Args:
        relation_type: 谓词。
        source_id: 原 source。
        target_id: 原 target。
        speaker: 说话人 user_id。

    Returns:
        ``(source_id, target_id)`` —— 可能是交换过的。
    """
    # 1) 对称谓词 —— 按 id 排序,方向无关
    if relation_type in SYMMETRIC_EDGE_TYPES:
        if source_id > target_id:
            return (target_id, source_id)
        return (source_id, target_id)

    # 2) 亲属谓词 —— 固定「别人 --谓词--> 说话人」
    if relation_type in _FAMILY_PREDICATES:
        if not speaker:
            return (source_id, target_id)
        # ⚠️ 不能硬编码 f"person:{speaker}" 当说话人节点 id ——
        # 说话人的节点 id 可能是别的形态:
        #   - ``person:spk_xxx``      (声纹锚点)
        #   - ``person:name:<hash>``   (先按名字建的,后来才绑了声纹)
        # 后者经 ``VoiceBinding.bind_voice`` 升级后 user_id 还是
        # speaker,但 node_id 保持不变 —— 这时硬编码比对会失配,
        # 亲属边方向就归一错了(同一个关系在两条通路里两个方向
        # → 两条边并存)。
        #
        # 所以按 **user_id** 判断谁是说话人,而不是按 id 形态。
        speaker_node = _speaker_node_id(source_id, target_id, speaker, store)
        # 已经是「别人 --谓词--> 说话人」→ 不动
        if target_id == speaker_node:
            return (source_id, target_id)
        # 「说话人 --谓词--> 别人」→ 翻过来
        if source_id == speaker_node:
            return (target_id, source_id)
        return (source_id, target_id)

    # 3) 其他 —— 原样
    return (source_id, target_id)


def _speaker_node_id(
    source_id: str,
    target_id: str,
    speaker: str,
    store: Any | None = None,
) -> str:
    """在两个端点里找出"哪个是说话人"。

    说话人节点通过 ``user_id == speaker`` 识别 —— 不能靠 node_id 形态
    (见 :func:`_canonical_direction` 里的说明)。

    Args:
        source_id: 边的一端。
        target_id: 边的另一端。
        speaker: 说话人 user_id。
        store: 图库(可选)—— 用来按 user_id 反查节点的真实 id。

    Returns:
        说话人节点的 id;两个端点都不是说话人时返回空串。
    """
    if not speaker:
        return ""
    candidates = (source_id, target_id)
    # 便宜的形态先判断:``person:<speaker>``
    for node_id in candidates:
        if node_id and node_id == f"person:{speaker}":
            return node_id
    # 形态不匹配 → 按 user_id 反查(说话人的节点可能是名字锚点形态)
    if store is not None:
        speaker_node = store.find_node_by_user_id(speaker)
        if speaker_node is not None and speaker_node.node_id in candidates:
            return speaker_node.node_id
    return ""


class GraphWriter:
    """把抽取结果落库。

    职责:
    1. **批内消解** —— task 内的边先在内存判重(同端点 + 谓词 + fact)
    2. **节点解析** —— 人名 → node_id
    3. **矛盾消解** —— 与已有边判重/判矛盾(可选,注入 resolver)
    4. **幂等落库** —— 同 edge_id 只追加 task_ids
    5. **summary 聚合** —— 节点 summary = 活跃边 fact 句聚合(供消歧时描述)
    """

    def __init__(
        self,
        store: GraphStore,
        resolver: PersonResolver,
        contradiction: ContradictionResolver | None = None,
    ) -> None:
        self._store = store
        self._resolver = resolver
        self._contradiction = contradiction

    async def write_task(
        self,
        *,
        task_id: str,
        result: ExtractionResult,
        speaker: str = "",
        valid_at: str | None = None,
    ) -> tuple[int, int]:
        """落库一个 task 的抽取结果。

        Args:
            task_id: task id(溯源 + 幂等键)。
            result: 抽取结果。
            speaker: 说话人 user_id(边的 speaker 字段)。
            valid_at: 关系在现实中成立的时间(复用 fact 的 valid_at,决策④)。

        Returns:
            ``(节点数, 边数)`` —— 实际新增/复用的节点数与新增边数。
        """
        if not task_id:
            return (0, 0)

        # 幂等:同一 task 不重复抽
        if self._store.has_task(task_id):
            logger.info("graph_writer.skip_duplicate task_id=%s", task_id)
            return (0, 0)

        try:
            return await self._write_task_inner(
                task_id=task_id,
                result=result,
                speaker=speaker,
                valid_at=valid_at,
            )
        except Exception as e:  # noqa: BLE001
            logger.warning("graph_writer.write_failed task_id=%s err=%s", task_id, e)
            self._store.log_task(task_id, status="failed")
            return (0, 0)

    async def _write_task_inner(
        self,
        *,
        task_id: str,
        result: ExtractionResult,
        speaker: str,
        valid_at: str | None,
    ) -> tuple[int, int]:
        # 1) 批内消解(内存)
        candidates = self._dedupe_in_batch(result.edges)

        # 1.5) 确保说话人节点存在
        #
        # 🆕 2026-12-02:LLM 抽出来的"我"会被换成 speaker 的 user_id
        # (extractor._replace_first_person)。如果图里还没有这个人的
        # 声纹锚定节点,解析器就只会按名字哈希建出
        # ``person:name:<hash(user_id)>`` —— 一个和真身重名的分身。
        # 所以这里先把 ``person:<speaker>`` 建出来。
        #
        # 🆕 2026-12-04(方案 A):节点名用**真实显示名**(声纹档案里登记的
        # 名字),不再一律叫"我"。
        #
        # ⚠️ 为什么:所有说话人节点都叫"我" → 多用户场景下图里有一堆
        # 同名"我"节点 → 召回时按名字匹配("节点名出现在 query 里")
        # 会**同时命中所有说话人节点**,把别人的关系串台进来。
        #
        # 详见 ``facade._collect_graph_edges`` 路径 2 的说明。
        if speaker:
            existing = self._store.find_node_by_user_id(speaker)
            if existing is None:
                self._store.upsert_node(
                    GraphNode(
                        node_id=f"person:{speaker}",
                        name=await self._speaker_display_name(speaker),
                        user_id=speaker,
                        voice_bound=True,
                    )
                )
            elif existing.name == "我":
                # 🆕 老数据:节点名是"我" → 顺手升级成真实显示名。
                #
                # 只在**拿到真实名字**时才改 —— 拿不到就保持"我",
                # 避免把节点名改成 user_id 之类的垃圾值。
                display_name = await self._speaker_display_name(speaker)
                if display_name and display_name != existing.name:
                    existing.name = display_name
                    self._store.upsert_node(existing)

        # 2) 节点解析 + 收集要建的节点
        node_map: dict[str, GraphNode] = {}   # 人名 → 节点
        resolved_edges: list[tuple[GraphEdgeCandidate, str, str]] = []

        for cand in candidates:
            src_node = await self._resolve_or_create(cand.source, node_map)
            tgt_node = await self._resolve_or_create(cand.target, node_map)
            if src_node is None or tgt_node is None:
                continue
            if src_node.node_id == tgt_node.node_id:
                continue
            resolved_edges.append((cand, src_node.node_id, tgt_node.node_id))

        # 3) 落节点
        for node in node_map.values():
            self._store.upsert_node(node)

        # 3.5) 🆕 2026-12-07 落属性
        #
        # 属性是**节点自己**的性质,不走边 —— 所以独立于边的流程,
        # 也不参与矛盾消解(属性没有"矛盾"概念,只有"值被覆盖")。
        #
        # 归属:属性 owner 是**人名**,要用和边端点**同一套解析**
        # (否则会建出分身节点)。
        n_attr = 0
        for owner_name, attrs in result.attributes.items():
            owner_node = await self._resolve_or_create(owner_name, node_map)
            if owner_node is None:
                continue
            for key, cand in attrs.items():
                owner_node.attributes[key] = NodeAttribute(
                    value=cand.value,
                    updated_at=valid_at or _now_iso(),
                    fact=cand.fact,
                    source=task_id,
                )
                n_attr += 1
            # ⚠️ upsert_node 是**合并**语义(新的覆盖旧的),
            # 所以要在设置完属性**之后**再落库。
            self._store.upsert_node(owner_node)

        # 4) 落边(先过矛盾消解)
        new_edges = 0
        for cand, src_id, tgt_id in resolved_edges:
            # 🆕 2026-12-04:先修正"反向亲属谓词"。
            #
            # LLM 偶尔把"张伟是我儿子"抽成 ``我 --IS_MOTHER_OF--> 张伟``
            # —— 按谓词语义读作"张伟是我妈",说反了。正确的应是
            # ``张伟 --IS_CHILD_OF--> 我``。
            #
            # ⚠️ 必须在方向归一**之前**修 —— 因为归一按谓词决定方向,
            # 谓词错了方向就跟着错。
            relation_type = _fix_inverse_child_predicate(
                cand.relation_type, cand.fact,
            )

            # ⚠️ 方向归一 —— 同一个关系,两条通路(LLM 抽图 / resolve_person
            # tool)给出的方向可能相反:
            #     LLM:  王秀英 --IS_MOTHER_OF--> 我
            #     tool: 我    --IS_MOTHER_OF--> 王秀英
            # 不归一的话,它们是两个不同的 edge_id → 两条边并存,
            # 召回重复、summary 重复、"我认识几个人" 统计翻倍。
            #
            # 归一规则:亲属类谓词(谁是谁的什么)固定存成
            #     「被指认的那个人 --IS_MOTHER_OF--> 说话人」
            # 也就是跟 LLM 抽图的写法对齐(tool 侧也照此改造)。
            src_id, tgt_id = _canonical_direction(
                relation_type, src_id, tgt_id, speaker, self._store,
            )
            edge_id = make_edge_id(src_id, relation_type, tgt_id)
            edge = GraphEdge(
                edge_id=edge_id,
                source_id=src_id,
                target_id=tgt_id,
                relation_type=relation_type,
                fact=cand.fact,
                speaker=speaker,
                valid_at=valid_at,
                created_at=_now_iso(),
                task_ids=[task_id],
            )

            # 矛盾消解:重复则合并,矛盾则先失效旧边
            if self._contradiction is not None:
                try:
                    outcome = await self._contradiction.resolve(
                        new_edge=edge, valid_at=valid_at
                    )
                    if outcome == "merged":
                        continue
                except Exception as e:  # noqa: BLE001
                    logger.warning(
                        "graph_writer.contradiction_failed task_id=%s err=%s",
                        task_id, e,
                    )

            if self._store.upsert_edge(edge):
                new_edges += 1

        # 5) 更新受影响节点的 summary
        touched = {src_id for _, src_id, _ in resolved_edges}
        touched |= {tgt_id for _, _, tgt_id in resolved_edges}
        for node_id in touched:
            self._refresh_summary(node_id)

        # 6) 幂等日志
        self._store.log_task(
            task_id,
            node_count=len(node_map),
            edge_count=new_edges,
            status="ok",
        )

        logger.info(
            "graph_writer.written task_id=%s nodes=%s edges=%s attrs=%s "
            "dropped_endpoint=%s dropped_predicate=%s",
            task_id, len(node_map), new_edges, n_attr,
            result.dropped_invalid_endpoint, result.dropped_unknown_predicate,
        )
        return (len(node_map), new_edges)

    # ------------------------------------------------------------------
    # 批内消解
    # ------------------------------------------------------------------

    async def _speaker_display_name(self, speaker: str) -> str:
        """说话人的真实显示名(查声纹档案)。

        用途:给说话人节点起真实名字,而不是所有人都叫"我"(方案 A)。

        ⚠️ 查不到时**回退成"我"** —— 保留旧行为总比把节点名写成
        user_id 之类的垃圾值好。而且"我"这个名字在召回时反而
        有用(见 ``facade._collect_graph_edges`` 路径 2 的说明):
        问"我妈怎么样"时,"我"能命中说话人节点。
        """
        if not speaker:
            return "我"
        resolver = self._resolver
        if resolver is None:
            return "我"
        getter = getattr(resolver, "display_name_for", None)
        if getter is None:
            return "我"
        try:
            name = await getter(speaker)
        except Exception as e:  # noqa: BLE001
            logger.warning(
                "graph_writer.speaker_display_name_failed user_id=%s err=%s",
                speaker, e,
            )
            return "我"
        return name or "我"

    @staticmethod
    def _dedupe_in_batch(
        edges: Sequence[GraphEdgeCandidate],
    ) -> list[GraphEdgeCandidate]:
        """task 内的边在内存判重。

        判据:**同 (source, relation_type, target)** → 视为同一条边。

        ⚠️ **2026-12-02 修**:原来还要求 fact 归一化后相同,于是
        同一条关系的两种说法在同一个 task 里也能共存 —— 但落库时
        它们的 edge_id 相同(边 id 只由端点+谓词决定),第二条会
        把第一条的 fact **顶掉**(谁的更长用谁)。结果就是:
        批内先来的详细句被后来的干巴句覆盖,或者反过来,取决于顺序。

        现在直接按三元组去重,并**保留信息量最大的那条 fact**
        (长度 ≈ 信息量的可靠代理),语义上的真正冲突交给矛盾消解器。

        这是对 Graphiti bulk 缺陷(#1872)的规避 —— 那里完全相同的 fact
        会被写成两条边。
        """
        best: dict[tuple[str, str, str], GraphEdgeCandidate] = {}
        order: list[tuple[str, str, str]] = []
        for cand in edges:
            key = (cand.source, cand.relation_type, cand.target)
            prev = best.get(key)
            if prev is None:
                best[key] = cand
                order.append(key)
            elif len(cand.fact) > len(prev.fact):
                best[key] = cand
        return [best[k] for k in order]

    # ------------------------------------------------------------------
    # 节点解析
    # ------------------------------------------------------------------

    async def _resolve_or_create(
        self,
        name: str,
        node_map: dict[str, GraphNode],
    ) -> GraphNode | None:
        """解析人名 → 节点(带本批缓存)。

        缓存的作用:同一个 task 里反复提到同一个人时,解析结果一致,
        不会出现"前半批用 node_id A、后半批用 node_id B"的分裂。
        """
        if name in node_map:
            return node_map[name]

        node = await self._resolver.resolve(name)
        if node is None:
            return None
        node_map[name] = node
        return node

    # ------------------------------------------------------------------
    # summary 聚合
    # ------------------------------------------------------------------

    def _refresh_summary(self, node_id: str) -> None:
        """重算节点 summary = 活跃边 fact 句聚合。

        summary 用于**向用户描述这个人**(同名消歧时问"是不是这个人:
        张伟,我的同事,在XX公司工作?")—— 所以必须来自图里的真实关系,
        不能编造。

        Args:
            node_id: 节点 id。
        """
        edges = self._store.find_edges_for_node(node_id, only_active=True, limit=20)
        facts: list[str] = []
        for e in edges:
            fact = e.fact.strip()
            if fact and fact not in facts:
                facts.append(fact)
        summary = "; ".join(facts[:5])
        node = self._store.get_node(node_id)
        if node is None:
            return
        if node.summary == summary:
            return
        node.summary = summary
        self._store.upsert_node(node)


__all__ = ["GraphWriter"]
