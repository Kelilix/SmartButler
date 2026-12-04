"""🆕 记忆图诊断脚本 —— 模拟真实多轮对话,看清图里到底记录了什么。

## 为什么需要这个脚本

图记忆是**增强层**:抽图失败不报错、抽少了不报警、节点建错了也不出声。
线上只能"感觉到管家好像不太认识我的人",但**具体错在哪**看不见。

这个脚本把整条链路真跑一遍:

    多轮对话(真实 LLM)
      → 写入短期记忆(checkpointer)
      → TaskSegmenter judge 切 task(真实 LLM)
      → task 完成 → ON_TASK_COMPLETE
      → GraphExtractHook 抽图(真实 LLM)
      → GraphWriter 落图(SQLite)
      → 打印图里到底有什么

然后打印:

- 每个 task 的判定结果(切成了什么 task)
- 图里的**节点**(人物)—— id / 名字 / 别名 / 是否绑声纹 / summary
- 图里的**边**(关系)—— 谁 --关系--> 谁 / fact 句 / 溯源 task
- **人名 → node_id** 的映射表(这是判断"有没有把同一个人建成两个节点"的关键)
- 两条写入通路的对比(resolve_person tool vs 自动抽图)

## 用法

    # 用真实 LLM 跑(需要 .env 配好 API key)
    python -m smartbutler.scripts.graph_probe

    # 只跑抽图环节(不跑对话,快)
    python -m smartbutler.scripts.graph_probe --extract-only

    # 指定场景
    python -m smartbutler.scripts.graph_probe --scenario family

## 数据隔离

所有数据写到 ``data/graph_probe/`` 下,**不碰**正式的 ``data/memory/graph.db``。
跑完可以整个目录删掉。

Author: SmartButler Team
Date: 2026-12-02
"""

from __future__ import annotations

import argparse
import asyncio
import dataclasses
import json
import shutil
import sqlite3
import sys
import time
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

# ---------------------------------------------------------------------------
# Windows 控制台 UTF-8 —— 不设的话中文输出会变成乱码(GBK 默认码页)
# ---------------------------------------------------------------------------
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8")  # type: ignore[union-attr]
    except (AttributeError, ValueError):
        pass


# ---------------------------------------------------------------------------
# 场景定义
# ---------------------------------------------------------------------------


@dataclass
class Turn:
    """一轮对话。

    Attributes:
        user: 用户说的话。
        expect_person: 期望被识别成图中节点的人名(用于事后核对,空=不期望)。
        note: 这轮的意图说明(打印用)。
    """

    user: str
    expect_person: str = ""
    note: str = ""


@dataclass
class Scenario:
    """一个完整场景(多轮对话 + 期望)。"""

    name: str
    title: str
    turns: list[Turn] = field(default_factory=list)
    #: 期望图里出现的人名集合(用于自动判定"有没有丢")
    expect_names: list[str] = field(default_factory=list)
    #: 期望出现的关系(用 (source_name, relation_type) 粗略匹配)
    expect_relations: list[tuple[str, str]] = field(default_factory=list)


#: 🆕 场景一:家庭 + 同事 + 朋友(多人物、多轮沉淀)
SCENARIO_FAMILY = Scenario(
    name="family",
    title="家庭 / 同事 / 朋友 —— 多人物多轮关系沉淀",
    turns=[
        Turn(
            user="我妈妈叫王秀英，在家帮我带孩子。",
            expect_person="王秀英",
            note="介绍母亲 —— 应建节点 + IS_MOTHER_OF 边",
        ),
        Turn(
            user="我爸爸叫李建国，在中科院工作。",
            expect_person="李建国",
            note="介绍父亲 —— 应建节点 + IS_FATHER_OF 边",
        ),
        Turn(
            user="我同事张伟帮我review了方案，他人挺好的。",
            expect_person="张伟",
            note="介绍同事 —— 应建节点 + IS_COLLEAGUE_OF / WORKS_WITH 边",
        ),
        Turn(
            user="王秀英是我妈，这个我之前说过了。",
            expect_person="王秀英",
            note="重复提及 —— 应复用同一节点(不该出现第二个'王秀英')",
        ),
        Turn(
            user="我大学室友叫陈磊，好久没联系了。",
            expect_person="陈磊",
            note="新人物 —— 应建节点 + IS_FRIEND_OF 边",
        ),
    ],
    expect_names=["王秀英", "李建国", "张伟", "陈磊"],
    expect_relations=[
        ("王秀英", "IS_MOTHER_OF"),
        ("李建国", "IS_FATHER_OF"),
    ],
)


#: 🆕 场景二:同名歧义(最容易出问题的场景)
SCENARIO_AMBIGUOUS = Scenario(
    name="ambiguous",
    title="同名不同人 —— 张伟到底是哪个张伟",
    turns=[
        Turn(
            user="我同事张伟是后端工程师。",
            expect_person="张伟",
            note="第一个张伟 —— 应建节点",
        ),
        Turn(
            user="我客户张伟是采购经理。",
            expect_person="张伟",
            note="第二个张伟(不同人) —— 应触发 needs_confirmation 或建区分节点",
        ),
        Turn(
            user="不是同一个人。",
            expect_person="",
            note="用户澄清 —— 应建第二个带 #2 后缀的节点",
        ),
        Turn(
            user="还有个朋友也叫张伟，做投资的。",
            expect_person="张伟",
            note="第三个张伟 —— 进一步验证区分能力",
        ),
    ],
    expect_names=["张伟"],
)


#: 🆕 场景三:关系演进(矛盾消解)
SCENARIO_EVOLUTION = Scenario(
    name="evolution",
    title="关系演进 —— 离职 / 换部门 / 复合关系",
    turns=[
        Turn(
            user="我同事赵敏在市场部，我们经常一起讨论方案。",
            expect_person="赵敏",
            note="初始关系 —— IS_COLLEAGUE_OF",
        ),
        Turn(
            user="赵敏上个月离职了，现在去她自己开的公司了。",
            expect_person="赵敏",
            note="关系终结 —— 旧边应被标记失效(invalid_at),历史保留",
        ),
        Turn(
            user="我现在跟赵敏算是朋友了，保持联系。",
            expect_person="赵敏",
            note="新关系 —— IS_FRIEND_OF(与失效的旧边并存)",
        ),
    ],
    expect_names=["赵敏"],
)


#: 🆕 场景四:声纹已登记的人 —— 验证路径 A(声纹档案命中)
#:
#: 张伟已经录了声纹(``spk_a3f9``)。这时对话里提到"张伟",
#: 期望解析到 ``person:spk_a3f9``(他的声纹锚点节点),
#: 而不是按名字新建一个 ``person:name:<hash("张伟")>``。
SCENARIO_VOICEPRINT = Scenario(
    name="voiceprint",
    title="声纹已登记 —— 人名应解析到声纹锚点节点",
    turns=[
        Turn(
            user="我同事张伟帮我review了方案。",
            expect_person="张伟",
            note="张伟已录声纹 → 应解析到 person:spk_a3f9,不该新建名字节点",
        ),
        Turn(
            user="张伟人挺好的，我们配合默契。",
            expect_person="张伟",
            note="重复提及 —— 应复用同一个 spk 节点(全图只有一个张伟)",
        ),
        Turn(
            user="我妈妈叫王秀英，在家帮我带孩子。",
            expect_person="王秀英",
            note="王秀英**没**录声纹 → 应建 person:name:<hash> 无声纹节点",
        ),
    ],
    expect_names=["张伟", "王秀英"],
)


SCENARIOS: dict[str, Scenario] = {
    "family": SCENARIO_FAMILY,
    "ambiguous": SCENARIO_AMBIGUOUS,
    "evolution": SCENARIO_EVOLUTION,
    "voiceprint": SCENARIO_VOICEPRINT,
}


# ---------------------------------------------------------------------------
# 打印辅助
# ---------------------------------------------------------------------------

_LINE = "=" * 78


def _section(title: str) -> None:
    print(f"\n{_LINE}\n{title}\n{_LINE}")


def _step(msg: str) -> None:
    print(f"  · {msg}")


# ---------------------------------------------------------------------------
# 数据隔离
# ---------------------------------------------------------------------------

#: 诊断数据目录(相对项目根)
PROBE_DIR = Path("data/graph_probe")


def _prepare_dirs(keep: bool) -> tuple[Path, Path]:
    """准备隔离的数据目录。

    Args:
        keep: True=保留已有数据(可对比多次运行);False=先清空。

    Returns:
        ``(data_dir, qdrant_path)``
    """
    data_dir = PROBE_DIR / "memory"
    qdrant_path = PROBE_DIR / "qdrant"
    if not keep:
        if PROBE_DIR.exists():
            shutil.rmtree(PROBE_DIR, ignore_errors=True)
    data_dir.mkdir(parents=True, exist_ok=True)
    qdrant_path.mkdir(parents=True, exist_ok=True)
    return data_dir, qdrant_path


# ---------------------------------------------------------------------------
# 图内容读取 & 打印
# ---------------------------------------------------------------------------


def _read_graph(graph_db: Path) -> dict[str, Any]:
    """直接读 SQLite,把图内容捞出来。

    刻意**不**用 ``GraphStore`` 的公开 API —— 那些 API 是给业务用的,
    诊断脚本要看到**原始行**(包括 task_ids / invalid_at / embedding 有无)。

    Args:
        graph_db: graph.db 路径。

    Returns:
        ``{"nodes": [...], "edges": [...], "tasks": [...]}``
    """
    if not graph_db.exists():
        return {"nodes": [], "edges": [], "tasks": []}

    conn = sqlite3.connect(f"file:{graph_db.as_posix()}?mode=ro", uri=True, timeout=5.0)
    conn.row_factory = sqlite3.Row
    try:
        nodes = [dict(r) for r in conn.execute("SELECT * FROM graph_entities").fetchall()]
        edges = [dict(r) for r in conn.execute("SELECT * FROM graph_edges").fetchall()]
        tasks = [dict(r) for r in conn.execute("SELECT * FROM graph_task_log").fetchall()]
    except sqlite3.Error as e:
        print(f"⚠️ 读图失败: {e}")
        return {"nodes": [], "edges": [], "tasks": []}
    finally:
        conn.close()
    return {"nodes": nodes, "edges": edges, "tasks": tasks}


def _print_graph(graph: dict[str, Any]) -> None:
    """打印图内容。"""
    nodes = graph["nodes"]
    edges = graph["edges"]
    tasks = graph["tasks"]

    _section("📊 图统计")
    bound = sum(1 for n in nodes if n.get("voice_bound"))
    alive = sum(1 for e in edges if not e.get("invalid_at"))
    print(f"  节点: {len(nodes)}  (绑定声纹: {bound})")
    print(f"  边:   {len(edges)}  (活跃: {alive} / 失效: {len(edges) - alive})")
    print(f"  已抽 task: {len(tasks)}")

    # ---- 节点 ----
    _section("👤 节点(人物)")
    if not nodes:
        print("  (空) —— 图里一个人都没有 ❌")
    for n in sorted(nodes, key=lambda x: x.get("created_at") or ""):
        bound_mark = "🔊" if n.get("voice_bound") else "  "
        print(f"  {bound_mark} {n.get('name')!r}")
        print(f"      node_id={n.get('node_id')}")
        print(f"      user_id={n.get('user_id') or '-'}  voice_bound={bool(n.get('voice_bound'))}")
        aliases = json.loads(n.get("aliases") or "[]")
        if aliases:
            print(f"      aliases={aliases}")
        if n.get("summary"):
            print(f"      summary={n['summary']}")

    # ---- 边 ----
    _section("🔗 边(关系)")
    if not edges:
        print("  (空) —— 一条关系都没有 ❌")
    node_map = {n.get("node_id"): n for n in nodes}
    for e in edges:
        src = node_map.get(e.get("source_id"))
        tgt = node_map.get(e.get("target_id"))
        src_name = src.get("name") if src else e.get("source_id")
        tgt_name = tgt.get("name") if tgt else e.get("target_id")
        dead = "  [已失效]" if e.get("invalid_at") else ""
        print(f"  {src_name} --[{e.get('relation_type')}]--> {tgt_name}{dead}")
        print(f"      fact: {e.get('fact')}")
        print(f"      speaker={e.get('speaker') or '-'}  task_ids={e.get('task_ids')}")
        if e.get("invalid_at"):
            print(f"      invalid_at={e.get('invalid_at')}")

    # ---- 抽图日志 ----
    if tasks:
        _section("📝 抽图幂等日志(每个 task 抽到什么)")
        for t in tasks:
            print(
                f"  {t.get('task_id')}  nodes={t.get('node_count')} "
                f"edges={t.get('edge_count')} status={t.get('status')}"
            )


def _print_name_map(graph: dict[str, Any]) -> None:
    """打印「人名 → node_id」映射 —— 判断有没有把同一个人拆成两个节点的关键。"""
    _section("🗺️  人名 → node_id 映射(检查有没有把同一个人建成两个节点)")
    nodes = graph["nodes"]
    by_name: dict[str, list[str]] = {}
    for n in nodes:
        names = [n.get("name") or ""]
        try:
            names += json.loads(n.get("aliases") or "[]")
        except (TypeError, ValueError):
            pass
        # ⚠️ name 和 aliases 常常含同一个字符串(建节点时别名会带上主名)——
        # 直接算会误判成"同名多个节点"。这里按 node_id 去重。
        seen_ids: set[str] = set()
        for nm in names:
            if not nm:
                continue
            bucket = by_name.setdefault(nm, [])
            if n.get("node_id") not in seen_ids:
                seen_ids.add(n.get("node_id"))
                bucket.append(n.get("node_id"))

    if not by_name:
        print("  (空)")
        return
    for nm in sorted(by_name):
        ids = by_name[nm]
        flag = ""
        if len(ids) > 1:
            flag = "  ⚠️ 同名多个节点(可能是同名不同人,也可能该合并)"
        print(f"  {nm!r} → {len(ids)} 个节点{flag}")
        for nid in ids:
            print(f"      {nid}")


# ---------------------------------------------------------------------------
# 场景核对
# ---------------------------------------------------------------------------


def _check_expectations(scenario: Scenario, graph: dict[str, Any]) -> list[str]:
    """核对图内容是否符合场景预期。

    Returns:
        问题列表(空 = 全过)。
    """
    problems: list[str] = []
    nodes = graph["nodes"]
    edges = graph["edges"]

    all_names: set[str] = set()
    for n in nodes:
        all_names.add(n.get("name") or "")
        try:
            all_names.update(json.loads(n.get("aliases") or "[]"))
        except (TypeError, ValueError):
            pass

    for name in scenario.expect_names:
        if name not in all_names:
            problems.append(f"人物 {name!r} 没出现在图里(节点名/别名都没有)")

    # 关系核对(用节点名反查,不依赖 node_id 形态)
    name_to_ids: dict[str, set[str]] = {}
    for n in nodes:
        ids = {n.get("node_id")}
        try:
            for a in json.loads(n.get("aliases") or "[]"):
                name_to_ids.setdefault(a, set()).add(n.get("node_id"))
        except (TypeError, ValueError):
            pass
        name_to_ids.setdefault(n.get("name") or "", set()).update(ids)

    for src_name, rel in scenario.expect_relations:
        found = False
        for e in edges:
            if e.get("relation_type") != rel:
                continue
            if e.get("invalid_at"):
                continue
            src_ids = name_to_ids.get(src_name, set())
            if e.get("source_id") in src_ids or e.get("target_id") in src_ids:
                found = True
                break
        if not found:
            problems.append(f"关系 {src_name} --{rel}--> ? 没找到活跃边")

    # 🆕 声纹场景专属核对:已录声纹的人必须落在声纹锚点节点上,
    # 且**全图只能有一个**"张伟"(不能分裂成 spk + name 两个)。
    if scenario.name == "voiceprint":
        zhang_nodes = [
            n for n in nodes
            if (n.get("name") or "") == "张伟"
            or "张伟" in json.loads(n.get("aliases") or "[]")
        ]
        spk_nodes = [n for n in zhang_nodes if n.get("node_id", "").startswith("person:spk_")]
        if len(zhang_nodes) > 1:
            problems.append(
                f"张伟分裂成了 {len(zhang_nodes)} 个节点: "
                f"{[n.get('node_id') for n in zhang_nodes]} —— 应只有 1 个"
            )
        if not spk_nodes:
            problems.append(
                "张伟没落在声纹锚点节点(person:spk_*)上 —— "
                "路径 A(声纹档案命中)没生效"
            )
        else:
            for n in spk_nodes:
                if not n.get("user_id"):
                    problems.append(f"声纹节点 {n.get('node_id')} 没有 user_id")

        # 王秀英**没**录声纹 → 应该是无声纹节点
        wang = [n for n in nodes if (n.get("name") or "") == "王秀英"]
        for n in wang:
            if n.get("voice_bound"):
                problems.append(
                    f"王秀英 {n.get('node_id')} 标了 voice_bound —— "
                    "她没录声纹,应该是无声纹节点"
                )

    return problems


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------


class _FakeProfile:
    """假声纹档案(探针用)。"""

    def __init__(self, user_id: str, display_name: str) -> None:
        self.user_id = user_id
        self.display_name = display_name


class _FakeRegistry:
    """假声纹档案库 —— 模拟"张伟已经录了声纹"。

    ⚠️ 这正是之前**断掉的那一环**:registry 没进 PersonResolver,
    路径 A(声纹档案命中)整个失效 —— 提到"张伟"只会按名字新建节点,
    和真身分裂。探针把它接上,才能验证路径 A 真的能工作。
    """

    def __init__(self, profiles: dict[str, _FakeProfile]) -> None:
        self._profiles = profiles

    async def get_by_display_name(self, name: str) -> _FakeProfile | None:
        return self._profiles.get(name.strip())

    async def get(self, user_id: str) -> _FakeProfile | None:
        """按 user_id 反查档案。

        🆕 2026-12-04:说话人节点用**真实显示名**(方案 A)要靠这个方法。
        缺了它 → 拿不到名字 → 回退成"我" → 探针输出里说话人节点
        全叫"我",看不出方案 A 有没有生效。
        """
        for p in self._profiles.values():
            if p.user_id == user_id:
                return p
        return None


async def _build_memory_system(data_dir: Path, qdrant_path: Path) -> Any:
    """装配记忆系统(隔离目录)。"""
    from smartbutler.capabilities.llm.factory import create_llm
    from smartbutler.config.llm import load_llm_settings
    from smartbutler.config.memory import load_memory_settings
    from smartbutler.emotion.memory.wiring import build_memory_system

    llm_settings = load_llm_settings()
    llm = create_llm(llm_settings)
    settings = load_memory_settings()
    # 🆕 图必须打开 —— 默认是 False(灰度关闭)。
    settings.graph_enabled = True

    system = await build_memory_system(
        settings,
        llm=llm,
        data_dir=data_dir,
        qdrant_path=qdrant_path,
        # 🆕 2026-12-03:接上声纹档案库(路径 A)。张伟已录声纹。
        speaker_registry=_FakeRegistry(
            {"张伟": _FakeProfile("spk_a3f9", "张伟")}
        ),
    )
    return system


async def _run_dialogue(
    system: Any,
    scenario: Scenario,
    *,
    user_id: str,
    session_id: str,
) -> list[dict[str, Any]]:
    """跑多轮对话,每轮后驱动 judge 让 task 判定完成。

    Returns:
        每轮的记录(用户输入 / 管家回复 / task 判定)。
    """
    from smartbutler.capabilities.llm.factory import create_llm
    from smartbutler.config.llm import load_llm_settings
    from smartbutler.emotion.personality.bootstrap import build_orchestrator

    llm_settings = load_llm_settings()
    llm = create_llm(llm_settings)
    orch = build_orchestrator(llm=llm, llm_settings=llm_settings)
    orch.attach_memory_system(system)

    records: list[dict[str, Any]] = []
    for i, turn in enumerate(scenario.turns, start=1):
        print(f"\n  ┌─ 第 {i}/{len(scenario.turns)} 轮")
        print(f"  │ 用户: {turn.user}")
        if turn.note:
            print(f"  │ 意图: {turn.note}")

        t0 = time.monotonic()
        try:
            reply = await orch.ainvoke(
                turn.user,
                user_id=user_id,
                session_id=session_id,
            )
        except Exception as e:  # noqa: BLE001
            print(f"  │ ⚠️ 管家调用失败: {e}")
            reply = ""
        dt = (time.monotonic() - t0) * 1000
        print(f"  │ 管家: {reply[:120]}")
        print(f"  │ 耗时: {dt:.0f}ms")

        records.append({"turn": i, "user": turn.user, "reply": reply, "ms": dt})

        # ---- 驱动 judge:让 task 判定完成 → 触发 ON_TASK_COMPLETE → 抽图 ----
        await _force_task_complete(system, session_id=session_id, turn_no=i)

    return records


async def _force_task_complete(system: Any, *, session_id: str, turn_no: int) -> None:
    """强制跑一次 judge,并让当前 task 判定为完成。

    为什么需要:线上 task 是在**后续**对话里被 judge 判定完成的
    (或 1 小时后周期扫描)。诊断场景里我们等不了,主动推进。

    做法:
    1. 调 ``scheduler.trigger_judge()`` 跑一次 judge(真实 LLM 切 task)
    2. judge 会把 task 判成 ongoing —— 这时手动把 task 标成 completed
       并手动触发 ``ON_TASK_COMPLETE``,等价于 judge 判 complete 的效果
    """
    scheduler = system.scheduler
    task_index = system.task_index
    hooks = system.hooks

    from smartbutler.emotion.memory.hooks import MemoryEventType

    # 1) 先跑一次 judge(让 LLM 切 task,把消息归到正确的 task 里)
    if scheduler is not None:
        try:
            await scheduler._scan_once()  # noqa: SLF001
        except Exception as e:  # noqa: BLE001
            print(f"  │ (judge 失败: {e})")

    # 2) 把本 session 的活跃 task 标完成 → 触发 ON_TASK_COMPLETE → 抽图
    if task_index is None:
        return
    try:
        active = task_index.list_active_tasks()
    except Exception:  # noqa: BLE001
        return

    now = datetime.now(UTC).isoformat()
    for rec in active:
        try:
            completed = dataclasses.replace(rec, status="completed", end_ts=now)
            task_index.upsert_task(completed)
        except Exception as e:  # noqa: BLE001
            print(f"  │ (标 task 完成失败: {e})")
            continue

        try:
            hooks.trigger(
                MemoryEventType.ON_TASK_COMPLETE,
                task_id=rec.task_id,
                category=rec.category,
                content=rec.title,
                status="completed",
                thread_id=session_id,
            )
        except Exception as e:  # noqa: BLE001
            print(f"  │ (触发抽图失败: {e})")
            continue
        print(f"  │ ✔ task {rec.task_id} ({rec.title!r}) 标完成 → 已触发抽图")

    # 3) 等抽图协程跑完(fire-and-forget,内部要调真实 LLM)
    await _wait_for_extraction(system, timeout=60.0)


async def _wait_for_extraction(
    system: Any,
    *,
    timeout: float = 60.0,
    quiet: bool = False,
) -> bool:
    """等抽图协程跑完。

    抽图是 **fire-and-forget** 的协程(``loop.create_task``),里面要调一次
    真实 LLM —— 几百毫秒到几秒不等。诊断脚本必须等它跑完再读图,
    否则读到的就是空图,还会误判成"图没生效"。

    怎么知道跑完了:``GraphExtractHook.stats()`` 的 ``extracted + skipped
    + failed`` 三个计数之和 > 0 表示这个 task 已经被处理过。

    Args:
        system: 记忆系统。
        timeout: 最长等待秒数。
        quiet: True=不打印进度。

    Returns:
        True = 抽图已完成(不管成功还是跳过);False = 超时。
    """
    hook = getattr(system, "graph_extract", None)
    if hook is None:
        return False

    deadline = time.monotonic() + timeout
    last = -1
    while time.monotonic() < deadline:
        stats = hook.stats()
        total = stats.get("extracted", 0) + stats.get("skipped", 0) + stats.get("failed", 0)
        if total != last:
            if not quiet:
                print(f"    抽图状态: {stats}")
            last = total
        if total > 0:
            return True
        await asyncio.sleep(0.3)

    if not quiet:
        print(f"    ⚠️ 等待抽图超时({timeout:.0f}s)")
    return False


async def _run_extract_only(system: Any, scenario: Scenario) -> None:
    """只跑抽图环节:直接构造 task + 消息,触发 ON_TASK_COMPLETE。

    用途:想快速验证"LLM 抽图准不准",跳过对话和 judge。
    """
    from smartbutler.emotion.memory.hooks import MemoryEventType
    from smartbutler.emotion.memory.task_index import TaskMessageRecord

    task_index = system.task_index
    hooks = system.hooks
    if task_index is None:
        print("⚠️ task_index 不可用")
        return

    task_id = "probe-extract-task"
    for i, turn in enumerate(scenario.turns, start=1):
        ts = datetime.now(UTC).isoformat()
        task_index.append_message(
            TaskMessageRecord(
                task_id=task_id,
                message_id=f"probe-msg-{i}",
                thread_id="probe",
                role="user",
                content=turn.user,
                user_id="probe_user",
                spoken_at=ts,
            )
        )
        task_index.append_message(
            TaskMessageRecord(
                task_id=task_id,
                message_id=f"probe-msg-{i}-a",
                thread_id="probe",
                role="assistant",
                content="好的，我记下了。",
                user_id="probe_user",
                spoken_at=ts,
            )
        )

    hooks.trigger(
        MemoryEventType.ON_TASK_COMPLETE,
        task_id=task_id,
        category="probe",
        content="人物关系介绍",
        status="completed",
        thread_id="probe",
    )
    print("  已触发抽图,等待协程…")
    # ⚠️ 抽图要调一次真实 LLM(几百 ms ~ 几秒)—— 等够时间,
    # 否则 system.stop() 会把还在跑的协程取消掉,图就是空的。
    await _wait_for_extraction(system, timeout=60.0)


# ---------------------------------------------------------------------------
# 入口
# ---------------------------------------------------------------------------


async def _main_async(args: argparse.Namespace) -> int:
    """主流程。"""
    scenario = SCENARIOS.get(args.scenario)
    if scenario is None:
        print(f"❌ 未知场景: {args.scenario}(可选: {', '.join(SCENARIOS)})")
        return 2

    _section(f"🧪 记忆图诊断 —— 场景: {scenario.title}")

    data_dir, qdrant_path = _prepare_dirs(args.keep)
    _step(f"数据目录(隔离): {data_dir.resolve()}")
    _step(f"图库路径: {(data_dir / 'graph.db').resolve()}")

    print("\n  装配记忆系统(真实 LLM)...")
    system = await _build_memory_system(data_dir, qdrant_path)
    if system is None:
        print("❌ 记忆系统装配失败")
        return 1
    if system.graph_store is None:
        print("❌ 图未启用(graph_enabled=False?)")
        return 1
    _step("✅ 记忆系统就绪,图已启用")

    try:
        if args.extract_only:
            print("\n  模式: --extract-only(只跑抽图)")
            await _run_extract_only(system, scenario)
        else:
            print(f"\n  模式: 完整对话({len(scenario.turns)} 轮)")
            await _run_dialogue(
                system,
                scenario,
                user_id="probe_user",
                session_id="probe_session",
            )
    finally:
        await system.stop()

    # ---- 读图 & 打印 ----
    graph_db = data_dir / "graph.db"
    graph = _read_graph(graph_db)
    _print_graph(graph)
    _print_name_map(graph)

    # ---- 核对 ----
    _section("✅ 场景核对")
    problems = _check_expectations(scenario, graph)
    if not problems:
        print("  全部符合预期 ✅")
    else:
        for p in problems:
            print(f"  ❌ {p}")

    print(f"\n{_LINE}")
    print(f"图库位置: {graph_db.resolve()}")
    print("用 memory_cli 查看: python -m smartbutler.scripts.memory_cli graph-dump")
    print(_LINE)
    return 0


def main(argv: list[str] | None = None) -> int:
    """CLI 入口。"""
    parser = argparse.ArgumentParser(
        prog="graph_probe",
        description="记忆图诊断 —— 模拟多轮对话,看清图里到底记录了什么",
    )
    parser.add_argument(
        "--scenario",
        default="family",
        choices=sorted(SCENARIOS),
        help="要跑的场景(默认 family)",
    )
    parser.add_argument(
        "--extract-only",
        action="store_true",
        help="只跑抽图环节(跳过对话和 judge,更快)",
    )
    parser.add_argument(
        "--keep",
        action="store_true",
        help="保留上次的数据(默认先清空隔离目录)",
    )
    args = parser.parse_args(argv)

    try:
        return asyncio.run(_main_async(args))
    except KeyboardInterrupt:
        print("\n已中断")
        return 130


if __name__ == "__main__":
    sys.exit(main())
