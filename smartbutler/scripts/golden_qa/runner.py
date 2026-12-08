"""🆕 黄金问答集 runner —— 真调 DeepSeek,跑完整链路,验"回答得对不对"。

## 跑什么

    说话 → 切 task(LLM judge) → 抽 fact → 建图 → 召回 → 生成回答
                                                   ↑
                                              只验这一环

中间环节全部真跑,不 mock —— 因为验收目标就是"最终答得对不对",
mock 掉任何一环都验不了真问题。

## 关键实现要点

### 1. 每个用例独立数据目录

Qdrant 本地嵌入式**不支持多进程并发**。每个用例用独立目录,
避免 "already accessed by another instance"。

### 2. task 必须真的判完成,否则不会抽图

线上 task 是在后续对话里被判完成(或 1h 周期扫描)。
测试里等不了,主动推进:每轮对话后跑一次 judge,
然后把活跃 task 标 completed 并触发 ON_TASK_COMPLETE。

⚠️ **不能跳过 judge** —— judge 才是决定"消息归到哪个 task"的那一步。
跳过它,所有消息会落进同一个 task,切分能力根本没被验证。

### 3. 提问前必须让记忆"沉淀"完

抽图是 fire-and-forget 协程。提问前要等它跑完,
否则问到的是"还没建好的图"。

### 4. 诊断(轨道 B)内嵌在同一轮里

跑的时候顺手查客观 bug,不用单独跑一遍:
- 消息丢失 / task 卡死 / 消息归属重复
- 同一个人建出两个节点
- 边指向不存在的节点

## 用法

```bash
python -m smartbutler.scripts.golden_qa                    # 全跑
python -m smartbutler.scripts.golden_qa --case 03_task_switch_and_return
python -m smartbutler.scripts.golden_qa --json report.json
python -m smartbutler.scripts.golden_qa --dry-run           # 不调 LLM,只验用例格式
```

Author: SmartButler Team
Date: 2026-12-05
"""

from __future__ import annotations

import argparse
import asyncio
import dataclasses
import json
import shutil
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

# Windows 控制台 UTF-8 —— 不设的话中文输出会变成乱码(GBK 默认码页)
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8")  # type: ignore[union-assign]
    except (AttributeError, ValueError):
        pass

from smartbutler.scripts.golden_qa import (  # noqa: E402
    CaseReport,
    CaseResult,
    GoldenCase,
    dump_report,
    load_all_cases,
)


_LINE = "=" * 78


def _section(title: str) -> None:
    print(f"\n{_LINE}\n{title}\n{_LINE}")


def _step(msg: str) -> None:
    print(f"  · {msg}")


# ---------------------------------------------------------------------------
# 装配
# ---------------------------------------------------------------------------


class _FakeProfile:
    """假声纹档案。"""

    def __init__(self, user_id: str, display_name: str) -> None:
        self.user_id = user_id
        self.display_name = display_name


class _FakeRegistry:
    """假声纹档案库。

    接入它 → ``PersonResolver`` 路径 A(声纹档案命中)能生效。
    不接 → 提到已录声纹的人名也会按名字新建节点,和真身分裂。
    """

    def __init__(self, profiles: dict[str, _FakeProfile]) -> None:
        self._profiles = profiles

    async def get_by_display_name(self, name: str) -> _FakeProfile | None:
        return self._profiles.get(name.strip())

    async def get(self, user_id: str) -> _FakeProfile | None:
        for p in self._profiles.values():
            if p.user_id == user_id:
                return p
        return None


#: 演示用的声纹档案 —— 把 user_id 映射成中文显示名。
#:
#: ⚠️ **user_id 必须和会话里用的 user_id 完全一致** ——
#: 生产链路里 ``SpeakerRegistry.identify()`` 返回的 ``matched_user_id``
#: 就是流进 ``HumanMessage.additional_kwargs["user_id"]`` 的那个值。
#:
#: 如果这里用不同的 id(比如会话用 ``u_female``、档案用 ``spk_female``),
#: 图里会分裂出两个节点:
#:     person:u_female   (writer 建的说话人节点)
#:     person:spk_female (resolver 建的声纹锚点节点)
#: 同一个人两个节点 → 边挂错、召回串台。
#:
#: 所以档案的 key 就是会话的 user_id,一一对应。
_VOICE_PROFILES = {
    "u_male": _FakeProfile("u_male", "张先生"),
    "u_female": _FakeProfile("u_female", "李女士"),
    "u_main": _FakeProfile("u_main", "主人"),
}


async def _build_memory_system(data_dir: Path, qdrant_path: Path) -> Any:
    """装配记忆系统(隔离目录)。"""
    from smartbutler.capabilities.llm.factory import create_llm
    from smartbutler.config.llm import load_llm_settings
    from smartbutler.config.memory import load_memory_settings
    from smartbutler.emotion.memory.wiring import build_memory_system

    llm_settings = load_llm_settings()
    llm = create_llm(llm_settings)
    settings = load_memory_settings()
    settings.graph_enabled = True  # 图必须开 —— 这是验收目标之一
    settings.judge_on_message = False  # 我们手动驱动 judge(更可控)

    return await build_memory_system(
        settings,
        llm=llm,
        data_dir=data_dir,
        qdrant_path=qdrant_path,
        speaker_registry=_FakeRegistry(_VOICE_PROFILES),
        name_resolver=lambda uid: _VOICE_PROFILES.get(uid, _FakeProfile(uid, uid)).display_name,
    )


# ---------------------------------------------------------------------------
# 诊断(轨道 B)—— 客观 bug,不需要主观判断
# ---------------------------------------------------------------------------


def _diagnose_task_index(system: Any, session_id: str) -> list[str]:
    """检查 task 层的结构性 bug。

    这些都是**客观错误** —— 不需要人判断"切得对不对",
    消息丢了、task 卡死了、消息被归两次了,就是 bug。
    """
    problems: list[str] = []
    idx = system.task_index
    if idx is None:
        return ["task_index 不可用"]

    try:
        rows = idx._conn().execute(  # noqa: SLF001
            "SELECT message_id, COUNT(*) AS c FROM task_messages "
            "WHERE role = 'user' GROUP BY message_id HAVING c > 1"
        ).fetchall()
        for r in rows:
            problems.append(f"消息 {r['message_id']} 被归到了 {r['c']} 个 task(重复归属)")
    except Exception as e:  # noqa: BLE001
        problems.append(f"消息归属检查失败: {e}")

    try:
        rows = idx._conn().execute(  # noqa: SLF001
            "SELECT t.task_id, t.title FROM tasks t "
            "WHERE t.status = 'ongoing' AND NOT EXISTS ("
            "  SELECT 1 FROM task_messages m WHERE m.task_id = t.task_id)"
        ).fetchall()
        for r in rows:
            problems.append(f"task {r['task_id']} ({r['title']!r}) 是空壳 —— 没挂到任何消息")
    except Exception as e:  # noqa: BLE001
        problems.append(f"孤儿 task 检查失败: {e}")

    return problems


def _diagnose_graph(graph_db: Path) -> list[str]:
    """检查图层的结构性 bug。"""
    import sqlite3

    problems: list[str] = []
    if not graph_db.exists():
        return ["graph.db 不存在 —— 图压根没建起来"]

    try:
        conn = sqlite3.connect(
            f"file:{graph_db.as_posix()}?mode=ro", uri=True, timeout=5.0
        )
        conn.row_factory = sqlite3.Row
    except sqlite3.Error as e:
        return [f"读图失败: {e}"]

    try:
        nodes = [dict(r) for r in conn.execute("SELECT * FROM graph_entities").fetchall()]
        edges = [dict(r) for r in conn.execute("SELECT * FROM graph_edges").fetchall()]

        node_ids = {n.get("node_id") for n in nodes}

        for e in edges:
            for field in ("source_id", "target_id"):
                tgt = e.get(field)
                if tgt and tgt not in node_ids:
                    problems.append(
                        f"边 {e.get('relation_type')} 的 {field}={tgt} 指向不存在的节点"
                    )

        by_name: dict[str, set[str]] = {}
        for n in nodes:
            names = [n.get("name") or ""]
            try:
                names += json.loads(n.get("aliases") or "[]")
            except (TypeError, ValueError):
                pass
            seen: set[str] = set()
            for nm in names:
                if not nm:
                    continue
                bucket = by_name.setdefault(nm, set())
                if n.get("node_id") not in seen:
                    seen.add(n.get("node_id"))
                    bucket.add(n.get("node_id"))
        for nm, ids in by_name.items():
            if len(ids) > 1:
                problems.append(
                    f"人物 {nm!r} 裂成了 {len(ids)} 个节点: {sorted(ids)}"
                )
    except sqlite3.Error as e:
        problems.append(f"查图失败: {e}")
    finally:
        conn.close()

    return problems


# ---------------------------------------------------------------------------
# 执行
# ---------------------------------------------------------------------------


async def _wait_for_extraction(system: Any, *, timeout: float = 60.0) -> bool:
    """等抽图协程跑完。

    抽图是 fire-and-forget,里面要调真实 LLM。提问前必须等它跑完,
    否则问到的是"还没建好的图"。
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
            _step(f"抽图状态: {stats}")
            last = total
        if total > 0:
            return True
        await asyncio.sleep(0.3)
    _step(f"⚠️ 等待抽图超时({timeout:.0f}s)")
    return False


async def _drive_task_completion(system: Any, *, session_id: str) -> None:
    """跑 judge + 把活跃 task 标完成 → 触发抽图。

    ⚠️ judge 不能跳过 —— 它才是决定"消息归到哪个 task"的那一步。
    """
    from smartbutler.emotion.memory.hooks import MemoryEventType

    scheduler = system.scheduler
    task_index = system.task_index
    hooks = system.hooks

    if scheduler is not None:
        try:
            await scheduler._scan_once()  # noqa: SLF001
        except Exception as e:  # noqa: BLE001
            _step(f"(judge 失败: {e})")

    if task_index is None:
        return

    try:
        active = task_index.list_active_tasks()
    except Exception:  # noqa: BLE001
        return

    now = datetime.now(UTC).isoformat()
    for rec in active:
        try:
            task_index.upsert_task(
                dataclasses.replace(rec, status="completed", end_ts=now)
            )
        except Exception as e:  # noqa: BLE001
            _step(f"(标 task 完成失败: {e})")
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
            _step(f"(触发抽图失败: {e})")

    await _wait_for_extraction(system)


async def _run_case(case: GoldenCase, *, base_dir: Path) -> CaseReport:
    """跑一个用例:对话 → 沉淀 → 提问 → 判定。"""
    from smartbutler.capabilities.llm.factory import create_llm
    from smartbutler.config.llm import load_llm_settings
    from smartbutler.emotion.personality.bootstrap import build_orchestrator

    report = CaseReport(case=case)

    data_dir = base_dir / case.name / "memory"
    qdrant_path = base_dir / case.name / "qdrant"
    shutil.rmtree(base_dir / case.name, ignore_errors=True)
    data_dir.mkdir(parents=True, exist_ok=True)
    qdrant_path.mkdir(parents=True, exist_ok=True)

    t_case0 = time.monotonic()

    system = await _build_memory_system(data_dir, qdrant_path)
    if system.graph_store is None:
        report.diagnostics.append("图未启用(graph_enabled=False?)")
        return report

    llm_settings = load_llm_settings()
    orch = build_orchestrator(
        llm=create_llm(llm_settings), llm_settings=llm_settings
    )
    orch.attach_memory_system(system)

    session_id = f"golden-{case.name}"
    user_id = case.user_ids[0] if case.user_ids else "u_main"

    try:
        # ---- 阶段 1:对话 ----
        _section(f"💬 对话阶段 —— {case.title}")
        for i, turn in enumerate(case.dialogue, start=1):
            text = str(turn.get("user") or "")
            uid = str(turn.get("user_id") or "u_main")
            print(f"\n  ┌─ 第 {i}/{len(case.dialogue)} 轮")
            print(f"  │ [{uid}] {text}")

            t0 = time.monotonic()
            try:
                reply = await orch.ainvoke(
                    text, user_id=uid, session_id=session_id
                )
            except Exception as e:  # noqa: BLE001
                _step(f"⚠️ 管家调用失败: {e}")
                reply = ""
            dt = (time.monotonic() - t0) * 1000
            print(f"  │ 管家: {reply[:150]}")
            print(f"  │ 耗时: {dt:.0f}ms")

            report.dialogue_replies.append(
                {"turn": i, "user_id": uid, "user": text, "reply": reply, "ms": dt}
            )

            await _drive_task_completion(system, session_id=session_id)

        # ---- 阶段 2:诊断(轨道 B)----
        _section("🔍 诊断(轨道 B —— 客观 bug)")
        graph_db = data_dir / "graph.db"
        report.diagnostics.extend(_diagnose_task_index(system, session_id))
        report.diagnostics.extend(_diagnose_graph(graph_db))
        if report.diagnostics:
            for p in report.diagnostics:
                print(f"  ❌ {p}")
        else:
            print("  ✅ 没查到结构性 bug")

        # ---- 阶段 3:提问 ----
        _section("❓ 提问阶段")
        for qa in case.questions:
            asker = qa.user_id or case.default_user_id
            print(f"\n  ▶ [{asker}] {qa.q}")
            if qa.note:
                print(f"    (验: {qa.note})")

            t0 = time.monotonic()
            try:
                answer = await orch.ainvoke(
                    qa.q, user_id=asker, session_id=session_id
                )
            except Exception as e:  # noqa: BLE001
                _step(f"提问失败: {e}")
                answer = ""
            dt = (time.monotonic() - t0) * 1000

            ok, hit_must, hit_not, hit_absent = qa.check(answer)
            print(f"    回答: {answer[:200]}")
            print(f"    must 命中: {hit_must or '无'}")
            if hit_absent:
                print(f"    absent 命中(表达'没有'): {hit_absent}")
            if hit_not:
                print(f"    ❌ must_not 命中(串味): {hit_not}")
            print(f"    耗时: {dt:.0f}ms")

            report.results.append(
                CaseResult(
                    case_name=case.name,
                    question=qa.q,
                    answer=answer,
                    passed=ok,
                    hit_must=hit_must,
                    hit_must_not=hit_not,
                    hit_absent=hit_absent,
                    note=qa.note,
                    latency_ms=int(dt),
                )
            )
    finally:
        try:
            await system.stop()
        except Exception:  # noqa: BLE001
            pass

    report.latency_ms = int((time.monotonic() - t_case0) * 1000)
    return report


# ---------------------------------------------------------------------------
# 入口
# ---------------------------------------------------------------------------

#: 隔离数据目录(相对项目根)
GOLDEN_DIR = Path("data/golden_qa")


async def _main_async(args: argparse.Namespace) -> int:
    cases = load_all_cases()
    if args.case:
        cases = [c for c in cases if c.name == args.case]
        if not cases:
            print(f"❌ 找不到用例: {args.case}")
            print(f"   可用: {[c.name for c in load_all_cases()]}")
            return 2
    if not cases:
        print("❌ 没有用例")
        return 2

    if args.dry_run:
        print(f"🧪 干跑模式 —— {len(cases)} 个用例(不调 LLM)")
        for c in cases:
            print(f"\n  [{c.name}] {c.title}")
            if c.notes:
                print(f"    {c.notes.strip()[:200]}")
            for t in c.dialogue:
                print(f"    💬 [{t.get('user_id', 'u_main')}] {t.get('user')}")
            for q in c.questions:
                print(f"    ❓ {q.q}")
                print(f"        must={q.must} must_not={q.must_not}")
        return 0

    reports: list[CaseReport] = []

    for case in cases:
        print(f"\n\n{'#' * 78}")
        print(f"#  用例: {case.name} —— {case.title}")
        print(f"{'#' * 78}")
        try:
            report = await _run_case(case, base_dir=GOLDEN_DIR)
        except Exception as e:  # noqa: BLE001
            import traceback

            print(f"❌ 用例执行异常: {e}")
            traceback.print_exc()
            report = CaseReport(case=case)
            report.diagnostics.append(f"用例执行异常: {e}")
        reports.append(report)

    _section("📊 汇总")
    total_q = sum(len(r.results) for r in reports)
    ok_q = sum(1 for r in reports for x in r.results if x.passed)
    print(f"  用例: {sum(1 for r in reports if r.passed)}/{len(reports)} 通过")
    print(f"  问题: {ok_q}/{total_q} 通过")
    print()
    for r in reports:
        mark = "✅" if r.passed else "❌"
        print(f"  {mark} {r.case.name:<28} {r.score:<8} {r.latency_ms:>6}ms")
        for x in r.results:
            if x.passed:
                continue
            print(f"      ❌ {x.question}")
            if x.hit_must_not:
                print(f"         🔴 串味(不该出现的出现了): {x.hit_must_not}")
            elif not x.hit_must and x.hit_absent == []:
                print(f"         🟡 要点缺失(该说的没说): {x.note}")
            elif not x.hit_absent:
                print(f"         🟡 没表达'没有'(可能编造了): {x.note}")
            else:
                print(f"         🟡 {x.note}")
        for d in r.diagnostics:
            print(f"      ⚠️  {d}")

    if args.json:
        Path(args.json).write_text(dump_report(reports), encoding="utf-8")
        print(f"\n  报告已写入: {args.json}")

    all_pass = all(r.passed for r in reports)
    print(f"\n  {'🎉 全过' if all_pass else '⚠️ 有失败项'}")
    return 0 if all_pass else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="SmartButler 黄金问答集验收")
    parser.add_argument("--case", help="只跑指定用例")
    parser.add_argument("--json", help="把报告写到 JSON 文件")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="只打印用例内容,不调 LLM(验用例格式)",
    )
    args = parser.parse_args(argv)
    try:
        return asyncio.run(_main_async(args))
    except KeyboardInterrupt:
        print("\n已中断")
        return 130


if __name__ == "__main__":
    sys.exit(main())
