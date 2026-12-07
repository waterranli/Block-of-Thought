"""Trace-derived diagnostic report for a single V4 survival run."""
from __future__ import annotations

from collections import Counter
from datetime import datetime
from pathlib import Path

from .recorder import verified_sleep

ANIMALS = {"sheep", "cow", "pig", "chicken", "rabbit", "mooshroom"}
FOOD = {"beef", "porkchop", "mutton", "chicken", "rabbit", "bread",
        "cooked_beef", "cooked_porkchop", "cooked_mutton", "cooked_chicken",
        "cooked_rabbit", "apple", "carrot", "potato", "baked_potato"}


def _record(row):
    decision = row.get("parsed_decision") or {}
    result = row.get("skill_result") or {}
    if not isinstance(decision, dict) or not isinstance(result, dict):
        return {}, {}, {}, {}
    return decision, result, decision.get("args") or {}, result.get("progress") or {}


def quality_stats(rows):
    total = len(rows)
    raw_ok = real_ok = fallback = 0
    reasons = Counter()
    for row in rows:
        decision, result, _, _ = _record(row)
        is_fallback = bool(result.get("fallback") or decision.get("fallback"))
        if result.get("ok") is True:
            raw_ok += 1
            real_ok += not is_fallback
        if is_fallback:
            fallback += 1
            reasons[str(result.get("fallback_reason") or
                        decision.get("fallback_reason") or "unspecified")] += 1
    return {"raw_ok_rate": round(raw_ok / total, 4) if total else 0.,
            "real_ok_rate": round(real_ok / total, 4) if total else 0.,
            "fallback_count": fallback,
            "fallback_reasons": dict(reasons)}


def _observed_inventory(rows, final):
    snapshots = [final or {}]
    for row in rows:
        state = row.get("compact_state") or {}
        inv = state.get("inventory") if isinstance(state, dict) else {}
        if isinstance(inv, dict):
            snapshots.append(inv)
    return snapshots


def _max_item(snapshots, predicate):
    return max((sum(int(n) for k, n in stock.items()
                    if predicate(k) and type(n) is int)
                for stock in snapshots), default=0)


def behavior_stats(rows, summary):
    snapshots = _observed_inventory(rows, summary.get("final_inventory"))
    counts = Counter()
    for row in rows:
        decision, result, args, progress = _record(row)
        plug = progress.get("water_plug")
        if isinstance(plug, dict):
            counts["water_plug_attempts"] += 1
            counts["water_plug_cells"] += len(plug.get("placed") or [])
            counts["water_plug_verified"] += int(plug.get("ok") is True)
            if plug.get("kind") == "seal_tunnel":
                counts["large_aquifer_seals"] += 1
        if result.get("ok") is not True or result.get("fallback"):
            continue
        skill, action = decision.get("skill"), args.get("action")
        if skill == "combat_engage" and progress.get("killed") is True and (
                args.get("target_type") in ANIMALS or progress.get("target") in ANIMALS):
            counts["hunting_kills"] += 1
        if skill == "craft_chain":
            crafted = progress.get("crafted") or {}
            if isinstance(crafted, dict):
                counts["bed_crafted"] += sum(int(v) for k, v in crafted.items()
                                             if k.endswith("_bed") and type(v) is int)
        if skill == "interact_world" and action == "setup_shelter":
            counts["shelter_setup_actions"] += 1
            counts["shelter_cover_blocks"] += int(progress.get("cover_blocks") or 0)
        if skill == "interact_world" and action == "store_chest":
            counts["chest_storage"] += 1
        if skill == "explore_move" and args.get("direction") == "up":
            if progress.get("steps_completed", 0) or progress.get("climbed", 0):
                counts["underground_ascents"] += 1
        if skill == "gather_block" and (
                "raw_iron" in (args.get("block_types") or []) or
                any("iron_ore" in str(x) for x in args.get("block_types") or [])):
            if (progress.get("gained") or {}).get("raw_iron", 0):
                counts["iron_gathered_actions"] += 1
        if skill == "smelt_item" and args.get("input_item") in {"raw_iron", "iron_ore"}:
            counts["smelt_iron_actions"] += 1
    return {
        **dict(counts),
        "food_final": sum(int(n) for k, n in (summary.get("final_inventory") or {}).items()
                          if k in FOOD and type(n) is int),
        "food_max": _max_item(snapshots, lambda k: k in FOOD),
        "wool_max": _max_item(snapshots, lambda k: k.endswith("_wool")),
        "bed_max": _max_item(snapshots, lambda k: k.endswith("_bed")),
        "raw_iron_max": _max_item(snapshots, lambda k: k == "raw_iron"),
        "iron_ingot_max": _max_item(snapshots, lambda k: k == "iron_ingot"),
        "verified_sleep": sum(verified_sleep(row) for row in rows),
    }


def failed_actions(rows):
    failures = Counter()
    for row in rows:
        decision, result, _, progress = _record(row)
        if result.get("ok") is True and not result.get("fallback"):
            continue
        detail = str(progress.get("detail") or progress.get("hint") or
                     result.get("fallback_reason") or "")[:120]
        failures[(str(decision.get("skill") or result.get("skill") or "?"),
                  str(result.get("error") or "fallback"),
                  detail)] += 1
    return failures.most_common(5)


def survival_stats(rows, summary):
    """Count water/underground steps and exclude respawns from surface returns."""
    death_times = []
    for event in summary.get("events", []):
        if isinstance(event, dict) and event.get("kind") == "death_detected":
            try:
                death_times.append(datetime.fromisoformat(event["time"]))
            except (ValueError, KeyError, TypeError):
                pass
    water = underground = returns = 0
    entered_at = None
    for row in rows:
        player = (row.get("compact_state") or {}).get("player") or {}
        terrain = (player.get("terrain") or {}).get("state")
        if terrain is None:
            # Legacy records may include the old recorded flag. Never infer from Y.
            if player.get("surface_reached") is True or player.get("underground") is False:
                terrain = "surface"
            elif player.get("surface_reached") is False or player.get("underground") is True:
                terrain = "underground"
        try:
            stamp = datetime.fromisoformat(row["timestamp"])
        except (KeyError, ValueError, TypeError):
            stamp = None
        if player.get("in_water") is True:
            water += 1
        if terrain == "underground":
            underground += 1
            if entered_at is None:
                entered_at = stamp
        if entered_at is not None and stamp and any(
                entered_at <= death_at <= stamp for death_at in death_times):
            entered_at = None
        elif entered_at is not None and terrain == "surface":
            returns += 1
            entered_at = None
    return {"in_water_steps": water, "underground_steps": underground,
            "surface_returns": returns}


def _infer_death_cause(preceding):
    if not isinstance(preceding, dict):
        return "未知"
    cs = preceding.get("compact_state") or {}
    p = cs.get("player") or {}
    if p.get("in_lava") or p.get("on_fire"):
        return "fire_or_lava"
    ents = (cs.get("nearby") or {}).get("entities") or []
    hostiles = [
        e for e in ents if isinstance(e, dict) and
        str(e.get("name") or e.get("type") or "").removeprefix("minecraft:") in {
            "zombie", "skeleton", "creeper", "spider", "cave_spider", "drowned",
            "husk", "stray", "enderman", "witch", "phantom", "pillager", "slime"}
    ]
    if hostiles:
        hostiles.sort(key=lambda e: float(e.get("dist", e.get("distance", 99)) or 99))
        top = hostiles[0]
        name = str(top.get("name") or top.get("type") or "hostile").removeprefix("minecraft:")
        dist = top.get("dist", top.get("distance"))
        if isinstance(dist, (int, float)) and dist <= 8.0:
            return f"hostile:{name}@{round(dist, 1)}m"
    if p.get("submerged") or (p.get("in_water") and (p.get("oxygen") is not None and p.get("oxygen") <= 10)):
        return "drowning"
    return "未知"


def _death_details(rows, summary):
    details = []
    for event in summary.get("events", []):
        if not isinstance(event, dict) or event.get("kind") != "death_detected":
            continue
        stamp = event.get("time") or "未知"
        following = next((r for r in rows if r.get("timestamp", "") >= stamp), None)
        preceding = None
        for r in rows:
            if r.get("timestamp", "") < stamp:
                preceding = r
            else:
                break
        death = ((following or {}).get("compact_state") or {}).get("last_death") or {}
        cause = death.get("cause") or _infer_death_cause(preceding)
        details.append({"step": (following or {}).get("step_idx", "未记录"),
                        "time": stamp, "cause": cause})
    return details


def write_diagnostic_report(summary, rows, destination):
    """Write metrics and hypotheses without altering the pass/fail gate."""
    quality = quality_stats(rows)
    behavior = behavior_stats(rows, summary)
    failures = failed_actions(rows)
    survival = survival_stats(rows, summary)
    summary.update(quality)
    summary["behavior"] = behavior
    summary.update(survival)
    summary["death_details"] = _death_details(rows, summary)
    # Honest long-run gameplay metrics (additive, preserves existing acceptance keys)
    positions = [
        ((r.get("compact_state") or {}).get("player") or {}).get("pos")
        for r in rows
    ]
    positions = [pos for pos in positions if isinstance(pos, list) and len(pos) == 3]
    if positions:
        x0, _, z0 = positions[0]
        max_hdist = round(max(((p[0] - x0) ** 2 + (p[2] - z0) ** 2) ** 0.5 for p in positions), 1)
        min_y = round(min(p[1] for p in positions), 1)
    else:
        max_hdist, min_y = 0.0, 64.0
    wait_s = round(sum(
        float((r.get("skill_result") or {}).get("elapsed_s") or 0)
        for r in rows
        if ((r.get("parsed_decision") or {}).get("skill") == "interact_world" and
            ((r.get("parsed_decision") or {}).get("args") or {}).get("action") == "wait")
    ), 1)
    summary["real_gameplay_metrics"] = {
        "max_horizontal_dist": max_hdist,
        "min_y": min_y,
        "wait_time_s": wait_s,
        "raw_iron_max": behavior.get("raw_iron_max", 0),
        "iron_ingot_max": behavior.get("iron_ingot_max", 0),
        "real_gameplay_pass": bool(
            (behavior.get("iron_ingot_max", 0) >= 3 or behavior.get("raw_iron_max", 0) >= 3)
            and int(summary.get("death_count") or 0) <= 5
            and max_hdist >= 40.0
            and min_y <= 32.0
        ),
    }
    lines = [
        f"# V4.5 单轮{'官方服' if summary.get('server_mode') == 'official' else 'Paper'}实机诊断", "",
        "仅依据本轮审计轨迹及最终 API 状态；成功执行和 fallback 分开统计。",
        f"- Run ID: {summary.get('run_id')}",
        f"- 时长: {summary.get('duration_s')} 秒；步骤: {summary.get('steps')}；死亡: {summary.get('death_count')}",
        f"- raw_ok_rate: {quality['raw_ok_rate']:.2%}；real_ok_rate: {quality['real_ok_rate']:.2%}",
        f"- SAFE_FALLBACK: {quality['fallback_count']} 次",
        f"- Fallback 原因分布: {quality['fallback_reasons']}",
        f"- in_water_steps: {survival['in_water_steps']}",
        f"- underground_steps: {survival['underground_steps']}",
        f"- surface_returns: {survival['surface_returns']}（已排除可识别的死亡重生）", "",
        f"- 堵水触发: {behavior.get('water_plug_attempts', 0)} 次；"
        f"成功: {behavior.get('water_plug_verified', 0)} 次；"
        f"确认放置: {behavior.get('water_plug_cells', 0)} 格；"
        f"大型含水层封口: {behavior.get('large_aquifer_seals', 0)} 次", "",
        "## 死亡记录（轨迹步骤 / UTC 时间 / 原因）", "",
    ]
    for death in summary["death_details"]:
        lines.append(f"- #{death['step']} / {death['time']} / {death['cause']}")
    if not summary["death_details"]:
        lines.append("- 未记录到死亡事件")
    lines.extend(["", "## 行为与生存闭环（计数为直接证据）", ""])
    for name, value in behavior.items():
        lines.append(f"- {name}: {value}")
    lines.extend(["", "## Advancement", ""])
    lines.append(f"- score_est: {summary.get('score_est')}")
    lines.append(f"- 初始: {', '.join(summary.get('advancements_initial') or []) or '无'}")
    lines.append(f"- 最终: {', '.join(summary.get('advancements_final') or []) or '无'}")
    lines.append(f"- 新增: {', '.join(summary.get('advancements_gained') or []) or '无'}")
    lines.extend(["", "## Top 5 失败（skill / error / detail / 次数）", ""])
    for (skill, code, detail), count in failures:
        lines.append(f"- {skill} / {code} / {detail or '无'} / {count}")
    if not failures:
        lines.append("- 无可确认的失败动作")
    candidates = []
    if quality["fallback_count"]:
        candidates.append(f"减少无效教师输出与 fallback（本轮 {quality['fallback_count']} 次）")
    if summary.get("death_count", 0):
        candidates.append(f"分析死亡前安全决策与环境变化（死亡 {summary['death_count']} 次）")
    for (skill, code, detail), count in failures:
        issue = f"诊断 {skill} 的 {code}（{count} 次，细节：{detail or '无'}）"
        if issue not in candidates:
            candidates.append(issue)
    lines.extend(["", "## 下一轮最值得优化的问题（基于可见证据）", ""])
    for index, issue in enumerate(candidates[:3], 1):
        lines.append(f"{index}. {issue}")
    if len(candidates) < 3:
        lines.append(f"- 仅有 {len(candidates)} 类可核实问题，其余不凭空补足。")
    lines.extend(["", f"- stop_reason: {summary.get('stop_reason')}",
                  "- 此报告是诊断，不以睡眠或成就单项指标替代完整验收。", ""])
    path = Path(destination) / "DIAG_REPORT.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path
