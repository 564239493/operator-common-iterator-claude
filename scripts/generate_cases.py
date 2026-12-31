#!/usr/bin/env python3
"""Deterministically call the retained business case generator.

CLI-only adaptation of the retained generation pipeline in
``agent/generators`` and the reference ``executer/generate_atk.py``.
No NZ or shape post-processing is
applied here — those constraints live in the upstream operator doc
extraction step (constraints.json + agent.generators.facade outputs match
operator_case_generator's ``single_operator_handle`` semantics).

Outputs:
- ``<output_dir>/cases_<platform>.json`` — one JSON array per product_support
  entry, ``id`` is the integer the facade emits (per-platform 0, 1, 2, …)
- ``<output_dir>/cases.json``       — the selected execution platform's cases
  (atk and ttk alike; selection is ``_select_execution_platform``: explicit
  ``--platform`` → single scene-stage device → servers.json order). ttk
  additionally derives ``cases_ttk.csv`` from it (fixed name — never taken
  from ``--output``'s filename).
- ``<output>``                       — nominal overall cases path (kept for
  backward CLI compatibility); only its parent dir is used to place the
  artifacts above — the filename influences no artifact name
- ``<output_dir>/generation_summary.json`` — per-platform counts + paths +
  ``selected_platform``/``platform_selection_reason``
- ``<iter_dir>/generation.log``       — when ``--iter-dir`` is passed, a
  timestamped log mirror of the run for diagnostics
- with ``--csv-plugin`` (ttk only): ``cases_ttk.pre_plugin.csv`` preserves the
  base CSV, the plugin writes the final ``cases_ttk.csv``, and
  ``csv_plugin_report.json``/``csv_plugin.log`` record the invocation. The
  document-driven aux-parameter pipeline is skipped.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import logging
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.atk_coverage_paths import (  # noqa: E402
    GENERATION_SUBDIR,
    coverage_path,
    generation_phases_path,
)

logger = logging.getLogger("generate_cases")


def _configure_utf8_stdio() -> None:
    """Keep redirected console logs UTF-8 on every host and entry path."""
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            reconfigure(encoding="utf-8", errors="backslashreplace")


def _atomic_write_text(path: Path, text: str) -> None:
    """Replace a generated artifact only after its complete content is ready."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(path)


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    _atomic_write_text(
        path, json.dumps(payload, ensure_ascii=False, indent=2),
    )


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


_CSV_PLUGIN_TIMEOUT_SECONDS = 1800


def _resolve_csv_plugin_path(raw: str) -> Path:
    """Resolve a user-provided local CSV post-processing script."""
    candidate = Path(raw).expanduser()
    if not candidate.is_absolute():
        candidate = ROOT / candidate
    return candidate.resolve()


def _csv_header_and_row_count(path: Path) -> tuple[list[str], int]:
    """Read just the header and non-empty data-row count from a CSV file."""
    csv.field_size_limit(2**31 - 1)
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.reader(handle)
        try:
            header = next(reader)
        except StopIteration as exc:
            raise ValueError(f"{path}: CSV is empty") from exc
        row_count = sum(1 for row in reader if any(cell.strip() for cell in row))
    return header, row_count


def _fail_csv_plugin(
    *,
    generation_status_path: Path,
    report_path: Path,
    report: dict[str, Any],
    code: str,
    message: str,
) -> None:
    """Persist a failed CSV-plugin report/status and abort generation."""
    report["ok"] = False
    report.setdefault("errors", []).append(f"{code}: {message}")
    _atomic_write_json(report_path, report)
    _atomic_write_json(generation_status_path, {
        "state": "failed",
        "code": code,
        "message": message,
        "csv_plugin_report": str(report_path),
    })
    raise RuntimeError(f"{code}: {message}")


def _apply_csv_plugin(
    *,
    plugin_path: Path,
    output_dir: Path,
    ttk_output: Path,
    generation_status_path: Path,
    baseline_validation: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run the user CSV plugin on the converted TTK CSV.

    The base CSV is preserved as ``cases_ttk.pre_plugin.csv``; the plugin
    writes the final ``cases_ttk.csv`` used by EXECUTE. The plugin contract is
    the same as ``/home/fill_group_list_data.py``:
    ``--input_case_csv <base> --output_case_csv <final>``.
    """
    report_path = output_dir / "csv_plugin_report.json"
    log_path = output_dir / "csv_plugin.log"
    base_csv = output_dir / "cases_ttk.pre_plugin.csv"
    report: dict[str, Any] = {
        "enabled": True,
        "ok": False,
        "script": str(plugin_path),
        "input_csv": str(base_csv),
        "output_csv": str(ttk_output),
        "returncode": None,
        "log": str(log_path),
        "report": str(report_path),
        "errors": [],
    }
    base_renamed = False

    def fail(code: str, message: str) -> None:
        if base_renamed:
            # Never leave a partial/invalid plugin result at the fixed EXECUTE
            # path. The pre-plugin CSV remains available for diagnosis.
            ttk_output.unlink(missing_ok=True)
        _fail_csv_plugin(
            generation_status_path=generation_status_path,
            report_path=report_path,
            report=report,
            code=code,
            message=message,
        )

    if not plugin_path.is_file():
        fail("CSV_PLUGIN_NOT_FOUND", f"csv plugin not found: {plugin_path}")
    if not ttk_output.is_file():
        fail(
            "CSV_PLUGIN_INPUT_MISSING",
            f"TTK CSV was not produced before csv plugin: {ttk_output}",
        )

    try:
        input_header, input_rows = _csv_header_and_row_count(ttk_output)
    except (OSError, ValueError) as exc:
        fail("CSV_PLUGIN_INPUT_INVALID", f"cannot read generated TTK CSV: {exc}")

    base_csv.unlink(missing_ok=True)
    ttk_output.replace(base_csv)
    base_renamed = True

    command = [
        sys.executable,
        str(plugin_path),
        "--input_case_csv",
        str(base_csv),
        "--output_case_csv",
        str(ttk_output),
    ]
    try:
        completed = subprocess.run(
            command,
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="backslashreplace",
            timeout=_CSV_PLUGIN_TIMEOUT_SECONDS,
        )
    except subprocess.TimeoutExpired:
        log_path.write_text(
            "$ " + " ".join(command) + "\n\n[timeout] "
            + f"{_CSV_PLUGIN_TIMEOUT_SECONDS}s\n",
            encoding="utf-8",
        )
        fail(
            "CSV_PLUGIN_TIMEOUT",
            f"csv plugin exceeded {_CSV_PLUGIN_TIMEOUT_SECONDS}s: {plugin_path}",
        )
    except OSError as exc:
        fail("CSV_PLUGIN_EXEC_FAILED", f"cannot execute csv plugin: {exc}")

    log_path.write_text(
        "$ " + " ".join(command)
        + "\n\n[stdout]\n" + (completed.stdout or "")
        + "\n[stderr]\n" + (completed.stderr or ""),
        encoding="utf-8",
    )
    report["returncode"] = completed.returncode
    if completed.returncode != 0:
        stderr_excerpt = (completed.stderr or "").strip()
        if len(stderr_excerpt) > 2000:
            stderr_excerpt = stderr_excerpt[-2000:]
        fail(
            "CSV_PLUGIN_FAILED",
            f"csv plugin exited with {completed.returncode}"
            + (f": {stderr_excerpt}" if stderr_excerpt else ""),
        )

    if not ttk_output.is_file():
        fail(
            "CSV_PLUGIN_OUTPUT_INVALID",
            f"csv plugin did not create output CSV: {ttk_output}",
        )
    try:
        output_header, output_rows = _csv_header_and_row_count(ttk_output)
    except (OSError, ValueError) as exc:
        fail("CSV_PLUGIN_OUTPUT_INVALID", f"cannot read plugin output CSV: {exc}")
    if output_header != input_header:
        fail(
            "CSV_PLUGIN_OUTPUT_INVALID",
            "plugin output header changed: "
            f"input={input_header!r}, output={output_header!r}",
        )
    if output_rows != input_rows:
        fail(
            "CSV_PLUGIN_OUTPUT_INVALID",
            f"plugin output row count changed: input={input_rows}, "
            f"output={output_rows}",
        )

    validation = None
    if baseline_validation is not None:
        from scripts.validate_ttk_aclnn_csv import validate_csv

        validation = validate_csv(ttk_output)
        report["validation"] = validation
        if baseline_validation.get("valid") and not validation.get("valid"):
            fail(
                "CSV_PLUGIN_OUTPUT_INVALID",
                "plugin output failed TTK ACLNN CSV validation: "
                + json.dumps(validation.get("issues", [])[:20], ensure_ascii=False),
            )
        if not baseline_validation.get("valid") and not validation.get("valid"):
            logger.warning(
                "csv plugin output keeps pre-existing TTK ACLNN validation issues: %s",
                json.dumps(validation.get("issues", [])[:10], ensure_ascii=False),
            )

    report.update({
        "ok": True,
        "row_count": output_rows,
        "artifact_hashes": {
            "input_csv": _sha256(base_csv),
            "output_csv": _sha256(ttk_output),
        },
    })
    _atomic_write_json(report_path, report)
    logger.info(
        "csv plugin applied: script=%s rows=%d input=%s output=%s",
        plugin_path,
        output_rows,
        base_csv,
        ttk_output,
    )
    return report


def _csv_plugin_summary(report: dict[str, Any] | None) -> dict[str, Any] | None:
    if report is None:
        return None
    return {
        key: report.get(key)
        for key in (
            "enabled", "script", "input_csv", "output_csv", "report",
            "row_count", "artifact_hashes",
        )
    }


def _hs_generation_gate_errors(
    platform_audits: dict[str, dict[str, Any]],
    selected_platform: str,
    scenario_mode: str,
) -> list[str]:
    """Return blockers that make a real HS+TTK execution predictably invalid."""
    selected = platform_audits.get(selected_platform)
    if not isinstance(selected, dict):
        return [f"missing HS semantic audit for selected platform {selected_platform!r}"]

    case_count = int(selected.get("case_count") or 0)
    clean_count = int(selected.get("semantically_clean_count") or 0)
    errors: list[str] = []
    if case_count > 0 and clean_count == 0:
        errors.append(
            f"selected platform {selected_platform!r} has 0/{case_count} "
            "semantically clean HS cases"
        )

    missing_scenarios = selected.get("missing_scenarios") or []
    if scenario_mode == "planned" and missing_scenarios:
        errors.append(
            f"planned HS generation missed required scenarios for "
            f"{selected_platform!r}: {missing_scenarios}"
        )
    return errors


def _setup_iter_log(iter_dir: Path) -> Path | None:
    """Mirror the script's run into ``<iter_dir>/generation.log``."""
    try:
        iter_dir.mkdir(parents=True, exist_ok=True)
    except OSError:
        return None
    log_path = iter_dir / "generation.log"
    try:
        handler = logging.FileHandler(log_path, mode="w", encoding="utf-8")
        handler.setFormatter(
            logging.Formatter("%(asctime)s [%(levelname)s] %(message)s")
        )
        # 只挂根 logger：本脚本的 logger 记录会冒泡到根，两个 logger 各挂同一个
        # handler 会把每条记录写两遍。生成器库的 logger 不向根传播（propagate=False），
        # 它的逐条日志只进控制台输出与 logs/ 下的轮转文件。
        logging.getLogger().addHandler(handler)
        logging.getLogger().setLevel(logging.INFO)
        logger.setLevel(logging.INFO)
        return log_path
    except OSError as exc:
        print(
            f"[generate_cases] warning: cannot open {log_path}: {exc}",
            file=sys.stderr,
        )
        return None


def _scene_platform_preference(output_dir: Path) -> str | None:
    """Return the single device chosen at the scene stage, if any.

    Reads ``<run-dir>/run_state.json`` → ``scene`` (written by
    ``render_scene_directive.py`` during PLAN). A preference exists only for
    an enabled ``subset``-scope scene narrowed to exactly one device — an
    explicit user device choice. ``scope=all`` lists every device that has
    scenes in the doc (not a user choice); multi-select, disabled scenes,
    and unreadable/absent state (ad-hoc output dirs outside a run) all
    yield ``None`` so selection falls back to servers.json order.
    """
    run_state_path = output_dir.parent / "run_state.json"
    try:
        payload = json.loads(run_state_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    scene = payload.get("scene") if isinstance(payload, dict) else None
    if not isinstance(scene, dict):
        return None
    if not scene.get("enabled") or scene.get("scope") != "subset":
        return None
    device_types = scene.get("device_types")
    if (
        isinstance(device_types, list)
        and len(device_types) == 1
        and isinstance(device_types[0], str)
        and device_types[0].strip()
    ):
        return device_types[0].strip()
    return None


def _read_run_scene(output_dir: Path) -> dict | None:
    """Return ``run_state.json``'s ``scene`` payload, or None when unavailable."""
    run_state_path = output_dir.parent / "run_state.json"
    try:
        payload = json.loads(run_state_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    scene = payload.get("scene") if isinstance(payload, dict) else None
    return scene if isinstance(scene, dict) else None


def _collect_selected_scene_names(scene: dict | None) -> set[str]:
    """Collect every non-empty scene template name chosen in ``scene.selection``."""
    if not isinstance(scene, dict):
        return set()
    selection = scene.get("selection")
    if not isinstance(selection, dict):
        return set()
    names: set[str] = set()
    for device_selection in selection.values():
        if not isinstance(device_selection, dict):
            continue
        for name in device_selection:
            if isinstance(name, str) and name.strip():
                names.add(name.strip())
    return names


def _resolve_dim_axes_scenes(
    output_dir: Path, operator_name: str, config_path: str | None,
) -> tuple[list[str] | None, str]:
    """Resolve the dim_axes scene(s) from ``run_state.scene.selection``.

    Single scene entry point: users only ever choose scenes through ``--scenes`` /
    ``selection.json`` (persisted to ``run_state.scene.selection``). This maps that
    choice onto the operator's dim_axes profile — there is deliberately no separate
    ``--dim-axes-scene`` option, so the two can never disagree.

    Multi-select is supported: every selected name that belongs to the matched
    profile's scenes is returned (sorted). Generation then splits ``--case-count``
    across those scenes per platform.

    Fail-closed: inside an enabled scene-scoped run, an operator that matches a
    dim_axes profile MUST resolve to at least one of that profile's scenes. If the
    user's selection names none of them (e.g. only a device, or a doc-derived
    scene name), raise ``DimAxesError`` instead of silently falling back to legacy
    shape generation. Ad-hoc invocations outside a run (no run_state/scene) keep
    legacy.

    Returns ``(scene_names_or_None, reason)``.
    """
    from agent.generators.operator_param_models.dim_axes import (
        DimAxesError, load_dim_axes,
    )

    scene = _read_run_scene(output_dir)
    selected = _collect_selected_scene_names(scene)
    in_run_subset = bool(
        isinstance(scene, dict)
        and scene.get("enabled")
        and scene.get("scope") == "subset"
    )

    try:
        config = load_dim_axes(config_path, strict=True)
    except Exception as exc:  # malformed config must not be silently ignored in-run
        if in_run_subset:
            raise DimAxesError(f"dim_axes 配置加载失败: {exc}") from exc
        return None, f"config_error:{exc}"
    if config is None:
        return None, "no_config"

    profile = config.resolve_profile(operator_name)
    if profile is None:
        return None, "no_profile"

    candidates = list(profile.scenes.keys())
    matched = sorted(selected & set(candidates))
    if matched:
        return matched, "from_selection"
    if in_run_subset:
        raise DimAxesError(
            f"DIM_AXES_SCENE_UNRESOLVED: 算子 {operator_name} 命中 dim_axes profile "
            f"{profile.id}，但 run_state.scene.selection={sorted(selected)} 未命中任何 "
            f"可用场景；请在场景收集阶段从 dim_axes.json 的这些场景中选择: {candidates}"
        )
    return None, "no_selection"


def _dim_axes_layout_param(
    operator_name: str, scene_names: list[str] | None, config_path: str | None,
) -> str | None:
    """Return the single dim_axes layout param name shared by the scenes, if any."""
    if not scene_names:
        return None
    try:
        from agent.generators.operator_param_models.dim_axes import load_dim_axes

        config = load_dim_axes(config_path, strict=True)
    except Exception:
        return None
    if config is None:
        return None
    profile = config.resolve_profile(operator_name)
    if profile is None:
        return None
    params = {
        profile.scenes[name].layout_param
        for name in scene_names
        if name in profile.scenes and profile.scenes[name].layout_param
    }
    return next(iter(params)) if len(params) == 1 else None


def _dim_axes_attr_axes(
    operator_name: str, scene_names: list[str] | None, config_path: str | None,
) -> list[str] | None:
    """Union of ``csv_attr_axes`` declared by the selected dim_axes scenes.

    These scene-derived axes (e.g. ``qSmax``/``oriKvSmax``/``cmpKvSmax``) are
    promoted into the TTK CSV ``attributes`` so an external csv-plugin can build
    non-uniform ``cu_seqlens`` / ``seqused`` bounded by the real per-batch max.
    """
    if not scene_names:
        return None
    try:
        from agent.generators.operator_param_models.dim_axes import load_dim_axes

        config = load_dim_axes(config_path, strict=True)
    except Exception:
        return None
    if config is None:
        return None
    profile = config.resolve_profile(operator_name)
    if profile is None:
        return None
    axes: list[str] = []
    for name in scene_names:
        scene = profile.scenes.get(name)
        if scene is None:
            continue
        for axis in scene.csv_attr_axes:
            if axis not in axes:
                axes.append(axis)
    return axes or None


def _sync_layout_param(payload: list, layout_param: str) -> int:
    """Force each case's ``layout_param`` attr to its tensors' actual dim_axes layout.

    dim_axes plans tensor shapes/axis order, but the combination/solve stage may write
    a different ``inputLayout`` attr value. Declaring a layout that disagrees with the
    actual tensor order is invalid, so normalize the attr to the per-case tensor layout.
    Returns the number of case attrs changed.
    """
    changed = 0
    for case in payload:
        if not isinstance(case, dict):
            continue
        inputs = case.get("inputs") or []
        chosen = None
        for item in inputs:
            if isinstance(item, dict) and item.get("layout"):
                chosen = item["layout"]
                break
        if not chosen:
            continue
        for item in inputs:
            if (
                isinstance(item, dict)
                and item.get("name") == layout_param
                and item.get("range_values") != chosen
            ):
                item["range_values"] = chosen
                changed += 1
    return changed


def _dim_axes_coverage(cases_path: Path, operator_name: str, scene_names: list[str] | None,
                       config_path: str | None) -> dict | None:
    """Advisory dim_axes coverage report for one or more selected scenes."""
    if not scene_names:
        return None
    try:
        from agent.generators.operator_param_models.dim_axes import (
            load_dim_axes, resolve_scene,
        )

        config = load_dim_axes(config_path, strict=True)
        cases = json.loads(cases_path.read_text(encoding="utf-8"))
    except Exception as exc:
        return {"error": str(exc), "scenes": list(scene_names)}

    observed_layouts: set[str] = set()
    by_axis: dict[str, dict[str, int]] = {}
    for case in cases or []:
        for item in case.get("inputs") or []:
            if not isinstance(item, dict):
                continue
            layout = item.get("layout")
            if layout:
                observed_layouts.add(layout)
            axis_values = item.get("axis_values")
            if not isinstance(axis_values, dict):
                continue
            for axis, value in axis_values.items():
                bucket = by_axis.setdefault(axis, {})
                key = str(value)
                bucket[key] = bucket.get(key, 0) + 1

    scenes_report: list[dict] = []
    profile_id: str | None = None
    for name in scene_names:
        profile, scene, _ = resolve_scene(config, operator_name, name)
        if profile is not None:
            profile_id = profile.id
        if scene is None:
            scenes_report.append({"scene": name, "error": "scene_not_found"})
            continue
        missing: list[str] = []
        for axis_name, axis in scene.axes.items():
            if axis.is_expr:
                continue
            observed = {
                int(value)
                for value in by_axis.get(axis_name, {})
                if str(value).lstrip("-").isdigit()
            }
            for required in axis.coverage_schedule():
                if required not in observed:
                    missing.append(f"{axis_name}={required}")
        scenes_report.append({
            "scene": name,
            "layouts_total": len(scene.layouts),
            "layouts_present": sorted(observed_layouts & set(scene.layouts)),
            "missing": missing,
        })

    return {
        "profile": profile_id,
        "scenes": scenes_report,
        "by_axis": by_axis,
    }


def _select_execution_platform(
    per_platform_paths: dict[str, Path],
    requested_platform: str | None,
    server_config: str | None,
    scene_platform: str | None = None,
    strict: bool = True,
) -> tuple[str, str]:
    """Select the execution platform behind ``cases.json`` (atk and ttk).

    Priority: explicit ``--platform``; then a single device selected at the
    scene stage (authoritative user intent — product_support narrowing
    usually leaves only that platform generated; this keeps the choice when
    it does not, e.g. human-edited constraints); then servers/file order and
    each server's ``platforms`` order; finally the historical first
    generated platform only when no server configuration file is available.

    ``strict`` (ttk) raises when servers.json covers none of the generated
    platforms — the CSV must be oriented at a runnable platform. With
    ``strict=False`` (atk) that case degrades to the first generated
    platform: generation itself succeeded and EXECUTE can still retarget
    via its own server-based selection.
    """
    available = list(per_platform_paths)
    if not available:
        raise RuntimeError("no per-platform cases were generated")
    if requested_platform:
        if requested_platform not in per_platform_paths:
            raise RuntimeError(
                f"requested platform {requested_platform!r} has no generated cases; "
                f"available={available}"
            )
        return requested_platform, "explicit_cli"

    if scene_platform:
        if scene_platform in per_platform_paths:
            return scene_platform, "scene_selection"
        logger.warning(
            "scene-selected device %r has no generated cases bucket; "
            "falling back to server-config selection",
            scene_platform,
        )

    config_path = Path(server_config or "servers.json").expanduser()
    if not config_path.is_absolute():
        config_path = ROOT / config_path
    if not config_path.is_file():
        logger.warning(
            "server config %s not found; falling back to first generated platform %s",
            config_path,
            available[0],
        )
        return available[0], "first_generated_no_server_config"
    try:
        payload = json.loads(config_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"cannot read server config {config_path}: {exc}") from exc
    servers = payload.get("servers") if isinstance(payload, dict) else None
    if not isinstance(servers, list):
        raise RuntimeError(f"server config {config_path} has no servers array")

    available_set = set(available)
    configured: list[str] = []
    for server in servers:
        if not isinstance(server, dict):
            continue
        for platform in server.get("platforms") or []:
            platform = str(platform)
            configured.append(platform)
            if platform in available_set:
                return platform, "server_config_match"
    if not strict:
        logger.warning(
            "servers.json platforms do not cover any generated operator "
            "platform; falling back to first generated platform %s "
            "(configured=%s, generated=%s)",
            available[0],
            configured,
            available,
        )
        return available[0], "first_generated_no_server_coverage"
    raise RuntimeError(
        "servers.json platforms do not cover any generated operator platform: "
        f"configured={configured}, generated={available}"
    )


def generate_platform_outputs(
    scene_generators: list[tuple[str | None, Any]],
    count: int,
    jsonl_save_path: Path,
    output_dir: Path,
    layout_param: str | None = None,
    only_platform: str | None = None,
) -> tuple[dict[str, Path], dict[str, int], dict[str, Path]]:
    """逐平台生成 JSONL，并在该平台结束时立即转换为正式 JSON 产物。

    ``scene_generators`` 形如 ``[(scene_name|None, generator), ...]``：

    - 单元素（legacy 或单个 dim_axes 场景）→ 保持原逐平台行为；
    - 多元素（dim_axes 多场景）→ 每平台把 ``count`` 均分到各场景，各自生成后
      合并为 ``cases_<platform>.json`` 并重新编号 ``id``（保证全局唯一）。
    """
    from agent.generators.data_definition.param_models_def import RunPlatform

    if not scene_generators:
        raise ValueError("scene_generators must not be empty")
    base_generator = scene_generators[0][1]
    n_scenes = len(scene_generators)
    if n_scenes > count:
        raise RuntimeError(
            f"MULTI_SCENE_COUNT_TOO_SMALL: count={count} < 场景数 {n_scenes}；"
            "请增大 --case-count 或减少 dim_axes 场景选择"
        )
    base, rem = divmod(count, n_scenes)
    per_scene_counts = [base + (1 if i < rem else 0) for i in range(n_scenes)]

    platforms = base_generator.supported_platforms or [RunPlatform.DEFAULT_PLATFORM.value]
    if only_platform is not None:
        if only_platform not in platforms:
            raise RuntimeError(
                f"only_platform {only_platform!r} is not in supported platforms {platforms}")
        platforms = [only_platform]
    per_platform_paths: dict[str, Path] = {}
    per_platform_counts: dict[str, int] = {}
    checkpoint_paths: dict[str, Path] = {}

    output_dir.mkdir(parents=True, exist_ok=True)
    for platform in platforms:
        sanitized = platform.replace("/", "_")
        checkpoint_dir = jsonl_save_path / sanitized
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        checkpoint_file = checkpoint_dir / f"{base_generator.operator_name}.jsonl"
        target = output_dir / f"cases_{sanitized}.json"
        checkpoint_paths[platform] = checkpoint_file
        target.unlink(missing_ok=True)

        if n_scenes == 1:
            scene_name, generator = scene_generators[0]
            converted_source = output_dir / f"{generator.operator_name}.json"
            converted_source.unlink(missing_ok=True)
            try:
                generator.generate_for_platform(
                    platform,
                    per_scene_counts[0],
                    jsonl_save_path=str(checkpoint_dir),
                    json_save_path=str(output_dir),
                )
            finally:
                # facade 按 DataHandleUtil 的既有约定生成 <operator>.json；
                # 这里立即重命名为平台正式产物，且中断时也保留已转换结果。
                if converted_source.exists():
                    converted_source.replace(target)
            payload = (
                json.loads(target.read_text(encoding="utf-8"))
                if target.exists() else []
            )
        else:
            payload = []
            for index, (scene_name, generator) in enumerate(scene_generators):
                scene_count = per_scene_counts[index]
                if scene_count <= 0:
                    continue
                scene_dir = checkpoint_dir / f"scene_{index:02d}"
                scene_dir.mkdir(parents=True, exist_ok=True)
                generator.generate_for_platform(
                    platform,
                    scene_count,
                    jsonl_save_path=str(scene_dir),
                    json_save_path=str(scene_dir),
                )
                scene_json = scene_dir / f"{generator.operator_name}.json"
                if not scene_json.exists():
                    raise RuntimeError(
                        f"Final case JSON was not produced for platform={platform}, "
                        f"scene={scene_name!r}, operator={generator.operator_name}"
                    )
                scene_payload = json.loads(scene_json.read_text(encoding="utf-8"))
                if not isinstance(scene_payload, list):
                    raise ValueError(f"Converted case payload is not a list: {scene_json}")
                payload.extend(scene_payload)
            for new_id, case in enumerate(payload):
                if isinstance(case, dict):
                    case["id"] = new_id
            _atomic_write_text(
                target, json.dumps(payload, ensure_ascii=False, indent=4)
            )

        if layout_param:
            # dim_axes planned the tensor shapes/axis order; make the declared
            # layout attr agree with the actual per-case tensor layout.
            _sync_layout_param(payload, layout_param)
            _atomic_write_text(
                target, json.dumps(payload, ensure_ascii=False, indent=4)
            )

        if not target.exists():
            raise RuntimeError(
                f"Final case JSON was not produced for platform={platform}, "
                f"operator={base_generator.operator_name}"
            )
        if not isinstance(payload, list):
            raise ValueError(f"Converted case payload is not a list: {target}")
        per_platform_paths[platform] = target
        per_platform_counts[platform] = len(payload)
        if not payload:
            raise RuntimeError(
                f"ZERO_CASES_GENERATED: platform={platform}, "
                f"operator={base_generator.operator_name}; inspect generation.log"
            )

    return per_platform_paths, per_platform_counts, checkpoint_paths


def generate_hs_scenario_outputs(
    constraints: dict[str, Any],
    count: int,
    seed: int,
    jsonl_save_path: Path,
    output_dir: Path,
    args: argparse.Namespace | None = None,
) -> tuple[dict[str, Path], dict[str, int], dict[str, Path], dict[str, Any]]:
    """Generate HS cases scenario-by-scenario through the retained generator."""
    from agent.generators.data_definition.param_models_def import RunPlatform
    from agent.generators.facade import TestCaseGenerator
    from agent.hs.scenario_planner import (
        plan_hs_scenarios,
        pin_scenario_constraints,
        project_hs_case,
    )

    probe = TestCaseGenerator(constraints, seed=seed)
    platforms = probe.supported_platforms or [RunPlatform.DEFAULT_PLATFORM.value]
    operator_name = probe.operator_name
    per_platform_paths: dict[str, Path] = {}
    per_platform_counts: dict[str, int] = {}
    checkpoint_paths: dict[str, Path] = {}
    scenario_stats: dict[str, Any] = {}
    output_dir.mkdir(parents=True, exist_ok=True)

    for platform in platforms:
        sanitized = platform.replace("/", "_")
        target = output_dir / f"cases_{sanitized}.json"
        plans = plan_hs_scenarios(constraints, count, platform)
        combined: list[dict[str, Any]] = []
        platform_stats: list[dict[str, Any]] = []
        for scenario_index, scenario in enumerate(plans):
            if scenario.count < 1:
                continue
            scenario_constraints = pin_scenario_constraints(constraints, scenario)
            scenario_generator = TestCaseGenerator(
                scenario_constraints, seed=seed + scenario_index,
                row_completion_mode=getattr(args, "row_completion", "off"),
                row_completion_target_columns=_row_completion_targets(args),
            )
            scenario_root = jsonl_save_path / sanitized / scenario.name
            generated = scenario_generator.generate_for_platform(
                platform,
                scenario.count,
                jsonl_save_path=str(scenario_root),
                json_save_path=str(scenario_root),
            )
            payload = [
                project_hs_case(
                    case.model_dump(), operator_name, scenario,
                    len(combined) + ordinal, constraints, platform,
                )
                for ordinal, case in enumerate(generated)
            ]
            if len(payload) != scenario.count:
                raise RuntimeError(
                    "HS_SCENARIO_GENERATION_INCOMPLETE: "
                    f"platform={platform}, scenario={scenario.name}, "
                    f"requested={scenario.count}, generated={len(payload)}"
                )
            combined.extend(payload)
            # The retained generator converts its transient JSONL to this JSON
            # file. Overwrite it with the projected payload so checkpoints and
            # final per-platform files describe the same runnable cases.
            scenario_checkpoint = scenario_root / f"{operator_name}.json"
            scenario_checkpoint.write_text(
                json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            platform_stats.append({
                "name": scenario.name,
                "requested": scenario.count,
                "generated": len(payload),
                "fixed_attrs": scenario.fixed_attrs,
            })
        if not combined:
            raise RuntimeError(
                f"ZERO_CASES_GENERATED: platform={platform}, operator={operator_name}"
            )
        for case_id, case in enumerate(combined):
            case["id"] = case_id
        target.write_text(
            json.dumps(combined, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        per_platform_paths[platform] = target
        per_platform_counts[platform] = len(combined)
        checkpoint_paths[platform] = jsonl_save_path / sanitized
        scenario_stats[platform] = platform_stats

    return per_platform_paths, per_platform_counts, checkpoint_paths, scenario_stats
def _apply_runtime_ranksize_pin(constraints: dict, server_config_path: Path) -> int | None:
    """Pin ``rankSize`` to ``len(fusion_devices)`` in-memory for fusion ops.

    Fusion distributed operators require ``rankSize == world_size`` (the
    actual communication-domain card count): the operator's alltoAll exchanges
    over ``rankSize`` cards and the CPU golden builds
    ``A=[BS/world_size, H*world_size]`` to matmul with ``x2=[H*rankSize, N]``.
    The doc-derived constraints list the operator's *supported* rankSize values
    per platform (e.g. A2: {2,4,8}), but the harness only provisions
    ``len(fusion_devices)`` cards — so unpinned cases with rankSize != world_size
    are unrunnable (CPU golden matmul shape mismatch; NPU alltoAll over a
    too-large group).

    This narrows the rankSize candidate source (``allowed_range_value.value``)
    and the mirrored ``self_value_enum`` constraint to ``[world_size]``, in
    memory only — the on-disk ``constraints.json`` stays doc-faithful. Returns
    the pinned ``world_size``, or ``None`` when no pinning applies (no
    ``rankSize`` param, or no fusion_devices in the config).
    """
    from scripts.runtime_config import resolve_fusion_world_size

    world_size = resolve_fusion_world_size(server_config_path)
    if world_size is None:
        return None
    # Parameter definitions live under the top-level "inputs" key (keyed by
    # param name -> platform -> spec); fall back to "parameters" in case a
    # future schema renames it.
    parameters = constraints.get("inputs")
    if not isinstance(parameters, dict):
        parameters = constraints.get("parameters")
    if not isinstance(parameters, dict) or not isinstance(parameters.get("rankSize"), dict):
        return None
    rank_param = parameters["rankSize"]
    # Narrow the per-platform candidate enum (the source the generator draws
    # rankSize from) so it has no choice but world_size.
    for spec in rank_param.values():
        if isinstance(spec, dict) and isinstance(spec.get("allowed_range_value"), dict):
            spec["allowed_range_value"]["value"] = [world_size]
    # Keep the mirrored self_value_enum constraint consistent, in case the
    # solver also consults it as a candidate source.
    cip = constraints.get("constraints_in_parameters")
    if isinstance(cip, dict):
        for bucket in cip.values():
            if not isinstance(bucket, list):
                continue
            for entry in bucket:
                if not isinstance(entry, dict):
                    continue
                if (
                    entry.get("expr_type") == "self_value_enum"
                    and entry.get("relation_params") == ["rankSize"]
                    and "rankSize.range_value" in entry.get("expr", "")
                ):
                    entry["expr"] = f"rankSize.range_value in [{world_size}]"
    return world_size


def _log_ranksize_distribution(
    per_platform_paths: dict[str, Path], pinned_ws: int | None
) -> None:
    """Best-effort: log the rankSize value distribution per generated file."""
    if pinned_ws is None:
        return
    from collections import Counter

    for platform, path in per_platform_paths.items():
        try:
            cases = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        if not isinstance(cases, list):
            continue
        counts: Counter = Counter()
        for case in cases:
            if not isinstance(case, dict):
                continue
            flat: list = []
            for it in case.get("inputs", []):
                flat.extend(it if isinstance(it, list) else [it])
            for it in flat:
                if isinstance(it, dict) and it.get("name") == "rankSize":
                    counts[it.get("range_values")] += 1
        logger.info(
            "rankSize distribution [%s]: %s (expected 100%% = %d)",
            platform,
            dict(counts),
            pinned_ws,
        )


class _PhaseProgress:
    """覆盖模式三类用例的阶段进度，落盘 ``<iter>/atk_coverage/generation/generation_phases.json``。

    只登记 ``--atk-case-types`` 涉及的类型；状态按 pending → running → done / error 迁移。
    写盘失败只记一次告警，不影响生成。
    """

    def __init__(self, output_dir: Path, case_types) -> None:
        self._path = generation_phases_path(output_dir)
        names = [name for name in ATK_CASE_TYPES if name in case_types]
        self._data: dict[str, Any] = {
            "case_types": names,
            "phases": {name: {"state": "pending"} for name in names},
        }
        self._warned = False
        self._flush()

    def start(self, name: str) -> None:
        phase = self._data["phases"].get(name)
        if phase is None:
            return
        phase.update({"state": "running", "started_epoch": round(time.time(), 3)})
        self._flush()

    def callback(self, name: str):
        """返回 ``on_target(done, total)``：逐目标进度写入该阶段。"""

        def _report(done: int, total: int) -> None:
            phase = self._data["phases"].get(name)
            if phase is None or phase.get("state") != "running":
                return
            phase["done"] = int(done)
            phase["total"] = int(total)
            self._flush()

        return _report

    def finish(self, name: str, *, cases: int | None = None, state: str = "done") -> None:
        phase = self._data["phases"].get(name)
        if phase is None:
            return
        phase["state"] = state
        phase["ended_epoch"] = round(time.time(), 3)
        if cases is not None:
            phase["cases"] = int(cases)
        self._flush()

    def _flush(self) -> None:
        try:
            _atomic_write_json(self._path, self._data)
        except OSError as exc:
            if not self._warned:
                self._warned = True
                logger.warning("phase progress not written: %s", exc)


def _main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--constraints", required=True)
    parser.add_argument(
        "--output",
        required=True,
        help=(
            "输出目录定位 + legacy 兼容路径；产物文件名固定"
            "（cases.json / cases_ttk.csv / generation_summary.json），"
            "不取本参数的文件名"
        ),
    )
    parser.add_argument("--count", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--combination-strategy",
        choices=("constructive", "backtrack"),
        default="constructive",
        help="参数组合生成策略：constructive（默认，从合法簇元组出发填充）/ backtrack（旧回溯行为）",
    )
    parser.add_argument(
        "--row-completion-target-columns",
        default=None,
        help="逗号分隔的目标列（如 x_dtype）；缺省按约束分支自动推导",
    )
    parser.add_argument(
        "--row-completion",
        choices=["off", "dry", "apply"],
        default="apply",
        help="稀有行就地成套化：默认 apply（写回）；dry 只统计；off 关闭",
    )
    parser.add_argument(
        "--disable-pict",
        action="store_true",
        help="跳过真实 PICT，直接用 in_process 生成（用于单独度量 in_process 路径）")

    parser.add_argument("--dim-axes-config",
        default=None,
        help="维度轴取值配置路径；缺省使用 agent/generators/configs/dim_axes.json（存在时）。",
    )
    parser.add_argument(
        "--test-framework", choices=("atk", "ttk"), default="atk",
        help=(
            "测试框架；ttk 会按算子名分流：aclnn* 输出 TTK ACLNN CSV，"
            "torch_npu.* 输出 TTK E2E CSV。"
        ),
    )
    parser.add_argument(
        "--atk-coverage",
        action="store_true",
        default=False,
        help=(
            "启用 ATK 用例覆盖规则 v2（规则配置 agent/generators/configs/atk_coverage_v2.json）。"
            "仅 test_framework=atk 生效；必须同时显式给出 --count。"
            "生成后自动跑 validate_atk_coverage.py（21 条规则），GAP 摘要写入 "
            "generation_summary.json 的 atk_coverage 字段。"
        ),
    )
    parser.add_argument(
        "--atk-coverage-mode",
        choices=("strict", "advisory"),
        default="strict",
        help="只记录到 generation_summary.json 的 atk_coverage.mode；当前 GATE 对 GAP 只记 warnings，不阻断",
    )
    parser.add_argument(
        "--atk-standard",
        choices=("commercial", "ecosystem"),
        default="commercial",
        help=(
            "ATK 标准参数（商用 / 生态）：决定 --atk-case-types 缺省时生成哪几类用例，"
            "以及各类用例的数量口径；仅 --atk-coverage 下生效。"
        ),
    )
    parser.add_argument(
        "--atk-case-types",
        default=None,
        help=(
            "逗号分隔的用例类型 normal,special,invalid；显式整体替换、不做合并。"
            "缺省按标准解析：商业标准三类都生成，生态标准不生成异常用例。"
            "仅 --atk-coverage 下有意义。"
        ),
    )
    parser.add_argument(
        "--platform",
        default=None,
        help=(
            "可选：显式指定执行平台（atk 的 cases.json 与 ttk 的 "
            "cases_ttk.csv 出自同一选择）。未指定时优先场景阶段单选设备，"
            "再按 servers.json 中的服务器及 platforms 顺序选择第一个已有 "
            "per-platform cases 的平台。"
        ),
    )
    parser.add_argument(
        "--csv-plugin",
        default=None,
        help=(
            "TTK 专用：基础 cases_ttk.csv 生成后，调用该本地 Python 脚本做 "
            "CSV 后处理。脚本契约：--input_case_csv <基础CSV> "
            "--output_case_csv <最终CSV>。启用时跳过文档驱动的辅助参数构造/"
            "groupListData materialize/aux golden.py；ttk_plugin 值契约保留。"
        ),
    )
    parser.add_argument(
        "--hs-scenario-mode",
        choices=("original", "planned"),
        default="original",
        help=(
            "torch_npu + TTK 用例生成模式；original（默认）直接使用 "
            "agent.generators 原生逻辑，不做场景拆分、属性固定或 case 投影；"
            "planned 显式按 "
            "TND/BSND/paged_attention 分场景固定并投影用例，"
            "对 ACLNN/ATK 无影响。"
        ),
    )
    parser.add_argument(
        "--jsonl-save-path",
        default=None,
        help="JSONL checkpoint 根目录；默认写入 <output-dir>/jsonl_checkpoints",
    )
    parser.add_argument(
        "--iter-dir",
        default=None,
        help="可选: 迭代目录 (如 runs/<run>/iter_001)。传入后, "
        "生成过程日志会写到 <iter-dir>/generation.log。",
    )
    parser.add_argument(
        "--server-config",
        default=str(ROOT / "servers.json"),
        help=(
            "服务器配置路径：TTK 平台选择会读取 servers/platforms；fusion "
            "分布式算子还会读取 fusion_devices，将 rankSize 钉为实际卡数。"
            "默认项目根 servers.json；文件不存在或无 fusion server 时不钉值。"
        ),
    )
    args = parser.parse_args()
    atk_coverage_active = _atk_coverage_active(args)
    atk_case_types, atk_case_types_source = _resolve_atk_case_types(
        args.atk_case_types, args.atk_standard,
        coverage_active=atk_coverage_active, framework=args.test_framework)
    if args.count is None:
        if atk_coverage_active and "normal" in atk_case_types:
            raise SystemExit(
                "--atk-coverage 需要显式指定 --count：N 取传入的 case_count，不用默认值")
        args.count = 10
    if args.count < 1:
        raise SystemExit("count must be positive")
    if args.csv_plugin and args.test_framework != "ttk":
        raise SystemExit("--csv-plugin 仅支持 --test-framework ttk")
    csv_plugin_path = (
        _resolve_csv_plugin_path(args.csv_plugin) if args.csv_plugin else None
    )
    phases = (_PhaseProgress(Path(args.output).parent, atk_case_types)
              if atk_coverage_active else None)

    iter_dir = Path(args.iter_dir) if args.iter_dir else None
    iter_log_path = _setup_iter_log(iter_dir) if iter_dir else None

    started = time.monotonic()
    logger.info(
        "start: constraints=%s output=%s count=%d seed=%d iter_dir=%s "
        "hs_scenario_mode=%s",
        args.constraints,
        args.output,
        args.count,
        args.seed,
        iter_dir or "(none)",
        args.hs_scenario_mode,
    )

    constraints_path = Path(args.constraints)
    output_path = Path(args.output)
    if atk_coverage_active and "normal" not in atk_case_types:
        # 只生成特殊值：独立分支，不进正常用例生成链（也不产出 cases.json）
        return _run_special_only(
            args, constraints_path, output_path.parent,
            case_types=atk_case_types, source=atk_case_types_source, phases=phases)
    if phases is not None:
        phases.start("normal")
    jsonl_save_path = (
        Path(args.jsonl_save_path)
        if args.jsonl_save_path
        else output_path.parent / "jsonl_checkpoints"
    )
    constraints = json.loads(constraints_path.read_text(encoding="utf-8"))
    from scripts.normalize_constraints import normalize_constraints

    normalized_count = normalize_constraints(constraints)
    if normalized_count:
        logger.info(
            "normalized %d type-dependent constraint attribute values",
            normalized_count,
        )
    if str(constraints.get("operator_name", "")).startswith(("torch_npu.", "torch.npu.")):
        from agent.hs.constraint_validation import validate_hs_constraints

        hs_constraint_errors = validate_hs_constraints(constraints)
        if hs_constraint_errors:
            logger.warning(
                "HS constraint semantic warnings (non-blocking): %s",
                json.dumps(hs_constraint_errors[:20], ensure_ascii=False),
            )
    logger.info(
        "constraints loaded: operator=%s, product_support=%d 项",
        constraints.get("operator_name", "<unknown>"),
        len(constraints.get("product_support", [])),
    )

    # Pin rankSize to len(fusion_devices) for fusion distributed operators so
    # generated cases are runnable on the provisioned hardware (rankSize must
    # equal the actual card count). In-memory only; the on-disk
    # constraints.json stays doc-faithful. No-op when the operator has no
    # rankSize param or servers.json has no fusion_devices. See plan
    # golden-crafting-chipmunk.md.
    server_config_path = Path(args.server_config)
    pinned_ws = _apply_runtime_ranksize_pin(constraints, server_config_path)
    if pinned_ws is not None:
        logger.info(
            "rankSize pinned to %d (= len(fusion_devices) from %s) for fusion run",
            pinned_ws,
            server_config_path,
        )

    # Reference entry point — facade.TestCaseGenerator delegates to
    # ``single_operator_handle`` for each platform.
    from agent.generators.facade import TestCaseGenerator

    generator = TestCaseGenerator(
        constraints,
        seed=args.seed,
        combination_strategy=getattr(args, "combination_strategy", "constructive"),
        pict_enabled=not getattr(args, "disable_pict", False),
        row_completion_mode=getattr(args, "row_completion", "off"),
        row_completion_target_columns=_row_completion_targets(args),
    )
    output_dir = output_path.parent
    generation_status_path = output_dir / "generation_status.json"
    # Single scene source: map the user's --scenes choice (run_state.scene.selection)
    # onto the operator's dim_axes profile. Multi-select is supported (one generator
    # per selected scene; --case-count is split across them per platform). Fail-closed
    # when a dim_axes operator is in an enabled scene-scoped run but the selection
    # names none of its scenes — never silently fall back to legacy shapes.
    # dim_axes 是 TTK 专属流程；ATK 不解析也不加载 dim_axes，走文档驱动 legacy shape。
    dim_axes_enabled = args.test_framework == "ttk"
    if dim_axes_enabled:
        try:
            dim_axes_scenes, dim_axes_reason = _resolve_dim_axes_scenes(
                output_dir,
                str(constraints.get("operator_name", "")),
                args.dim_axes_config,
            )
        except Exception as dim_axes_exc:
            _atomic_write_json(generation_status_path, {
                "state": "failed",
                "code": "DIM_AXES_SCENE_UNRESOLVED",
                "message": str(dim_axes_exc),
            })
            logger.error("dim_axes scene resolution failed: %s", dim_axes_exc)
            raise
        logger.info(
            "dim_axes scenes resolved from run_state.scene.selection: scenes=%s reason=%s",
            dim_axes_scenes, dim_axes_reason,
        )
    else:
        dim_axes_scenes, dim_axes_reason = [], "dim_axes_disabled_non_ttk"
        logger.info(
            "dim_axes disabled for test_framework=%s; using legacy shapes",
            args.test_framework,
        )
    if dim_axes_scenes:
        scene_generators = [
            (
                scene,
                TestCaseGenerator(
                    constraints,
                    seed=args.seed,
                    dim_axes_config_path=args.dim_axes_config,
                    dim_axes_scene=scene,
                    row_completion_mode=getattr(args, "row_completion", "off"),
                    row_completion_target_columns=_row_completion_targets(args),
                    dim_axes_enabled=dim_axes_enabled,
                ),
            )
            for scene in dim_axes_scenes
        ]
    else:
        coverage_handle_fn = None
        coverage_handle_kwargs = None
        if atk_coverage_active:
            # 覆盖规则路径：组合根换成覆盖规则的生成入口，关闭开关时不导入新包
            from agent.generators.atk_coverage.generate import coverage_single_operator_handle

            coverage_handle_fn = coverage_single_operator_handle
            coverage_handle_kwargs = {"output_dir": str(output_path.parent)}
        scene_generators = [(
            None,
            TestCaseGenerator(
                constraints,
                seed=args.seed,
                dim_axes_config_path=args.dim_axes_config,
                dim_axes_scene=None,
                dim_axes_enabled=dim_axes_enabled,
                row_completion_mode=getattr(args, "row_completion", "off"),
                row_completion_target_columns=_row_completion_targets(args),
                handle_fn=coverage_handle_fn,
                handle_kwargs=coverage_handle_kwargs,
            ),
        )]
    generator = scene_generators[0][1]
    layout_param = _dim_axes_layout_param(
        str(constraints.get("operator_name", "")),
        dim_axes_scenes,
        args.dim_axes_config,
    )
    if args.test_framework == "ttk":
        _atomic_write_json(generation_status_path, {
            "state": "in_progress",
            "message": (
                "TTK generation has not completed; EXECUTE must not reuse "
                "stale cases.json or CSV artifacts from an earlier attempt."
            ),
        })
        if csv_plugin_path is not None and not csv_plugin_path.is_file():
            message = f"csv plugin not found: {csv_plugin_path}"
            _atomic_write_json(generation_status_path, {
                "state": "failed",
                "code": "CSV_PLUGIN_NOT_FOUND",
                "message": message,
            })
            raise RuntimeError(f"CSV_PLUGIN_NOT_FOUND: {message}")
    scenario_generation: dict[str, Any] = {}
    if args.test_framework == "ttk":
        from agent.hs import is_hs_operator

        if (
            is_hs_operator(generator.operator_name)
            and args.hs_scenario_mode == "planned"
        ):
            (
                per_platform_paths,
                per_platform_counts,
                checkpoint_paths,
                scenario_generation,
            ) = generate_hs_scenario_outputs(
                constraints, args.count, args.seed, jsonl_save_path, output_dir, args=args
            )
        else:
            per_platform_paths, per_platform_counts, checkpoint_paths = generate_platform_outputs(
                scene_generators, args.count, jsonl_save_path, output_dir,
                layout_param=layout_param,
            )
    else:
        coverage_platform = None
        if atk_coverage_active:
            # 只生成选中的执行平台：5 个 product_support 平台各生成 N 条只有 1 个进
            # cases.json，N 大时是 5 倍求解量（N=30000 时不可接受）。
            _supported = list(generator.supported_platforms or [])
            if _supported:
                coverage_platform, _coverage_reason = _select_execution_platform(
                    {p: Path(p) for p in _supported},
                    args.platform,
                    args.server_config,
                    scene_platform=_scene_platform_preference(output_dir),
                    strict=False,
                )
                logger.info(
                    "atk-coverage: generating only selected platform %s (%s)",
                    coverage_platform, _coverage_reason,
                )
        per_platform_paths, per_platform_counts, checkpoint_paths = generate_platform_outputs(
            scene_generators, args.count, jsonl_save_path, output_dir,
            layout_param=layout_param,
            only_platform=coverage_platform if atk_coverage_active else None,
        )

    # ── Execution platform selection (unified for atk and ttk) ──────────
    # cases.json is this iteration's framework-neutral case file: the
    # selected execution platform's cases, while every per-platform JSON
    # generated above is preserved for audit/replay. Priority: explicit
    # --platform, then a single scene-stage device selection, then
    # servers.json order (see _select_execution_platform).
    operator_name = generator.operator_name
    selected_platform, platform_selection_reason = _select_execution_platform(
        per_platform_paths,
        args.platform,
        args.server_config,
        scene_platform=_scene_platform_preference(output_dir),
        strict=(args.test_framework == "ttk"),
    )
    logger.info(
        "execution platform selected: %s (%s)",
        selected_platform,
        platform_selection_reason,
    )
    cases_json_path = output_dir / "cases.json"
    selected_source = per_platform_paths[selected_platform]
    materialization_report = None
    per_platform_execution_paths = dict(per_platform_paths)

    if args.test_framework == "ttk":
        selected_materialized_source: Path | None = None
        if csv_plugin_path is None and operator_name == "aclnnScatterPaKvCache":
            from scripts.atk_to_ttk_aclnn import (
                materialize_scatter_pa_kv_cache_cases,
            )

            per_platform_materialization: dict[str, Any] = {}
            for platform, platform_path in per_platform_paths.items():
                platform_cases = json.loads(
                    platform_path.read_text(encoding="utf-8")
                )
                materialized_cases, report = (
                    materialize_scatter_pa_kv_cache_cases(platform_cases)
                )
                materialized_path = platform_path.with_name(
                    f"{platform_path.stem}_ttk_materialized.json"
                )
                materialized_path.write_text(
                    json.dumps(
                        materialized_cases, ensure_ascii=False, indent=2
                    ),
                    encoding="utf-8",
                )
                per_platform_materialization[platform] = {
                    **report,
                    "source_file": str(platform_path),
                    "materialized_file": str(materialized_path),
                }
                if platform == selected_platform:
                    selected_materialized_source = materialized_path
                per_platform_execution_paths[platform] = materialized_path
            materialization_report = {
                "operator": operator_name,
                "reason": (
                    "generic generation does not yet solve the operator's "
                    "correlated documented scenarios atomically"
                ),
                "per_platform": per_platform_materialization,
            }
            (output_dir / "ttk_materialization_report.json").write_text(
                json.dumps(
                    materialization_report, ensure_ascii=False, indent=2
                ),
                encoding="utf-8",
            )
        if csv_plugin_path is None and operator_name == "torch_npu.npu_mla_prolog_v3":
            from scripts.atc_to_ttk import materialize_mla_prolog_v3_ttk_cases

            per_platform_materialization: dict[str, Any] = {}
            for platform, platform_path in per_platform_paths.items():
                platform_cases = json.loads(
                    platform_path.read_text(encoding="utf-8")
                )
                materialized_cases, report = (
                    materialize_mla_prolog_v3_ttk_cases(platform_cases)
                )
                materialized_path = platform_path.with_name(
                    f"{platform_path.stem}_ttk_materialized.json"
                )
                materialized_path.write_text(
                    json.dumps(
                        materialized_cases, ensure_ascii=False, indent=2
                    ),
                    encoding="utf-8",
                )
                per_platform_materialization[platform] = {
                    **report,
                    "source_file": str(platform_path),
                    "materialized_file": str(materialized_path),
                }
                if platform == selected_platform:
                    selected_materialized_source = materialized_path
                per_platform_execution_paths[platform] = materialized_path
            materialization_report = {
                "operator": operator_name,
                "reason": (
                    "original generation samples MLA's correlated mode, dtype, "
                    "presence, rank and format axes independently; use a "
                    "documented functional baseline for TTK execution"
                ),
                "per_platform": per_platform_materialization,
            }
            (output_dir / "ttk_materialization_report.json").write_text(
                json.dumps(
                    materialization_report, ensure_ascii=False, indent=2
                ),
                encoding="utf-8",
            )
        if csv_plugin_path is None and operator_name == "torch_npu.npu_sparse_flash_attention":
            from scripts.atc_to_ttk import materialize_sparse_attention_ttk_cases

            per_platform_materialization: dict[str, Any] = {}
            for platform, platform_path in per_platform_paths.items():
                platform_cases = json.loads(
                    platform_path.read_text(encoding="utf-8")
                )
                platform_cases, report = materialize_sparse_attention_ttk_cases(
                    platform_cases
                )
                platform_path.write_text(
                    json.dumps(platform_cases, ensure_ascii=False, indent=2),
                    encoding="utf-8",
                )
                per_platform_materialization[platform] = report
            materialization_report = {
                "operator": operator_name,
                "per_platform": per_platform_materialization,
            }
            (output_dir / "ttk_materialization_report.json").write_text(
                json.dumps(materialization_report, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        if csv_plugin_path is None and operator_name == "torch_npu.npu_quant_lightning_indexer":
            from scripts.atc_to_ttk import (
                materialize_quant_lightning_indexer_ttk_cases,
            )

            per_platform_materialization: dict[str, Any] = {}
            for platform, platform_path in per_platform_paths.items():
                platform_cases = json.loads(
                    platform_path.read_text(encoding="utf-8")
                )
                materialized_cases, report = (
                    materialize_quant_lightning_indexer_ttk_cases(
                        platform_cases
                    )
                )
                materialized_path = platform_path.with_name(
                    f"{platform_path.stem}_ttk_materialized.json"
                )
                materialized_path.write_text(
                    json.dumps(
                        materialized_cases, ensure_ascii=False, indent=2
                    ),
                    encoding="utf-8",
                )
                per_platform_materialization[platform] = {
                    **report,
                    "source_file": str(platform_path),
                    "materialized_file": str(materialized_path),
                }
                if platform == selected_platform:
                    selected_materialized_source = materialized_path
                per_platform_execution_paths[platform] = materialized_path
            materialization_report = {
                "operator": operator_name,
                "reason": (
                    "range-only TTK cannot represent multi-batch prefix sums "
                    "or unconstrained PageAttention indices safely; retain raw "
                    "generator output and execute a documented smoke projection"
                ),
                "per_platform": per_platform_materialization,
            }
            (output_dir / "ttk_materialization_report.json").write_text(
                json.dumps(
                    materialization_report, ensure_ascii=False, indent=2
                ),
                encoding="utf-8",
            )
        selected_source = (
            selected_materialized_source
            or per_platform_execution_paths[selected_platform]
        )

    aux_report: dict[str, Any] = {
        "operator_name": operator_name,
        "specs": [],
        "updated_cases": 0,
        "updated_params": 0,
    }
    specs: list[dict[str, Any]] = []
    if args.test_framework == "ttk":
        from scripts.operator_aux_params import inject_aux_params_into_file

        if csv_plugin_path is not None:
            # ``--csv-plugin`` owns ALL serialized-tensor content. Skip the
            # plugin value-contract detection/injection entirely: no
            # ``*_values`` are generated or injected into cases; the external
            # script writes them into the final CSV. Only the structural CSV
            # (shapes/dtypes/formats/attributes skeleton) is produced here.
            specs = []
        else:
            from scripts.operator_aux_params import ensure_run_aux_specs

            spec_payload = ensure_run_aux_specs(
                output_dir.parent, operator_name, constraints,
            )
            specs = spec_payload.get("aux_params", []) or []
        if specs:
            aux_report = inject_aux_params_into_file(
                selected_source, operator_name, specs=specs,
            )
        if csv_plugin_path is None:
            plugin = next(
                (spec.get("plugin") for spec in specs if spec.get("plugin")),
                None,
            )
            if plugin:
                plugin_path = ROOT / plugin
                if plugin_path.is_file():
                    shutil.copy2(plugin_path, output_dir / "golden.py")
                else:
                    logger.warning("aux plugin not found: %s", plugin_path)
            elif specs:
                aux_targets = {
                    spec["name"]: spec.get("signature_index")
                    for spec in specs
                    if spec.get("signature_index") is not None
                    and spec.get("value_kind") != "tensor_values"
                }
                if aux_targets:
                    template = (
                        ROOT / "scripts" / "aux_input_plugin_template.py"
                    ).read_text(encoding="utf-8")
                    template = template.replace(
                        "AUX_TARGETS = {}",
                        f"AUX_TARGETS = {aux_targets!r}",
                        1,
                    )
                    template = template.replace(
                        '__input__ = {"aclnn": {}}',
                        "__input__ = {\"aclnn\": {"
                        + json.dumps(operator_name)
                        + ': "apply_aux_params"}}',
                        1,
                    )
                    (output_dir / "golden.py").write_text(
                        template, encoding="utf-8",
                    )
                else:
                    logger.warning(
                        "aux params have no signature_index; generic input plugin "
                        "not generated"
                    )
        if aux_report.get("updated_params"):
            logger.info(
                "injected auxiliary params: %s",
                json.dumps(
                    {
                        "specs": [
                            spec.get("name") for spec in aux_report.get("specs", [])
                        ],
                        "updated_cases": aux_report.get("updated_cases"),
                        "updated_params": aux_report.get("updated_params"),
                    },
                    ensure_ascii=False,
                ),
            )

    # Framework-neutral cases.json: written for atk and ttk alike,
    # and before generation_summary.json, so completion detection (which
    # watches the summary) never reports a finished generation without
    # this artifact.
    _atomic_write_text(
        cases_json_path, selected_source.read_text(encoding="utf-8"),
    )
    if (
            args.test_framework == "ttk"
            and csv_plugin_path is None
            and any(
        spec.get("value_kind") == "tensor_values" for spec in specs
    )
    ):
        try:
            from scripts.operator_aux_params import apply_plugin_case_contract
        except ModuleNotFoundError:
            from operator_aux_params import apply_plugin_case_contract
        contract_report = apply_plugin_case_contract(cases_json_path)
        _atomic_write_json(
            output_dir / "plugin_case_contract_report.json",
            contract_report,
        )

    csv_plugin_report: dict[str, Any] | None = None
    if args.test_framework == "ttk":
        if operator_name.startswith("aclnn"):
            from scripts.atk_to_ttk_aclnn import convert_file
            from scripts.validate_ttk_aclnn_csv import validate_csv

            ttk_output = output_dir / "cases_ttk.csv"
            ttk_temporary = ttk_output.with_name(f".{ttk_output.name}.tmp")
            plugin_value_params = {
                str(spec["target_param"]).casefold()
                for spec in specs
                if spec.get("target_param")
                   and spec.get("value_kind") == "tensor_values"
            }
            if csv_plugin_path is not None:
                # Values come from the external plugin, but the *shape* of the
                # value-carrying tensors must stay concrete so the plugin can
                # derive lengths/totals from ``tensor_view_shapes``. Keep them
                # out of the ``plugin_always`` sentinel set by reading target
                # params straight from the static plugin requirements (if any).
                from scripts.operator_aux_params import (
                    plugin_value_target_params,
                )

                plugin_value_params |= plugin_value_target_params(
                    output_dir.parent
                )
            attr_axes = _dim_axes_attr_axes(
                str(constraints.get("operator_name", "")),
                dim_axes_scenes,
                args.dim_axes_config,
            )
            conversion = convert_file(
                cases_json_path, ttk_temporary, constraints=constraints,
                plugin_value_params=plugin_value_params,
                attr_axes=attr_axes,
            )
            aux_materializations: list[dict[str, Any]] = []
            group_list_report = None
            if csv_plugin_path is None and aux_report.get("updated_params"):
                from scripts.materialize_group_list_data import materialize_csv

                for spec in specs:
                    attr_name = spec.get("name")
                    if not attr_name:
                        continue
                    report_path = output_dir / (
                        "group_list_data_report.json"
                        if attr_name == "groupListData"
                        else f"{attr_name}_materialize_report.json"
                    )
                    report = materialize_csv(
                        ttk_temporary,
                        ttk_temporary,
                        target="aclnn",
                        clear_range=True,
                        api_name=operator_name,
                        attr_name=attr_name,
                        validator=spec.get("validator", "group_list_data"),
                        target_param=spec.get("target_param", ""),
                        group_list_index=spec.get("tensor_index", 8),
                        report_json=report_path,
                    )
                    if not report.get("ok"):
                        raise SystemExit(
                            f"{attr_name} materialization failed: "
                            + json.dumps(
                                report.get("errors", []),
                                ensure_ascii=False,
                            )
                        )
                    aux_materializations.append({
                        "attr_name": attr_name,
                        "spec": spec,
                        "report": report,
                        "report_path": str(report_path),
                    })
                    if attr_name == "groupListData":
                        group_list_report = report
                _atomic_write_json(
                    output_dir / "aux_params_report.json",
                    {
                        "ok": True,
                        "operator_name": operator_name,
                        "specs": specs,
                        "materializations": aux_materializations,
                    },
                )
            csv_validation = validate_csv(ttk_temporary)
            conversion_failures = [
                entry for entry in conversion["audit"] if entry["issues"]
            ]
            if conversion_failures or not csv_validation["valid"]:
                logger.warning(
                    "TTK ACLNN adapter validation warnings (non-blocking): %s",
                    json.dumps(
                        {
                            "case_failures": conversion_failures[:5],
                            "csv_issues": csv_validation["issues"][:20],
                            "csv_warnings": csv_validation["warnings"][:20],
                        }, ensure_ascii=False,
                    ),
                )
            conversion = {**conversion, "csv_validation": csv_validation}
            ttk_temporary.replace(ttk_output)
            conversion["destination"] = str(ttk_output)
            if csv_plugin_path is not None:
                csv_plugin_report = _apply_csv_plugin(
                    plugin_path=csv_plugin_path,
                    output_dir=output_dir,
                    ttk_output=ttk_output,
                    generation_status_path=generation_status_path,
                    baseline_validation=csv_validation,
                )
            for item in aux_materializations:
                report = item["report"]
                report["input_csv"] = str(ttk_output)
                report["output_csv"] = str(ttk_output)
                _atomic_write_json(Path(item["report_path"]), report)
            if aux_materializations:
                _atomic_write_json(
                    output_dir / "aux_params_report.json",
                    {
                        "ok": True,
                        "operator_name": operator_name,
                        "specs": specs,
                        "materializations": aux_materializations,
                    },
                )
            summary = {
                "operator_name": operator_name,
                "test_framework": "ttk",
                "ttk_mode": "aclnn",
                "intermediate_model": str(cases_json_path),
                "selected_platform": selected_platform,
                "platform_selection_reason": platform_selection_reason,
                "platforms": per_platform_counts,
                "per_platform_files": {
                    key: str(value) for key, value in per_platform_paths.items()
                },
                "per_platform_execution_files": {
                    key: str(value)
                    for key, value in per_platform_execution_paths.items()
                },
                "selected_execution_file": str(selected_source),
                "requested_per_platform": args.count,
                "total": conversion["case_count"],
                "semantically_clean_count": conversion["semantically_clean_count"],
                "output": str(ttk_output),
                "adapter": "scripts.atk_to_ttk_aclnn.convert_file",
                "csv_plugin": _csv_plugin_summary(csv_plugin_report),
                "serialized_tensor_generation": {
                    "mode": (
                        "external_csv_plugin"
                        if csv_plugin_path is not None else "builtin"
                    ),
                    "builtin_skipped": csv_plugin_path is not None,
                    "value_params": sorted(plugin_value_params),
                },
                "aux_params": aux_report,
                "aux_params_report": (
                    str(output_dir / "aux_params_report.json")
                    if aux_materializations else None
                ),
                "aux_materializations": [
                    {
                        "attr_name": item["attr_name"],
                        "report": item["report_path"],
                    }
                    for item in aux_materializations
                ],
                "group_list_data_report": (
                    str(output_dir / "group_list_data_report.json")
                    if group_list_report is not None else None
                ),
                "ttk_materialization": (
                    str(output_dir / "ttk_materialization_report.json")
                    if materialization_report is not None else None
                ),
                "golden_required": False,
                "ttk_command": (
                    f"python3 -m ttk aclnn -i {ttk_output.name} --plat=<plat>"
                ),
            }
            summary["artifact_hashes"] = {
                "selected_execution_file": _sha256(selected_source),
                "cases_json": _sha256(cases_json_path),
                "cases_csv": _sha256(ttk_output),
            }
            _atomic_write_json(output_dir / "generation_summary.json", summary)
            _atomic_write_json(
                output_dir / "ttk_conversion_audit.json", conversion,
            )
            _atomic_write_json(generation_status_path, {
                "state": "complete",
                "selected_platform": selected_platform,
                "selected_execution_file": str(selected_source),
                "cases_json": str(cases_json_path),
                "cases_csv": str(ttk_output),
                "csv_plugin_report": (
                    str(output_dir / "csv_plugin_report.json")
                    if csv_plugin_report is not None else None
                ),
                "artifact_hashes": summary["artifact_hashes"],
            })
            print(json.dumps(summary, ensure_ascii=False))
            return 0

        from agent.hs import is_hs_operator, validate_hs_cases
        from scripts.atc_to_ttk import convert_file, _ordered_input_tensor_names

        if not is_hs_operator(operator_name):
            raise SystemExit(
                "--test-framework ttk requires an aclnn* or documented "
                f"torch_npu operator: {operator_name}"
            )
        platform_audits: dict[str, dict[str, Any]] = {}
        platform_audit_paths: dict[str, str] = {}
        for platform, platform_path in per_platform_paths.items():
            platform_cases = json.loads(platform_path.read_text(encoding="utf-8"))
            audit = validate_hs_cases(platform_cases, constraints, platform)
            sanitized = platform.replace("/", "_")
            audit_path = output_dir / f"hs_case_audit_{sanitized}.json"
            audit_path.write_text(
                json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            platform_audits[platform] = audit
            platform_audit_paths[platform] = str(audit_path)
        concrete_cases = json.loads(cases_json_path.read_text(encoding="utf-8"))
        hs_case_audit = platform_audits[selected_platform]
        (output_dir / "hs_case_audit.json").write_text(
            json.dumps(hs_case_audit, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        failing_platforms = {
            platform: [entry for entry in audit["audit"] if entry["issues"]]
            for platform, audit in platform_audits.items()
            if audit["semantically_clean_count"] != audit["case_count"]
        }
        if failing_platforms:
            logger.warning(
                "HS case semantic warnings (non-blocking): %s",
                json.dumps(
                    {
                        platform: failures[:5]
                        for platform, failures in failing_platforms.items()
                    }, ensure_ascii=False,
                ),
            )
        missing_by_platform = {
            platform: audit["missing_scenarios"]
            for platform, audit in platform_audits.items()
            if audit["missing_scenarios"]
        }
        if missing_by_platform:
            logger.warning(
                "HS scenario coverage warnings (non-blocking): %s",
                json.dumps(missing_by_platform, ensure_ascii=False),
            )
        generation_gate_errors = _hs_generation_gate_errors(
            platform_audits,
            selected_platform,
            args.hs_scenario_mode,
        )
        if generation_gate_errors:
            failure_payload = {
                "state": "failed",
                "code": "HS_SEMANTIC_GATE_FAILED",
                "message": (
                    "HS semantic generation gate rejected cases before TTK "
                    "conversion/EXECUTE"
                ),
                "selected_platform": selected_platform,
                "hs_scenario_mode": args.hs_scenario_mode,
                "errors": generation_gate_errors,
                "per_platform_hs_case_audits": platform_audit_paths,
            }
            _atomic_write_json(generation_status_path, failure_payload)
            raise RuntimeError("; ".join(generation_gate_errors))
        ttk_output = output_dir / "cases_ttk.csv"
        tensor_order = _ordered_input_tensor_names(constraints)
        ttk_temporary = ttk_output.with_name(f".{ttk_output.name}.tmp")
        attr_axes = _dim_axes_attr_axes(
            str(constraints.get("operator_name", "")),
            dim_axes_scenes,
            args.dim_axes_config,
        )
        conversion = convert_file(
            cases_json_path, ttk_temporary, selected_platform, tensor_order,
            attr_axes=attr_axes,
        )
        conversion_failures = [
            entry for entry in conversion["audit"] if entry["issues"]
        ]
        if conversion_failures or conversion["self_check_warnings"]:
            logger.warning(
                "TTK adapter validation warnings (non-blocking): %s",
                json.dumps(
                    {
                        "case_failures": conversion_failures[:5],
                        "self_check_warnings": conversion["self_check_warnings"][:10],
                    }, ensure_ascii=False,
                ),
            )
        ttk_temporary.replace(ttk_output)
        conversion["destination"] = str(ttk_output)
        if csv_plugin_path is not None:
            csv_plugin_report = _apply_csv_plugin(
                plugin_path=csv_plugin_path,
                output_dir=output_dir,
                ttk_output=ttk_output,
                generation_status_path=generation_status_path,
            )
        summary = {
            "operator_name": operator_name,
            "test_framework": "ttk",
            "intermediate_model": str(cases_json_path),
            "selected_platform": selected_platform,
            "platform_selection_reason": platform_selection_reason,
            "platforms": per_platform_counts,
            "per_platform_files": {k: str(v) for k, v in per_platform_paths.items()},
            "per_platform_execution_files": {
                key: str(value)
                for key, value in per_platform_execution_paths.items()
            },
            "selected_execution_file": str(selected_source),
            "requested_per_platform": args.count,
            "total": conversion["case_count"],
            "semantically_clean_count": conversion["semantically_clean_count"],
            "hs_semantically_clean_count": hs_case_audit["semantically_clean_count"],
            "hs_scenario_counts": hs_case_audit["scenario_counts"],
            "hs_domain_coverage": hs_case_audit["domain_coverage"],
            "hs_domain_coverage_complete": hs_case_audit["domain_coverage_complete"],
            "hs_scenario_mode": args.hs_scenario_mode,
            "scenario_generation": scenario_generation,
            "hs_case_audit": str(output_dir / "hs_case_audit.json"),
            "per_platform_hs_case_audits": platform_audit_paths,
            "output": str(ttk_output),
            "golden_required": False,
            "golden_status": "optional_non_blocking_at_execute",
            "golden_covered_cases": None,
            "golden_manifest": None,
            "adapter": "scripts.atc_to_ttk.convert_file",
            "csv_plugin": _csv_plugin_summary(csv_plugin_report),
            "ttk_content_generation_mode": conversion["content_generation_mode"],
            "ttk_content_generation_limitations": conversion["content_generation_limitations"],
            "ttk_materialization": (
                str(output_dir / "ttk_materialization_report.json")
                if materialization_report is not None else None
            ),
        }
        summary["artifact_hashes"] = {
            "selected_execution_file": _sha256(selected_source),
            "cases_json": _sha256(cases_json_path),
            "cases_csv": _sha256(ttk_output),
        }
        _atomic_write_json(ttk_output.parent / "generation_summary.json", summary)
        _atomic_write_json(
            ttk_output.parent / "ttk_conversion_audit.json", conversion,
        )
        _atomic_write_json(generation_status_path, {
            "state": "complete",
            "selected_platform": selected_platform,
            "selected_execution_file": str(selected_source),
            "cases_json": str(cases_json_path),
            "cases_csv": str(ttk_output),
            "csv_plugin_report": (
                str(output_dir / "csv_plugin_report.json")
                if csv_plugin_report is not None else None
            ),
            "artifact_hashes": summary["artifact_hashes"],
        })
        print(json.dumps(summary, ensure_ascii=False))
        return 0

    _log_ranksize_distribution(per_platform_paths, pinned_ws)

    summary = {
        "operator_name": generator.operator_name,
        "test_framework": "atk",
        "requested_per_platform": args.count,
        "platforms": per_platform_counts,
        "selected_platform": selected_platform,
        "platform_selection_reason": platform_selection_reason,
        "cases_json_path": str(cases_json_path),
        "selected_execution_file": str(selected_source),
        "per_platform_files": {
            k: str(v) for k, v in per_platform_paths.items()
        },
        "jsonl_checkpoint_files": {
            platform: str(path) for platform, path in checkpoint_paths.items()
        },
        "jsonl_checkpoint_status": "converted_and_removed",
        "total": sum(per_platform_counts.values()),
        "seed": args.seed,
        "generator_version": (
            "agent.generators.facade.TestCaseGenerator -> "
            "agent.generators.operator_handle_main.single_operator_handle"
        ),
        "id_format": "platform 内 0 基整数 (per-platform 0,1,2,...)",
    }
    if phases is not None:
        phases.finish("normal", cases=summary["total"])
    dim_axes_coverage = _dim_axes_coverage(
        cases_json_path, operator_name, dim_axes_scenes, args.dim_axes_config,
    )
    if dim_axes_coverage is not None:
        summary["dim_axes"] = dim_axes_coverage
    # ATK 覆盖规则闭环：--atk-coverage 启用时生成完自动跑 Validator（advisory），
    # GAP 摘要写入 generation_summary，报告落盘 cases 同目录 atk_coverage_report.json
    if _atk_coverage_active(args):
        summary["atk_standard"] = args.atk_standard
        summary["atk_case_types"] = list(atk_case_types)
        summary["atk_case_types_source"] = atk_case_types_source
        summary["atk_coverage"] = _run_atk_coverage_validation(
            cases_json_path, constraints_path, n=args.count)
        if isinstance(summary["atk_coverage"], dict):
            summary["atk_coverage"]["mode"] = getattr(args, "atk_coverage_mode", "strict")
            summary["atk_coverage"]["n_below_spec"] = bool(
                isinstance(args.count, int) and args.count < 200)
        # 特殊值（SPECIAL_VALUE）：--atk-coverage 下默认额外产出，不吃 --count；
        # 失败只记进 summary，不阻断正常用例这条主链路。
        if "special" not in atk_case_types:
            summary["special_value"] = {
                "status": "disabled",
                "reason": f"--atk-case-types 未包含 special（{atk_case_types_source}）",
            }
        else:
            try:
                summary["special_value"] = _run_special_value_generation(
                    constraints_path, output_dir, selected_platform, args.atk_standard,
                    phases=phases)
            except Exception as exc:  # noqa: BLE001 - 附加产物失败不拖垮正常用例
                if phases is not None:
                    phases.finish("special", state="error")
                logger.exception("special value generation failed")
                summary["special_value"] = {
                    "status": "error", "error": f"{type(exc).__name__}: {exc}"}
        # 异常值（INVALID）：--atk-coverage 下按类型开关额外产出；基准用本轮 cases.json。
        if "invalid" not in atk_case_types:
            summary["invalid"] = {
                "status": "disabled",
                "reason": f"--atk-case-types 未包含 invalid（{atk_case_types_source}）",
            }
        else:
            try:
                summary["invalid"] = _run_invalid_generation(
                    constraints_path, output_dir, selected_platform,
                    args.atk_standard, base_cases=cases_json_path, seed=args.seed,
                    phases=phases)
            except Exception as exc:  # noqa: BLE001 - 附加产物失败不拖垮正常用例
                if phases is not None:
                    phases.finish("invalid", state="error")
                logger.exception("invalid case generation failed")
                summary["invalid"] = {
                    "status": "error", "error": f"{type(exc).__name__}: {exc}"}
    summary["artifact_hashes"] = {
        "selected_execution_file": _sha256(selected_source),
        "cases_json": _sha256(cases_json_path),
    }
    _atomic_write_json(output_dir / "generation_summary.json", summary)

    elapsed = time.monotonic() - started
    logger.info(
        "done: %d cases across %d platforms in %.2fs -> %s",
        summary["total"],
        len(per_platform_paths),
        elapsed,
        output_dir,
    )
    for platform, path in per_platform_paths.items():
        logger.info(
            "  %s -> %s (%d cases)",
            platform,
            path,
            per_platform_counts[platform],
        )
    if iter_log_path is not None:
        logger.info("generation log: %s", iter_log_path)

    print(json.dumps(summary, ensure_ascii=False))
    return 0

def _atk_coverage_active(args) -> bool:
    """--atk-coverage 只对 test_framework=atk 生效；TTK/dim_axes/HS/csv-plugin 路径一律忽略（组合免疫）。"""
    return bool(getattr(args, "atk_coverage", False)) and getattr(args, "test_framework", "") == "atk"


# --atk-case-types：三类用例（正常 / 特殊 / 异常）的选择
ATK_CASE_TYPES: tuple[str, ...] = ("normal", "special", "invalid")
# 缺省值：商业标准三类都生成，生态标准不生成异常用例
ATK_CASE_TYPE_DEFAULTS: dict[str, tuple[str, ...]] = {
    "commercial": ("normal", "special", "invalid"),
    "ecosystem": ("normal", "special"),
}


def _resolve_atk_case_types(raw, standard: str, *, coverage_active: bool,
                            framework: str) -> tuple[tuple[str, ...], str]:
    """解析 ``--atk-case-types`` → ``(要生成的类型, 来源)``。

    * 显式给出：逗号分隔、整体替换、不做合并；未知值 / 重复值 / 空项一律 ``SystemExit``。
    * 缺省：按标准查表。
    * 只在 ``--atk-coverage`` 下有意义；未开 coverage 却传了 → 报错；TTK 链路忽略。
    """
    if framework != "atk":
        return ("normal",), "ignored"
    if not coverage_active:
        if raw:
            raise SystemExit(
                "--atk-case-types 仅在 --atk-coverage 下有意义（fail-closed）")
        return ("normal",), "legacy"
    if raw is None:
        return ATK_CASE_TYPE_DEFAULTS[standard], "default"
    parts = [part.strip().lower() for part in str(raw).split(",")]
    if any(not part for part in parts):
        raise SystemExit(
            f"--atk-case-types 含空项: {raw!r}（合法值 {','.join(ATK_CASE_TYPES)}）")
    unknown = sorted({part for part in parts if part not in ATK_CASE_TYPES})
    if unknown:
        raise SystemExit(
            f"--atk-case-types 含未知类型 {unknown}（合法值 {','.join(ATK_CASE_TYPES)}）")
    if len(set(parts)) != len(parts):
        raise SystemExit(f"--atk-case-types 有重复项: {raw!r}")
    return tuple(parts), "explicit"


def _run_special_only(args, constraints_path: Path, output_dir: Path, *,
                      case_types: tuple[str, ...], source: str,
                      phases: "_PhaseProgress | None" = None) -> int:
    """``--atk-case-types`` 不含 ``normal`` 时：按选择产出特殊值 / 异常值。"""
    output_dir.mkdir(parents=True, exist_ok=True)
    payload = json.loads(constraints_path.read_text(encoding="utf-8"))
    platform = args.platform or _scene_platform_preference(output_dir)
    if "special" not in case_types:
        special = {
            "status": "disabled",
            "reason": f"--atk-case-types 未包含 special（{source}）",
        }
    else:
        try:
            special = _run_special_value_generation(
                constraints_path, output_dir, platform, args.atk_standard, phases=phases)
        except Exception as exc:  # noqa: BLE001 - 如实记录，不产出半成品
            if phases is not None:
                phases.finish("special", state="error")
            logger.exception("special value generation failed")
            special = {"status": "error", "error": f"{type(exc).__name__}: {exc}"}
    if "invalid" not in case_types:
        invalid = {
            "status": "disabled",
            "reason": f"--atk-case-types 未包含 invalid（{source}）",
        }
    else:
        try:
            invalid = _run_invalid_generation(
                constraints_path, output_dir, platform, args.atk_standard,
                base_cases=None, seed=args.seed, phases=phases)
        except Exception as exc:  # noqa: BLE001
            if phases is not None:
                phases.finish("invalid", state="error")
            logger.exception("invalid case generation failed")
            invalid = {"status": "error", "error": f"{type(exc).__name__}: {exc}"}
    summary = {
        "operator": payload.get("operator_name"),
        "test_framework": args.test_framework,
        "atk_standard": args.atk_standard,
        "atk_case_types": list(case_types),
        "atk_case_types_source": source,
        "normal": {"status": "skipped", "reason": "--atk-case-types 未包含 normal"},
        "selected_platform": (special.get("platform") or invalid.get("platform")
                              or platform),
        "platform_selection_reason": "explicit_cli" if args.platform else "scene_or_product_support",
        "total": int(special.get("cases") or 0) + int(invalid.get("cases") or 0),
        "seed": args.seed,
        "special_value": special,
        "invalid": invalid,
    }
    _atomic_write_json(output_dir / "generation_summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False))
    return 0


def _run_special_value_generation(constraints_path: Path, output_dir: Path,
                                  platform: str | None, standard: str, *,
                                  phases: "_PhaseProgress | None" = None) -> dict[str, Any]:
    """产出 ``cases_special.json`` + ``special_value_plan.json`` 并跑独立校验器。

    走独立入口 ``scripts/generate_special_cases.py``（不改动正常用例生成链）；平台取
    本轮选中的执行平台，标准取 ``--atk-standard``；条数完全由规则 + 标准算出。
    """
    from scripts.generate_special_cases import generate as generate_special_cases
    from scripts.validate_atk_special_value import validate as validate_special_value
    from agent.generators.atk_coverage.special_value.report import render_markdown

    if phases is not None:
        phases.start("special")
    result, actual_platform = generate_special_cases(
        constraints_path, platform=platform, standard=standard,
        on_target=(phases.callback("special") if phases is not None else None))
    cases_path = output_dir / "cases_special.json"
    plan_path = coverage_path(output_dir, "special_value_plan.json")
    report_path = coverage_path(output_dir, "atk_special_value_report.json")
    report_md_path = coverage_path(output_dir, "atk_special_value_report.md")
    _atomic_write_json(cases_path, result.cases())
    _atomic_write_json(plan_path, result.plan_dict())
    report = validate_special_value(
        constraints_path, plan_path, cases_path,
        platform=actual_platform, standard=standard)
    _atomic_write_json(report_path, report)
    report_md_path.write_text(
        render_markdown(report, plan_path=plan_path, cases_path=cases_path,
                        constraints_path=constraints_path),
        encoding="utf-8")
    rules = report.get("rules") or []
    logger.info(
        "special value: %d cases (%s) -> %s; report ok=%s, rules=%s",
        len(result.cases()), result.counts(), cases_path, report.get("ok"),
        report.get("summary"),
    )
    if phases is not None:
        phases.finish("special", cases=len(result.cases()))
    return {
        "status": "ok" if not report.get("errors") else "report_errors",
        "platform": actual_platform,
        "standard": result.standard,
        "counts": result.counts(),
        "cases": len(result.cases()),
        "cases_file": str(cases_path),
        "plan_file": str(plan_path),
        "report_file": str(report_path),
        "report_md": str(report_md_path),
        "report_ok": report.get("ok"),
        "not_green": report.get("not_green"),
        "rule_summary": report.get("summary") or {},
        "gap_rules": [r.get("rule_id") for r in rules if r.get("status") == "GAP"],
        "gap_details": [
            line for r in rules if r.get("status") == "GAP"
            for line in (r.get("gap_detail") or [])
        ],
        "errors": report.get("errors"),
    }


def _run_invalid_generation(constraints_path: Path, output_dir: Path,
                            platform: str | None, standard: str, *,
                            base_cases: Path | None = None,
                            seed: int = 42,
                            phases: "_PhaseProgress | None" = None) -> dict[str, Any]:
    """产出 ``cases_invalid.json`` + ``invalid_plan.json`` 并跑独立校验器。"""
    from scripts.generate_invalid_cases import generate as generate_invalid
    from scripts.validate_atk_invalid import validate as validate_invalid
    from agent.generators.atk_coverage.invalid.report import render_markdown

    if phases is not None:
        phases.start("invalid")
    result, actual_platform = generate_invalid(
        constraints_path, platform=platform, standard=standard,
        base_cases=str(base_cases) if base_cases else None, seed=seed,
        on_target=(phases.callback("invalid") if phases is not None else None))
    # 显式执行链路（execute_cases --cases-scope explicit）会在用例同目录找
    # constraints.json 生成 executor；独立入口的输出目录可能还没有快照。
    snapshot = output_dir / "constraints.json"
    if not snapshot.exists() and Path(constraints_path).is_file():
        shutil.copyfile(constraints_path, snapshot)
    cases_path = output_dir / "cases_invalid.json"
    plan_path = coverage_path(output_dir, "invalid_plan.json")
    report_path = coverage_path(output_dir, "atk_invalid_report.json")
    report_md_path = coverage_path(output_dir, "atk_invalid_report.md")
    _atomic_write_json(cases_path, result.cases)
    _atomic_write_json(plan_path, result.plan_dict())
    report = validate_invalid(
        constraints_path, plan_path, cases_path,
        platform=actual_platform, standard=result.standard)
    _atomic_write_json(report_path, report)
    report_md_path.write_text(
        render_markdown(report, plan_path=plan_path, cases_path=cases_path,
                        constraints_path=constraints_path),
        encoding="utf-8")
    rules = report.get("rules") or []
    logger.info(
        "invalid: %d cases (%s) -> %s; report ok=%s, rules=%s",
        len(result.cases), result.counts(), cases_path,
        report.get("ok"), report.get("summary"),
    )
    if phases is not None:
        phases.finish("invalid", cases=len(result.cases))
    return {
        "status": "ok" if not report.get("errors") else "report_errors",
        "platform": actual_platform,
        "standard": result.standard,
        "spec_version": result.spec_version,
        "spec_sha256": result.spec_sha256,
        "counts": result.counts(),
        "cases": len(result.cases),
        "cases_file": str(cases_path),
        "plan_file": str(plan_path),
        "report_file": str(report_path),
        "report_md": str(report_md_path),
        "report_ok": report.get("ok"),
        "rule_summary": report.get("summary") or {},
        "gap_rules": [r.get("rule_id") for r in rules if r.get("status") == "GAP"],
        "gap_details": [
            line for r in rules if r.get("status") == "GAP"
            for line in (r.get("gap_detail") or [])
        ],
        "errors": report.get("errors"),
    }


def _run_atk_coverage_validation(
        cases_path: Path,
        constraints_path: Path | None,
        sys_executable: str | None = None,
        n: int | None = None,
) -> dict | None:
    """生成后自动跑 ATK 用例覆盖规则 Validator（advisory，不阻断生成）。

    仅 --atk-coverage 启用时调用；GAP 摘要返回给调用方写入 generation_summary
    的 atk_coverage 字段，报告落盘 cases.json 同目录的
    atk_coverage/generation/atk_coverage_report.json。校验失败时返回 {"error": ...}，
    不抛出（生成期 advisory；阻断由 GATE 门禁负责）。
    """
    try:
        import subprocess
        import sys as _sys

        report_path = coverage_path(
            cases_path.parent, "atk_coverage_report.json", GENERATION_SUBDIR)
        try:
            # 先删旧报告，避免校验器崩溃时读到上一轮
            report_path.unlink(missing_ok=True)
        except OSError:
            pass
        cmd = [
            sys_executable or _sys.executable,
            str(Path(__file__).resolve().parent / "validate_atk_coverage.py"),
            "--cases", str(cases_path),
            "--output", str(report_path),
        ]
        if constraints_path and Path(constraints_path).is_file():
            cmd += ["--constraints", str(constraints_path)]
        if isinstance(n, int) and n > 0:
            cmd += ["--n", str(n)]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=600,
                              encoding="utf-8", errors="replace")
        if report_path.is_file():
            with open(report_path, "r", encoding="utf-8") as f:
                report = json.load(f)
            summary = report.get("summary", {})
            return {
                "report_path": str(report_path),
                "summary": summary,
                "gap_rules": [
                    r.get("rule_id") for r in report.get("rules", [])
                    if r.get("status") == "GAP"
                ],
                "gap_details": [
                    line for r in report.get("rules", [])
                    if r.get("status") == "GAP"
                    for line in (r.get("gap_detail") or [])
                ],
                "validator_stdout_tail": (
                    (proc.stdout or "").strip().splitlines()[-8:]
                    if (proc.stdout or "").strip() else []
                ),
                "validator_exit": proc.returncode,
            }
        return {"error": f"validator exit={proc.returncode}, no report"}
    except Exception as exc:
        logger.warning("atk-coverage validation failed (advisory, skipped): %s", exc)
        return {"error": str(exc)}


def _record_generation_failure(argv: list[str], exc: BaseException) -> None:
    """Best-effort terminal status for a failed TTK generation attempt."""
    status_parser = argparse.ArgumentParser(add_help=False)
    status_parser.add_argument("--output")
    status_parser.add_argument("--test-framework", default="atk")
    try:
        status_args, _ = status_parser.parse_known_args(argv)
    except SystemExit:
        return
    if status_args.test_framework != "ttk" or not status_args.output:
        return

    status_path = Path(status_args.output).parent / "generation_status.json"
    try:
        if status_path.is_file():
            current = json.loads(status_path.read_text(encoding="utf-8"))
            if current.get("state") in {"complete", "failed"}:
                return
    except (OSError, json.JSONDecodeError):
        pass

    message = str(exc).strip() or type(exc).__name__
    try:
        _atomic_write_json(status_path, {
            "state": "failed",
            "error_type": type(exc).__name__,
            "message": message,
        })
    except OSError:
        logger.exception("failed to persist generation failure status: %s", status_path)

def _row_completion_targets(args) -> list[str] | None:
    """解析 --row-completion-target-columns。

    :param args: 命令行参数
    :return: 目标列列表；未指定时 None（由约束分支自动推导）
    """
    raw = getattr(args, "row_completion_target_columns", None)
    if not raw:
        return None
    return [item.strip() for item in str(raw).split(",") if item.strip()]

def main() -> int:
    _configure_utf8_stdio()
    try:
        return _main()
    except BaseException as exc:
        _record_generation_failure(sys.argv[1:], exc)
        raise

if __name__ == "__main__":
    raise SystemExit(main())
