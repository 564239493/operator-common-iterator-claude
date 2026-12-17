"""
PICT 真实工具集成 + PICT-compatible 生成器。

本模块是 PICT 的确定性工具集，仅使用 Python 标准库，Windows / Linux(WSL) 均可运行。

内容分层:
1. PICTGenerator          —— BaseGenerator 子类：实现 initialize/build/finalize，
                               优先调用真实 PICT，不可用/失败时回退 CoverageDrivenGenerator。
                               回退时通过日志详细记录不可执行的原因（环境诊断 / 失败分类）。
2. 命令与环境探测           —— resolve_pict_command / check_pict_environment：
                              确定 PICT 执行命令（Linux: `pict model /o:N`；Windows: `pict.exe model /o:N`，
                              并支持 Windows 下经 WSL 执行 `wsl.exe -d <distro> -- pict ...`），
                              PATH 上都没有时使用随项目自带的 third_party/pict/bin/<平台>-<架构>/，
                              自带那份跑不起来就当作不存在，退回 WSL/全盘搜索等原有兜底
                              （见 resolve_pict_command_with_fallback），
                              探测是否可执行，Windows 缺 32 位 VC++ 运行时(MSVCP140/VCRUNTIME140)时给出诊断。
3. PICT 输入转换工具        —— convert_domain_json_to_pict_model：
                             把 domain_data dict（parameters + constraints，无 cases）直接转换为
                              PICT 可接受的 model txt，保证输出内容绝对合法：
                             空值域列 / 非标量取值被剔除；约束经 AST 尽力翻译为 PICT 语法，
                             无法翻译的约束原地剔除并记录 warning。
4. PICT 执行方法           —— execute_pict：
                              失败分类（pict_not_found / launch_failure / timeout /
                              constraint_parse_error / model_syntax_error / no_output / over_constrained），
                              每轮日志留痕；遇到非法约束导致执行失败时，多轮剔除被 PICT 点名的约束直到执行成功；
                              结果以 {base}_raw.tsv + {base}_cases.json + {base}_report.json 保存。
"""

from __future__ import annotations

import ast
import json
import math
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import asdict, dataclass, field
from itertools import product as _product
from typing import Any, Dict, List, Optional, Tuple, Union, Set

from agent.generators.operator_param_combine.combination_result_generator.constraint.exceptions import \
    CAUSE_LABELS
from agent.generators.operator_param_combine.combination_result_generator.constraint.interfaces import \
    ConstraintProtocol
from agent.generators.operator_param_combine.combination_result_generator.constraint import ConstraintEvaluator
from agent.generators.operator_param_combine.combination_result_generator.coverage import PairUniverse, CoverageTracker
from agent.generators.operator_param_combine.combination_result_generator.coverage.pair_builder import PairBuilder
from agent.generators.operator_param_combine.combination_result_generator.coverage.parameter import Factor
from agent.generators.operator_param_combine.combination_result_generator.coverage.value import FactorValue
from agent.generators.operator_param_combine.combination_result_generator.generator import BaseGenerator
from agent.generators.operator_param_combine.combination_result_generator.generator.candidate_generator import \
    CandidateGenerator
from agent.generators.operator_param_combine.combination_result_generator.generator.coverage_driven_generator import \
    CoverageDrivenGenerator
from agent.generators.operator_param_combine.combination_result_generator.generator.generator_options import \
    GeneratorOptions
from agent.generators.operator_param_combine.combination_result_generator.generator.model import GenerationResult, \
    TestSuite, TestCase, TestValue
from agent.generators.common_utils.expression_analysis import ExpressionPreprocessor
from agent.generators.common_utils.logger_util import LazyLogger
from agent.generators.common_utils.timing import track

logger = LazyLogger()


# 非标量值的 PICT token 编解码。
# 背景：domain 数据的 range_value 可能含 None / list 等非标量值（如
# alltoAllAxesOptional.range_value = [None, [-2,-1]]），PICT 值列表只能承载
# _SAFE_VALUE_TOKEN 匹配的标量字符串。这里将非标量值编码为确定性 token，
# 行解析后经 PictModel.token_map 反解还原，使该类参数不再被整列剔除。
PICT_NONE_TOKEN = "__none__"
PICT_LIST_TOKEN_PREFIX = "__L_"
PICT_LIST_TOKEN_SUFFIX = "__"
# 保守前缀黑名单：值域中真实出现 __ 前缀字符串时退化为计数 token，防止撞名
PICT_TOKEN_COLLISION_FALLBACK_TEMPLATE = "__v{ordinal}__"
_CROSS_EQ_SHARED_LEFT_MAX_LINES = 24
_GUARD_COMBO_MAX = 24  # 守卫钉值笛卡尔积组合数上限，超限回退「跳过该析取项」（对齐 _CROSS_EQ_SHARED_LEFT_MAX_LINES）


class PICTGenerator(BaseGenerator):
    """PICT-compatible 生成器（基于 BaseGenerator 生命周期的真实 PICT 集成）。

    build() 优先调用真实 PICT（外部工具，见 execute_pict）生成 pairwise 用例；
    当真实 PICT 不可用（功能点1：环境探测失败，区分 Windows/Linux/WSL）、
    或执行失败（功能点4：有限次修复仍失败）时，
    自动回退到进程内 CoverageDrivenGenerator（功能点2），保证结果确定可用，
    并在日志中详细记录回退原因。

    真实 PICT 的输入来自 domain_data dict（功能点3，见 convert_domain_json_to_pict_model），
    若未提供则退回从 coverage 宇宙重建模型（兼容旧调用方）。
    operator_name 仅用于日志留痕，可选。

    生命周期：generate() -> initialize() -> build() -> finalize()。
    真实 PICT 路径的执行报告保存在 `pict_report`（PictRunReport）。
    """

    def __init__(
            self,
            universe: PairUniverse,
            coverage_tracker: CoverageTracker,
            constraint: Optional[ConstraintProtocol],
            config: GeneratorOptions,
            candidate_generator: CandidateGenerator,
            pair_builder: PairBuilder,
            *,
            operator_name: str = "",
            candidate_pool_size: int = 100,
            pict_exe: Optional[str] = None,
            wsl_distro: Optional[str] = None,
            pict_timeout: int = 60,
            pict_max_rounds: int = 20,
            use_real_pict: Optional[bool] = None,
            result_output_path: Optional[str] = None,
            domain_data: Optional[Dict[str, Any]] = None,
            filter_by_constraint: bool = True,
            model_output_dir: Optional[str] = None,
    ) -> None:
        super().__init__(universe, coverage_tracker, constraint, config)

        self._candidate_generator = candidate_generator
        self._pair_builder = pair_builder
        self._candidate_pool_size = candidate_pool_size
        self._pict_exe = pict_exe
        self._wsl_distro = wsl_distro
        self._pict_timeout = pict_timeout
        self._pict_max_rounds = pict_max_rounds
        # None=auto（约束为空且 PICT 可用时启用）；True=强制；False=禁用
        self._use_real_pict = use_real_pict
        self._result_output_path = result_output_path
        self._domain_data = domain_data
        self._operator_name = operator_name
        self._filter_by_constraint = filter_by_constraint
        self._model_output_dir = model_output_dir
        self._inner = CoverageDrivenGenerator(
            universe=universe,
            coverage_tracker=coverage_tracker,
            constraint=constraint,
            config=config,
            candidate_generator=candidate_generator,
            pair_builder=pair_builder,
            candidate_pool_size=candidate_pool_size,
            parameters=(domain_data or {}).get("parameters") if isinstance(domain_data, dict) else None,
            constraint_expressions=(domain_data or {}).get("constraints") if isinstance(domain_data, dict) else None,
        )
        self._pict_report: Optional[PictRunReport] = None
        self._pict_model: Optional[PictModel] = None
        self._pict_col_map: Dict[str, Tuple[str, str]] = {}
        self._pict_used = False
        # 组合期无法保证的约束（表达式 -> 原因），以及引擎选择的依据
        self._unenforced_origins: Dict[str, str] = {}
        self._engine_decision: Dict[str, Any] = {}

    def initialize(self) -> None:
        """初始化：重置内部回退生成器状态与 PICT 记录。"""
        self._inner.initialize()
        self._pict_report = None
        self._pict_model = None
        self._pict_col_map = {}
        self._pict_used = False
        self._unenforced_origins = {}
        self._engine_decision = {}

    @track("PICTGenerator.build")
    def build(self) -> GenerationResult:
        """生成用例：优先真实 PICT，失败/不可用时回退进程内生成器。"""
        start_time = time.time()
        use_real = self._use_real_pict
        if use_real is None:
            use_real = True
        if use_real:
            result = self._build_with_real_pict(start_time)
            if result is not None:
                return result
            logger.info("PICTGenerator fell back to in-process generator")
        result = self._inner.build()
        # 回退结果同样要带出「组合期哪些约束没保证」「为什么回退」，
        # 否则产物只能看到 engine=in_process_fallback，看不出原因。
        result.combination_unenforced = tuple(sorted(self._unenforced_origins.items()))
        result.engine_decision = dict(self._engine_decision or {
            "engine": "in_process_fallback",
            "reason": "pict_disabled",
        })
        return result

    def finalize(self) -> None:
        """清理。"""
        self._inner.finalize()

    @track("PICTGenerator._build_with_real_pict")
    def _build_with_real_pict(self, start_time: float) -> Optional[GenerationResult]:
        """用真实 PICT 生成；返回 None 表示不可用/失败，应回退。

        功能点1：先探测环境（区分 Windows 原生 / WSL / Linux）。
        功能点2：不可用或执行失败时，详细记录原因并返回 None 触发回退。
        """
        # 功能点1：环境探测
        env = check_pict_environment(
            pict_exe=self._pict_exe,
            wsl_distro=self._wsl_distro,
            timeout=self._pict_timeout,
        )
        if not env.available:
            logger.warning(
                "operator=%s real PICT unavailable (category=%s, platform=%s); falling back to in-process generator. "
                "diagnostics=%s suggestions=%s",
                self._operator_name, env.failure_category, env.platform, env.diagnostics, env.suggestions,
            )
            self._engine_decision = {
                "engine": "in_process_fallback",
                "reason": "pict_unavailable",
                "signals": {"category": env.failure_category, "platform": env.platform},
            }
            return None

        # 功能点3：构建 PICT 模型（domain_data.json -> model.txt）
        model = self._build_pict_model()
        if model is None:
            return None
        self._pict_model = model
        self._pict_col_map = model.col_map
        self.save_pict_model()

        output_dir = self._result_output_path or os.path.join(tempfile.gettempdir(), "pict_generator_runs")

        # 功能点4：执行（失败分类 + 有限次剔除非法约束）
        report = execute_pict(
            self._operator_name or "",
            model,
            output_dir,
            strength=self._config.strength,
            seed=self._config.random_seed,
            timeout=self._pict_timeout,
            max_rounds=self._pict_max_rounds,
            pict_exe=self._pict_exe,
            wsl_distro=self._wsl_distro,
            write_artifacts=bool(self._result_output_path),
        )
        self._pict_report = report
        if report.success and report.removed_constraints:
            logger.warning(
                "operator=%s real PICT converged only after removing %d constraint(s): %s; "
                "relying on secondary constraint filter",
                self._operator_name, len(report.removed_constraints), report.removed_constraints,
            )
        if not report.success:
            logger.warning(
                "operator=%s real PICT failed (category=%s); falling back to in-process generator. "
                "rounds=%d removed_constraints=%s",
                self._operator_name, report.failure_category, len(report.rounds), report.removed_constraints,
            )
            self._engine_decision = {
                "engine": "in_process_fallback",
                "reason": "pict_{}".format(report.failure_category or "failed"),
                "signals": {"rounds": len(report.rounds),
                            "removed_lines": len(report.removed_constraints or ())},
            }
            return None

        cases, headers = _parse_tsv(report.success_stdout or "")
        if not cases:
            logger.warning("operator=%s real PICT returned no rows, fall back to in-process generator",
                           self._operator_name)
            self._engine_decision = {"engine": "in_process_fallback", "reason": "pict_no_rows"}
            return None

        # 约束集一致性：后过滤只判「模型承诺过的约束」。
        # 两类不判：被 PICT 松弛的（含部分松弛，见 collect_unenforced_origins 注释）与
        # 翻译期丢弃的（PICT 根本无法表达）。它们由 Z3 侧保证：
        # correct_case -> correct_operator_param -> solve_z3_constraints 拿全量约束求解，失败即丢弃 case。
        # 必须在 _pict_rows_to_suite 之前设置——全灭早退路径也需要生效。
        removed_lines = set(report.removed_constraints or [])
        self._unenforced_origins = collect_unenforced_origins(self._pict_model, removed_lines)
        # 无条件覆盖：旧写法只在「本次有松弛」时才赋值，于是上一次运行留下的跳过集合会残留
        # （initialize 也不重置它），导致本次本应判定的约束被静默豁免。
        self._removed_constraint_origins = set(self._unenforced_origins)
        if self._unenforced_origins:
            relaxed = sorted(e for e, r in self._unenforced_origins.items() if r == "relaxed")
            dropped = sorted(e for e, r in self._unenforced_origins.items()
                             if r == "translation_dropped")
            unsolvable = sorted(e for e, r in self._unenforced_origins.items()
                                if r == "pict_unsolvable")
            logger.warning(
                "operator=%s post-filter will NOT judge %d constraint(s) the PICT model never "
                "committed (relaxed=%d, translation_dropped=%d, pict_unsolvable=%d); "
                "all of them are enforced by Z3 instead (enforced_by=z3). "
                "relaxed=%s dropped=%s unsolvable=%s",
                self._operator_name, len(self._unenforced_origins), len(relaxed), len(dropped),
                len(unsolvable), relaxed, [e[:80] for e in dropped],
                [e[:80] for e in unsolvable])

        self._pict_used = True
        suite = self._pict_rows_to_suite(cases)
        if suite.size() == 0:
            logger.warning("operator=%s PICT rows all filtered by committed constraints; "
                           "fall back to in-process generator (unenforced=%d)",
                           self._operator_name, len(self._unenforced_origins))
            self._engine_decision = {
                "engine": "in_process_fallback",
                "reason": "committed_constraints_violated",
                "signals": {"post_filter_in": len(cases),
                            "unenforced": len(self._unenforced_origins)},
            }
            return None
        return GenerationResult(
            suite=suite,
            coverage_rate=self._coverage_tracker.coverage_rate(),
            iterations=len(suite.cases),
            elapsed_time=time.time() - start_time,
            engine="real_pict",
            combination_unenforced=tuple(sorted(self._unenforced_origins.items())),
            engine_decision={
                "engine": "real_pict",
                "reason": "pict_converged",
                "signals": {"post_filter_in": len(cases),
                            "post_filter_kept": suite.size(),
                            "unenforced": len(self._unenforced_origins)},
            },
        )

    @track("PictGenerator._build_pict_model")
    def _build_pict_model(self) -> Optional[PictModel]:
        """构建 PICT 模型。

        优先使用 domain_data dict（功能点3）；未提供时从 coverage 宇宙重建（兼容旧调用方）。
        """
        if self._domain_data:
            model = convert_domain_json_to_pict_model(
                self._operator_name or "",
                self._domain_data,
            )
            if not model.columns or len(model.columns) < 2:
                logger.warning("operator=%s PICT model needs >=2 columns, got %d",
                               self._operator_name, len(model.columns))
                return None
            return model
        return self._build_model_from_universe()

    @track("PictGenerator._build_model_from_universe")
    def _build_model_from_universe(self) -> Optional[PictModel]:
        """从 coverage 宇宙重建 PICT 模型（列名 {param}_{attr}），无约束。

        若可用列少于 2 列（PICT 无法做 pairwise）或宇宙为空则返回 None。
        """
        parameters: Dict[str, List[Any]] = {}
        col_map: Dict[str, Tuple[str, str]] = {}
        for pair in self._universe.get_pairs():
            for fv in (pair.left, pair.right):
                factor = fv.factor
                col = "{}_{}".format(factor.parameter, factor.attribute)
                col_map[col] = (factor.parameter, factor.attribute)
                seen = parameters.setdefault(col, [])
                if _is_scalar(fv.value) and not any(repr(v) == repr(fv.value) for v in seen):
                    seen.append(fv.value)
        cols = [c for c, vals in parameters.items() if vals]
        if len(cols) < 2:
            logger.warning("PICT model needs >=2 columns, got %d", len(cols))
            return None
        parameters = {c: parameters[c] for c in cols}
        col_map = {c: col_map[c] for c in cols}
        model_text = _build_model_text(parameters, [])
        return PictModel(
            model_text=model_text,
            columns=cols,
            parameters=parameters,
            col_map=col_map,
        )

    def save_pict_model(self) -> Optional[str]:
        """把 PICT 输入模型落盘为 {operator_name}_pict_model.txt。

        用途：PICT 模型是"约束翻译是否成功"的第一手证据（含被剔除约束的
        影响），落盘后可直接用 `pict {model.txt} /o:2` 手工复跑求解，
        便于排查"翻译缺口导致组合大量被二次过滤杀伤"类问题（对应根因
        分析 docs/aclnnConvolution组合数据bias全False根因分析报告.md）。

        落盘条件：model_output_dir 已配置且 self._pict_model 已构建。
        落盘失败不影响主流程（warning 留痕后返回 None）。

        Returns:
            成功时返回落盘文件绝对路径；未配置目录 / 模型未构建 / 写入
            失败时返回 None。
        """
        if not self._model_output_dir or self._pict_model is None:
            return None
        operator_name = self._operator_name or "operator"
        try:
            os.makedirs(self._model_output_dir, exist_ok=True)
            model_path = os.path.abspath(os.path.join(
                self._model_output_dir, "{}_pict_model.txt".format(operator_name)))
            with open(model_path, "w", encoding="utf-8") as f:
                f.write(self._pict_model.model_text)
            dropped_count = len(self._pict_model.dropped_constraints)
            logger.info(
                "operator=%s PICT input model saved: %s (constraints=%d dropped=%d)",
                operator_name, model_path, len(self._pict_model.pict_constraints), dropped_count)
            return model_path
        except (OSError, TypeError) as exc:
            # 落盘属旁路留痕，失败不阻断生成主流程
            logger.warning("operator=%s failed to save PICT model to %s: %s",
                           operator_name, self._model_output_dir, exc)
            return None

    def build_constraint_eval_context(self, row_values):
        """构造黑盒约束求值上下文。

        约束语言语义：x is None ⇔ Not(x.is_present)（与 Z3 侧
        expression_preprocess_utils 的定义对齐）。但求值器的 x 绑定的是
        {属性: 值} 字典，`字典 is None` 恒为 False —— 若不映射，
        “取值为空”的行会被 (x is None) or (...) 类约束误杀。

        规则：参数“取值为 None（传入空）”或“is_present=False（缺席）”时，
        在求值上下文中映射为 None：
          - x is None → True（正确短路）
          - 引用 x.<属性> 的子表达式 → 抛 VariableBindingError → 该条约束
            整体放弃（见 engine.CombinedConstraint.skipped_exprs）

        已知偏差（别按“已对齐 Z3”理解）：Z3 侧 remove_missing_param_exprs 是在
        子表达式级替换为 True 并做 And/Or 化简，粒度是“子式”；这里异常分支的
        粒度是“整条约束”——引用缺席参数的那条约束在本行完全不生效，包括同一
        表达式里本可正常判定的其他子条件。差距体现在 skipped_exprs 的计数上。
        其余参数保持属性字典原样。字符串 "None"（DataProfile 名）不是
        None，走原样分支。
        """
        constraint_eval_context = {}
        for param_name, attribute_dict in row_values.items():
            if not isinstance(attribute_dict, dict):
                constraint_eval_context[param_name] = attribute_dict
                continue
            if attribute_dict.get("is_present") is False or attribute_dict.get("range_value") is None:
                constraint_eval_context[param_name] = None
            else:
                constraint_eval_context[param_name] = attribute_dict
        return constraint_eval_context

    @track("PictGenerator._pict_rows_to_suite")
    def _pict_rows_to_suite(self, cases: List[Dict[str, Any]]) -> TestSuite:
        """把 PICT 行转成 TestSuite，并同步更新覆盖率。

        携带约束时对每行做黑盒 evaluate 过滤（部分约束无法翻译为 PICT 文本，
        因此 PICT 先生成候选，再由约束二次过滤）。
        """
        suite = TestSuite()
        dropped = 0
        for row in cases:
            test_case = TestCase()
            factor_values = []
            for pict_column_name, row_value in row.items():
                column_to_param_attr = self._pict_col_map.get(pict_column_name)
                if column_to_param_attr is None:
                    continue
                param_name, attribute_name = column_to_param_attr
                # token 反解：__none__ → None，__L_-2_-1__ → [-2,-1]；
                # 非 token 列不受影响（token_map 为空 dict 时此处为纯透传）
                if self._pict_model is not None:
                    column_tokens = self._pict_model.token_map.get(pict_column_name)
                    if column_tokens and isinstance(row_value, str) and row_value in column_tokens:
                        row_value = column_tokens[row_value]
                test_case.add_value(TestValue(parameter=param_name, attribute=attribute_name, value=row_value))
                factor_values.append(FactorValue(Factor(param_name, attribute_name), row_value))
            if not factor_values:
                continue
            if self._filter_by_constraint and self._constraint is not None:
                # M7：PICT 松弛过的原始约束不参与本行过滤
                # （_removed_constraint_origins 由 _build_with_real_pict 依据
                # report.removed_constraints 反查填充；未松弛时为空集 = 全量过滤）
                origins = getattr(self, "_removed_constraint_origins", None) or set()
                try:
                    constraint_eval_context = self.build_constraint_eval_context(test_case.values)
                    ok = self._constraint.evaluate(constraint_eval_context, skip_expressions=origins)
                except TypeError:
                    # 旧签名兼容：evaluate 不支持 skip_expressions 时退回全量
                    constraint_eval_context = self.build_constraint_eval_context(test_case.values)
                    ok = self._constraint.evaluate(constraint_eval_context)
                except Exception as exc:
                    # 与 engine 内部的“单条约束求值异常→放行”不同：这里是构造上下文
                    # 整体失败，无从判断该行是否合法，因此按拒绝处理，措辞需点明差别
                    logger.warning(f"Row REJECTED because the evaluation context could not be built: {exc}")
                    ok = False
                if not ok:
                    dropped += 1
                    continue
            suite.add(test_case)
            pairs = self._pair_builder.build(factor_values)
            self._coverage_tracker.update(pairs)
        if dropped:
            logger.info(f"PICT rows filtered by constraint: kept={suite.size()} dropped={dropped}")
            failed = getattr(self._constraint, "failed_exprs", None)
            if failed:
                # 只有“约束不满足”才叫 violated；求值异常导致的放弃不计入此处
                logger.debug(f"PICT post-filter rejected rows; violated expression(s): {sorted(failed)}")
        self._log_skipped_constraints(suite.size(), dropped)
        return suite

    def _log_skipped_constraints(self, suite_size: int, dropped: int) -> None:
        """汇总本批次因求值异常而“未生效”的约束。

        dropped 为 0 并不代表所有约束都通过：被跳过的约束根本没参与筛选，
        必须显式报出来，否则会被误读成“约束全部满足、二次过滤正常工作”。

        :param suite_size: 过滤后保留的行数
        :param dropped: 因约束不满足而被拒绝的行数
        """
        skipped = getattr(self._constraint, "skipped_exprs", None) or {}
        if not skipped:
            return
        logger.warning(self._format_skipped_block(skipped, suite_size, dropped))

    def _format_skipped_block(self, skipped: Dict[str, Dict[str, Any]], suite_size: int, dropped: int) -> str:
        """把 skipped_exprs 渲染成带缩进的多行文本块。

        单行拼接十几组原因会产生数千字符的长行，终端与 grep 都无法阅读；
        这里按“根因 → 参数属性 → 表达式”三层展开：同一根因只在组头说明一次，
        其下每个 (参数, 属性) 一行，再逐行列出命中次数与表达式原文。

        :param skipped: CombinedConstraint.skipped_exprs
        :param suite_size: 过滤后保留的行数
        :param dropped: 因约束不满足而被拒绝的行数
        :return: 可直接交给 logger 的多行文本
        """
        # 本批候选行总数：每条约束理论上要评估 candidates 次，据此判断失效范围
        candidates = suite_size + dropped
        groups = self._group_skipped(skipped)

        lines = [
            f"PICT post-filter: kept={suite_size} dropped={dropped} | "
            f"{len(skipped)} constraint(s) NEVER took effect",
            "  effect: evaluation raised -> constraint abandoned -> rows were NOT filtered by it",
        ]
        for (code, cause), subjects in sorted(groups.items()):
            lines.append("")
            lines.append(f"  [{code}] {CAUSE_LABELS.get(cause, cause or 'unresolved')}")
            for subject in sorted(subjects):
                group = subjects[subject]
                items = group["items"]
                # 单表达式时下行已带计数，组头不再重复，避免整块堆满同一个数字
                header = f"{len(items)} expr"
                if len(items) > 1:
                    header += f", skipped {group['hits']}x"
                lines.append(f"    {subject} -> {header}")
                for expr, count in sorted(items, key=lambda item: -item[1]):
                    lines.append(f"        {self._skip_row_label(count, candidates)}  {expr}")
        return "\n".join(lines)

    @staticmethod
    def _group_skipped(
        skipped: Dict[str, Dict[str, Any]],
    ) -> Dict[Tuple[str, str], Dict[str, Dict[str, Any]]]:
        """把 skipped_exprs 按 (错误码, 根因) → 主体 归并。

        同一表达式在每行都会命中一次，直接逐条打印会产生数百行重复；
        归并后同根因只保留一个标题、同 (参数, 属性) 只保留一行。

        :param skipped: CombinedConstraint.skipped_exprs
        :return: {(code, cause): {subject: {"hits": int, "items": [(expr, count)]}}}
        """
        groups: Dict[Tuple[str, str], Dict[str, Dict[str, Any]]] = {}
        for expr, info in skipped.items():
            param, attr = info.get("param"), info.get("attr")
            if param or attr:
                subject = f"param '{param}'" if param else "unbound name"
                if attr:
                    subject += f" attr '{attr}'"
            else:
                # 非绑定类异常没有结构化字段，退回原始消息当分组标题
                subject = info.get("reason") or "unknown error"
            key = (info.get("code") or "unknown", info.get("cause") or "")
            group = groups.setdefault(key, {}).setdefault(subject, {"hits": 0, "items": []})
            group["hits"] += info.get("count", 1)
            group["items"].append((expr, info.get("count", 1)))
        return groups

    @staticmethod
    def _skip_row_label(count: int, candidates: int) -> str:
        """渲染单条表达式的跳过次数及其占候选行的比例。

        只写 `x313` 会被误读成“第 313 条”或“条件成立 313 次”；
        写成 `skipped 313x of 313 rows (100%)` 才能直接看出该约束在这批
        候选行上完全失效，无需再回查日志实现。

        :param count: 该表达式因求值异常被跳过的次数
        :param candidates: 本批候选行总数（kept + dropped）
        :return: 形如 `skipped 313x of 313 rows (100%)` 的标签
        """
        if candidates <= 0:
            return f"skipped {count}x"
        pct = min(100, int(round(100.0 * count / candidates)))
        # 跳过 1 次却显示 0% 会让人以为从未发生，非零占比一律保底为 <1%
        share = "<1%" if count > 0 and pct == 0 else f"{pct}%"
        overflow = ">=" if count > candidates else ""
        return f"skipped {count}x of {candidates} rows ({overflow}{share})"

    @property
    def algorithm_name(self) -> str:
        return "PICT-compatible"

    @property
    def pict_used(self) -> bool:
        """本次 generate() 是否真的走了真实 PICT。"""
        return self._pict_used

    @property
    def pict_report(self) -> Optional[PictRunReport]:
        """最近一次真实 PICT 运行报告（未运行时为 None）。"""
        return self._pict_report


# --------------------------------------------------------------------------- #
# 数据类
# --------------------------------------------------------------------------- #

class PictFailureCategory:
    """PICT 执行失败分类（字符串常量，便于 JSON 序列化）。"""

    SUCCESS = "success"
    PICT_NOT_FOUND = "pict_not_found"
    LAUNCH_FAILURE = "launch_failure"
    TIMEOUT = "timeout"
    CONSTRAINT_PARSE_ERROR = "constraint_parse_error"
    MODEL_SYNTAX_ERROR = "model_syntax_error"
    OVER_CONSTRAINED = "over_constrained"
    NO_OUTPUT = "no_output"


@dataclass
class PictCommand:
    """解析得到的 PICT 命令。"""

    cmd_list: List[str]
    executable: str
    platform: str
    via_wsl: bool = False
    wsl_distro: Optional[str] = None
    # 来源标记：命中项目自带的 third_party/pict/bin/<平台>-<架构>/ 时为 True。
    # 这类命令要先过探针才可信，见 resolve_pict_command_with_fallback()。
    is_bundled: bool = False


@dataclass
class PictModel:
    """PICT 输入模型。"""

    model_text: str
    columns: List[str]
    parameters: Dict[str, List[Any]]
    col_map: Dict[str, Tuple[str, str]] = field(default_factory=dict)
    constraints: List[str] = field(default_factory=list)
    pict_constraints: List[str] = field(default_factory=list)
    dropped_constraints: List[str] = field(default_factory=list)
    # 翻译得出来但 PICT 搜索命中不了的稀疏大析取（不进模型，交 Z3 保证）
    unsolvable_constraints: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    operator_name: str = ""
    # 非标量值 token 映射：{列名: {token: 原值}}，行解析后反解还原。
    # 默认空 dict：无 token 时行为与历史版本完全一致（回滚安全）。
    token_map: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    constraint_map: Dict[str, List[str]] = field(default_factory=dict)
    # 不改写算术时的约束行；PICT 第一次超时会换成它们重试
    lines_without_arithmetic: List[str] = field(default_factory=list)


@dataclass
class PictEnvironmentReport:
    """环境探测报告。"""

    available: bool
    command: Optional[str]
    platform: str
    failure_category: str
    diagnostics: List[str] = field(default_factory=list)
    suggestions: List[str] = field(default_factory=list)
    probe_stdout: str = ""
    probe_stderr: str = ""


@dataclass
class PictRoundResult:
    """单轮执行记录。"""

    round_index: int
    constraints_in_use: int
    failure_category: str
    returncode: Optional[int]
    stderr: str
    stdout: str
    removed_constraint: Optional[str] = None


@dataclass
class PictRunReport:
    """一次 execute_pict 的运行报告。"""

    success: bool
    failure_category: str
    rounds: List[PictRoundResult] = field(default_factory=list)
    removed_constraints: List[str] = field(default_factory=list)
    case_count: int = 0
    elapsed_time: float = 0.0
    model_path: str = ""
    raw_output_path: str = ""
    cases_output_path: str = ""
    report_output_path: str = ""
    success_stdout: str = ""


# --------------------------------------------------------------------------- #
# 失败分类 / 命令解析 / 环境探测
# --------------------------------------------------------------------------- #

# Windows 加载器失败退出码（32 位 VC++ 运行时缺失等）
_WIN_LAUNCH_FAILURE_CODES = {
    0xC0000135,  # STATUS_DLL_NOT_FOUND
    0xC0000142,  # STATUS_DLL_INIT_FAILED
    0xC000007B,  # STATUS_INVALID_IMAGE_FORMAT
    0xC0000139,  # STATUS_ENTRYPOINT_NOT_FOUND
}


def _norm_exit_code(rc: Optional[int]) -> Optional[int]:
    """把可能带符号的退出码归一化为无符号 32 位值。"""
    if rc is None:
        return None
    return rc & 0xFFFFFFFF


def _clean_output(text: str) -> str:
    """清理 wsl.exe 横幅等夹杂的 NUL 字符，保留 PICT 自身输出。"""
    return (text or "").replace("\x00", "")


def _looks_like_model_error(combined: str) -> bool:
    hints = (
        "Parameter", "should have at least one value", "Set of values",
        "at least one value defined", "Unknown", "duplicate", "Input Error: Parameter",
        "Incorrect numeric value",
    )
    return any(h.lower() in combined.lower() for h in hints)


def _looks_like_constraint_error(combined: str) -> bool:
    hints = (
        "constraint", "Missing or incorrect relation", "Misplaced THEN",
        "Missing opening bracket", "Incorrect numeric value", "Input Error: IF",
        "unknown parameter", "Input Error:",
    )
    return any(h.lower() in combined.lower() for h in hints)


def _classify_failure(rc: Optional[int], combined: str, cmd: PictCommand) -> str:
    combined = _clean_output(combined)
    if rc == 0:
        return PictFailureCategory.SUCCESS if combined.strip() else PictFailureCategory.NO_OUTPUT
    code = _norm_exit_code(rc)
    if not cmd.via_wsl and cmd.platform == "win32" and code in _WIN_LAUNCH_FAILURE_CODES:
        return PictFailureCategory.LAUNCH_FAILURE
    if "Too restrictive constraints" in combined or "All values of parameter" in combined:
        return PictFailureCategory.OVER_CONSTRAINED
    if _looks_like_model_error(combined):
        return PictFailureCategory.MODEL_SYNTAX_ERROR
    if _looks_like_constraint_error(combined):
        return PictFailureCategory.CONSTRAINT_PARSE_ERROR
    return PictFailureCategory.MODEL_SYNTAX_ERROR


def _to_wsl_path(path: str) -> str:
    """把 Windows 路径（D:\\a\\b）转换为 WSL 路径（/mnt/d/a/b）。"""
    norm = os.path.abspath(path).replace("\\", "/")
    m = re.match(r"^([A-Za-z]):(.*)$", norm)
    if m:
        return "/mnt/{}{}".format(m.group(1).lower(), m.group(2))
    return norm


def _find_windows_pict_candidates(max_results: int = 8, max_depth: int = 4) -> List[str]:
    """在常见位置浅层搜索 pict.exe（Windows 未安装到 PATH 时的兜底）。"""
    roots = []
    home = os.path.expanduser("~")
    roots.append(home)
    for letter in range(ord('C'), ord('Z') + 1):
        drive = "{}:\\".format(chr(letter))
        if os.path.exists(drive):
            roots.append(drive)
    found: List[str] = []
    seen = set()
    _SKIP = {
        "windows", "program files", "program files (x86)", "programdata",
        "$recycle.bin", "system volume information", "node_modules", ".git",
        "__pycache__", "msocache",
    }
    for root in roots:
        if len(found) >= max_results:
            break
        for dirpath, dirnames, filenames in os.walk(root):
            depth = dirpath[len(root):].count(os.sep)
            if depth > max_depth:
                dirnames[:] = []
                continue
            keep = [d for d in dirnames if d.lower() not in _SKIP]
            dirnames[:] = keep
            for fn in filenames:
                if fn.lower() == "pict.exe":
                    p = os.path.join(dirpath, fn)
                    if p not in seen:
                        seen.add(p)
                        found.append(p)
                    if len(found) >= max_results:
                        break
            if len(found) >= max_results:
                break
    return found


def _detect_wsl_distro() -> Optional[str]:
    """探测本机默认 WSL 发行版名称。"""
    try:
        r = subprocess.run(["wsl.exe", "-l", "-q"], capture_output=True, text=True,
                           timeout=15, encoding="utf-8", errors="replace")
        text = (r.stdout or "").replace("\x00", "")
        for line in text.splitlines():
            line = line.strip()
            if line and not line.lower().startswith(("microsoft", "windows", "docker", "---")):
                return line
    except Exception:
        pass
    return None


def _wsl_has_pict(distro: str) -> bool:
    try:
        r = subprocess.run(
            ["wsl.exe", "-d", distro, "--", "bash", "-lc", "command -v pict"],
            capture_output=True, text=True, timeout=30,
            encoding="utf-8", errors="replace",
        )
        return r.returncode == 0 and "pict" in (r.stdout or "")
    except Exception:
        return False


def _project_root() -> Optional[str]:
    """从本文件位置向上查找含 third_party/pict 的目录（即仓库根）；找不到返回 None。

    自带二进制跟着仓库走，所以只能按模块自身位置反查，不能用运行目录。
    """
    current = os.path.dirname(os.path.abspath(__file__))
    while True:
        if os.path.isdir(os.path.join(current, "third_party", "pict")):
            return current
        parent = os.path.dirname(current)
        if parent == current:
            return None
        current = parent


def _bundled_pict_dir() -> Optional[str]:
    """给出随项目自带的 PICT 目录（不保证存在）；无法判定平台或找不到仓库根时返回 None。

    目录名约定（产物来历见 third_party/pict/BUILD.md）：
        win32  -> win-x64 / win-arm64
        linux  -> linux-x86_64 / linux-aarch64
    """
    machine = platform.machine().lower()
    if sys.platform == "win32":
        key = "win-arm64" if machine in ("arm64", "aarch64") else "win-x64"
    elif sys.platform.startswith("linux"):
        key = "linux-aarch64" if machine in ("aarch64", "arm64") else "linux-x86_64"
    else:
        return None
    root = _project_root()
    if root is None:
        return None
    return os.path.join(root, "third_party", "pict", "bin", key)


def _bundled_pict_candidates() -> List[str]:
    """返回随项目自带的 PICT 可执行文件路径（不存在则空列表）。

    shutil.which 是否顺带搜索当前目录取决于平台与 Python 版本（旧版 CPython 在
    Windows 上会隐式前置 os.curdir，实测 3.12 已不再如此），不能依赖，
    所有平台都显式按路径查找。
    """
    base = _bundled_pict_dir()
    if base is None:
        return []
    # 与 resolve_pict_command 的 PATH 候选名保持一致：Windows 先 .exe
    names = ["pict.exe", "pict"] if sys.platform == "win32" else ["pict"]
    found = []
    for name in names:
        path = os.path.join(base, name)
        if not os.path.isfile(path):
            continue
        if sys.platform != "win32" and not os.access(path, os.X_OK):
            # git checkout / 解压 / 拷贝都可能丢执行位，尽力补上；
            # 补不上（只读挂载等）就当作不可用，交给下面的 X_OK 判定
            try:
                os.chmod(path, os.stat(path).st_mode | 0o111)
            except OSError:
                pass
        if sys.platform == "win32" or os.access(path, os.X_OK):
            found.append(path)
    return found


def resolve_pict_command(pict_exe: Optional[str] = None, wsl_distro: Optional[str] = None,
                         search_local: bool = True,
                         include_bundled: bool = True) -> Optional[PictCommand]:
    """解析 PICT 可执行命令；返回 None 表示一个来源都没找到。

    优先级（自上而下，先命中先用）：
    1. 显式 pict_exe、环境变量 PICT_EXE
    2. PATH 上的 pict / pict.exe（用户自己装的一般走这条）
    3. 随项目自带的 third_party/pict/bin/<平台>-<架构>/
    4. [仅 Windows] 显式 wsl_distro 里的 pict，其次是自动探测到的 WSL
    5. [仅 Windows] 本地全盘浅层搜索

    Linux 直接使用 `pict`；全盘搜索（os.walk 遍历各盘）代价高，仅作最后兜底。
    include_bundled=False 跳过第 3 步，专供回退路径使用。
    """
    cur = sys.platform
    explicit = []
    if pict_exe:
        explicit.append(pict_exe)
    env_exe = os.environ.get("PICT_EXE")
    if env_exe:
        explicit.append(env_exe)
    for c in explicit:
        if os.path.isfile(c):
            return PictCommand([c], c, cur)
        if cur != "win32" and os.access(c, os.X_OK):
            return PictCommand([c], c, cur)

    names = ["pict.exe", "pict"] if cur == "win32" else ["pict"]
    for n in names:
        p = shutil.which(n)
        if p:
            return PictCommand([p], p, cur)

    # 随项目自带的二进制：不依赖 shutil.which 是否搜索当前目录，一律显式查找
    if include_bundled:
        for p in _bundled_pict_candidates():
            return PictCommand([p], p, cur, is_bundled=True)

    if cur == "win32":
        # 显式指定 WSL 发行版时，优先使用 WSL 中的 pict
        if wsl_distro and _wsl_has_pict(wsl_distro):
            return PictCommand(
                ["wsl.exe", "-d", wsl_distro, "--", "pict"],
                "{}:/pict".format(wsl_distro), cur, via_wsl=True, wsl_distro=wsl_distro,
            )
        # 自动探测 WSL（快），优先于全盘搜索
        distro = wsl_distro or _detect_wsl_distro()
        if distro and _wsl_has_pict(distro):
            return PictCommand(
                ["wsl.exe", "-d", distro, "--", "pict"],
                "{}:/pict".format(distro), cur, via_wsl=True, wsl_distro=distro,
            )
        if search_local:
            found = _find_windows_pict_candidates()
            if found:
                return PictCommand([found[0]], found[0], cur)
    return None


# 探针模型：只要能解析并产出组合表，就说明这个 pict 二进制真的可用
_PROBE_MODEL = "p1: 1, 2\np2: x, y\n"

# 自带二进制的可用性结论缓存（键为可执行文件路径）：一次进程内只探一次，
# 避免每轮生成都多跑一个子进程。值 False 表示“跑不起来”。
# 不做失效判断——替换或修复二进制后，需要重启进程才会重新探测。
_BUNDLED_PROBE_CACHE: Dict[str, bool] = {}


def _bundled_pict_works(cmd: PictCommand, timeout: int = 10) -> bool:
    """探测随项目自带的 PICT 是否真能跑起来；结论按可执行文件路径缓存。

    做法是用上面的小模型跑一次 /o:2，按返回码和输出分类判定。架构不符、缺 glibc/
    libstdc++、无执行位、被安全软件拦截，都会落到“跑不起来”。
    """
    cached = _BUNDLED_PROBE_CACHE.get(cmd.executable)
    if cached is not None:
        return cached
    verdict = False
    probe_path = ""
    try:
        fd, probe_path = tempfile.mkstemp(suffix=".txt", prefix="pict_bundled_probe_", text=True)
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(_PROBE_MODEL)
        full = _build_pict_cmd(cmd, probe_path, strength=2, seed=None)
        kwargs: Dict[str, Any] = dict(capture_output=True, text=True, timeout=timeout,
                                      encoding="utf-8", errors="replace")
        if sys.platform == "win32":
            kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        res = subprocess.run(full, **kwargs)
        combined = (res.stdout or "") + "\n" + (res.stderr or "")
        verdict = _classify_failure(res.returncode, combined, cmd) == PictFailureCategory.SUCCESS
        if not verdict:
            logger.warning("bundled pict probe failed: executable=%s rc=%s", cmd.executable, res.returncode)
    except Exception as exc:  # noqa: BLE001 - 任何异常都按“不可用”处理
        logger.warning("bundled pict probe raised: executable=%s error=%r", cmd.executable, exc)
        verdict = False
    finally:
        if probe_path:
            try:
                os.unlink(probe_path)
            except OSError:
                pass
    _BUNDLED_PROBE_CACHE[cmd.executable] = verdict
    return verdict


def resolve_pict_command_with_fallback(pict_exe: Optional[str] = None,
                                       wsl_distro: Optional[str] = None,
                                       timeout: int = 10) -> Optional[PictCommand]:
    """解析命令；自带二进制跑不起来时回退到原有兜底链（WSL / 全盘搜索）。

    兜底语义：`third_party/pict/bin/...` 排在 PATH 之后、WSL 之前，是“没装 pict 时的
    默认来源”；一旦它跑不起来（架构不符、缺 glibc/libstdc++、无执行位、被安全软件
    拦截），就当作不存在，完全按接入前的规则重新解析，行为与接入前一致；
    两边都没有时返回 None。

    代价：只有真解析到自带二进制才会跑探针（几十毫秒，进程内缓存一次）；
    PATH 上已有 pict 的用户根本不走这条分支。
    """
    cmd = resolve_pict_command(pict_exe=pict_exe, wsl_distro=wsl_distro)
    if cmd is None or not cmd.is_bundled:
        return cmd
    if _bundled_pict_works(cmd, timeout=timeout):
        return cmd
    fallback = resolve_pict_command(pict_exe=pict_exe, wsl_distro=wsl_distro,
                                    include_bundled=False)
    logger.warning(
        "bundled pict unavailable, falling back to original resolution: bundled=%s fallback=%s",
        cmd.executable, fallback.executable if fallback else None,
    )
    return fallback


def check_pict_environment(pict_exe: Optional[str] = None, wsl_distro: Optional[str] = None,
                           timeout: int = 10) -> PictEnvironmentReport:
    """探测当前环境 PICT 是否可用，并给出具体问题与修复建议。

    Windows 侧：pict.exe 存在但缺 32 位 VC++ 运行时(MSVCP140/VCRUNTIME140)时，
    分类为 launch_failure 并输出精确诊断；同时给出 WSL 备选建议。
    """
    cur = sys.platform
    cmd = resolve_pict_command_with_fallback(pict_exe=pict_exe, wsl_distro=wsl_distro, timeout=timeout)
    if cmd is None:
        diags = ["No pict / pict.exe found on PATH, PICT_EXE, or common locations."]
        sugg = []
        if cur == "win32":
            distro = wsl_distro or _detect_wsl_distro()
            if distro is None:
                diags.append("WSL not detected: `wsl.exe -l -q` returned no usable distro "
                             "(WSL not installed or not running).")
                sugg.append("Install & start WSL: `wsl --install` (needs admin + reboot), "
                            "then install pict inside the distro.")
            else:
                if _wsl_has_pict(distro):
                    diags.append("WSL distro '{}' detected and pict is available in it "
                                 "(unexpectedly not selected).".format(distro))
                else:
                    diags.append("WSL distro '{}' detected, but pict is NOT installed in it.".format(distro))
                    sugg.append("Install pict in WSL: `wsl -d {} -- bash -lc \"<install pict>\"`.".format(distro))
            sugg.append("Or use native pict.exe: place it on PATH or set PICT_EXE "
                        "(needs 32-bit VC++ runtime).")
        else:
            sugg.append("Install PICT via `brew install pict` or build from source: "
                        "`cmake -S . -B build && cmake --build build`.")
        return PictEnvironmentReport(available=False, command=None, platform=cur,
                                     failure_category=PictFailureCategory.PICT_NOT_FOUND,
                                     diagnostics=diags, suggestions=sugg)

    probe_path = ""
    try:
        fd, probe_path = tempfile.mkstemp(suffix=".txt", prefix="pict_probe_", text=True)
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(_PROBE_MODEL)
        full = _build_pict_cmd(cmd, probe_path, strength=2, seed=None)
        logger.info("probe pict command: %s", " ".join(full))
        kwargs: Dict[str, Any] = dict(capture_output=True, text=True, timeout=timeout, encoding="utf-8",
                                      errors="replace")
        if cur == "win32":
            kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        res = subprocess.run(full, **kwargs)
        combined = (res.stdout or "") + "\n" + (res.stderr or "")
        category = _classify_failure(res.returncode, combined, cmd)
        if category == PictFailureCategory.SUCCESS:
            return PictEnvironmentReport(
                available=True, command=" ".join(full), platform=cur,
                failure_category=PictFailureCategory.SUCCESS,
                probe_stdout=res.stdout or "", probe_stderr=res.stderr or "",
            )
        diags = ["PICT executable found but failed to run.",
                 "command: {}".format(" ".join(full)),
                 "exit code: {} ({})".format(res.returncode, _norm_exit_code(res.returncode))]
        if res.stderr and res.stderr.strip():
            diags.append("stderr: {}".format(res.stderr.strip()[:500]))
        sugg = []
        if category == PictFailureCategory.LAUNCH_FAILURE:
            dll_diags = _windows_dll_diagnostics()
            diags.extend(dll_diags)
            sugg.append(
                "Install Microsoft Visual C++ 2015-2022 Redistributable (x86): run vc_redist.x86.exe (needs admin).")
            sugg.append("Or use a statically-linked pict build / run on WSL instead.")
            distro = wsl_distro or _detect_wsl_distro()
            if distro and _wsl_has_pict(distro):
                sugg.append(
                    "PICT is available via WSL: `wsl.exe -d {} -- pict`. Set PICT_EXE or use --wsl-distro {}.".format(
                        distro, distro))
        elif category == PictFailureCategory.TIMEOUT:
            sugg.append("Increase probe --timeout.")
        else:
            sugg.append("Check the model/syntax or use a known-good PICT build.")
        return PictEnvironmentReport(
            available=False, command=" ".join(full), platform=cur,
            failure_category=category, diagnostics=diags, suggestions=sugg,
            probe_stdout=res.stdout or "", probe_stderr=res.stderr or "",
        )
    except subprocess.TimeoutExpired:
        return PictEnvironmentReport(
            available=False, command=" ".join(cmd.cmd_list), platform=cur,
            failure_category=PictFailureCategory.TIMEOUT,
            diagnostics=["Probe run timed out after {}s.".format(timeout)],
            suggestions=["Increase probe --timeout, or the pict process hangs on this model."],
        )
    except FileNotFoundError as exc:
        return PictEnvironmentReport(
            available=False, command=" ".join(cmd.cmd_list), platform=cur,
            failure_category=PictFailureCategory.PICT_NOT_FOUND,
            diagnostics=["Failed to spawn PICT: {}".format(exc)],
            suggestions=["Ensure pict executable path is correct."],
        )
    finally:
        if probe_path:
            try:
                os.unlink(probe_path)
            except OSError:
                pass


def _windows_dll_diagnostics() -> List[str]:
    """检测 Windows 32 位 VC++ 运行时缺失情况（PICT 为 32 位 exe）。"""
    diags = []
    syswow = os.path.join(os.environ.get("SystemRoot", r"C:\Windows"), "SysWOW64")
    for dll in ("vcruntime140.dll", "msvcp140.dll", "vcruntime140_1.dll"):
        p = os.path.join(syswow, dll)
        if not os.path.exists(p):
            diags.append("Missing 32-bit runtime DLL: {}".format(p))
    if not diags:
        diags.append("SysWOW64 VC++ runtime DLLs appear present; check other launch blockers.")
    return diags


def _build_pict_cmd(cmd: PictCommand, model_path: str, strength: int, seed: Optional[int]) -> List[str]:
    args = list(cmd.cmd_list)
    model_arg = _to_wsl_path(model_path) if cmd.via_wsl else model_path
    args.append(model_arg)
    args.append("/o:{}".format(strength))
    if seed is not None:
        args.append("/r:{}".format(seed))
    return args


@track("_run_pict")
def _run_pict(cmd: PictCommand, model_path: str, strength: int, seed: Optional[int],
              timeout: int) -> Tuple[Optional[subprocess.CompletedProcess], float]:
    full = _build_pict_cmd(cmd, model_path, strength, seed)
    logger.info("run pict: %s", " ".join(full))
    kwargs: Dict[str, Any] = dict(capture_output=True, text=True, timeout=timeout, encoding="utf-8", errors="replace")
    if sys.platform == "win32":
        kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    start = time.perf_counter()
    res = subprocess.run(full, **kwargs)
    return res, time.perf_counter() - start


# --------------------------------------------------------------------------- #
# PICT 值格式化与模型文本
# --------------------------------------------------------------------------- #

def _is_scalar(v: Any) -> bool:
    return isinstance(v, (bool, int, float, str)) and not isinstance(v, (list, dict, tuple))


# PICT 值列表中的值必须不包含逗号/冒号/空格/引号等特殊字符，
# 且不能用双引号包裹（PICT 会把值列表中的引号当作值的一部分，
# 从而与约束里的字符串字面量不匹配）。
_SAFE_VALUE_TOKEN = re.compile(r"^[A-Za-z0-9_.\-]+$")


def _format_pict_value(v: Any) -> Optional[str]:
    """把标量值格式化为 PICT 值列表中的 token（不加引号）。"""
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, int):
        return str(v)
    if isinstance(v, float):
        return repr(v)
    if isinstance(v, str):
        if _SAFE_VALUE_TOKEN.match(v):
            return v
        return None
    return None


def _format_constraint_value(v: Any) -> Optional[str]:
    """把标量值格式化为 PICT 约束中的字面量（字符串/布尔加引号）。"""
    if isinstance(v, bool):
        return '"true"' if v else '"false"'
    if isinstance(v, str):
        return '"{}"'.format(v.replace('"', "'"))
    if isinstance(v, int):
        return str(v)
    if isinstance(v, float):
        return repr(v)
    return None


def _format_domain_value(v: Any) -> Optional[str]:
    """按值域中的原始类型格式化 PICT 约束字面量。

    标量（bool/int/float/str）直接走 _format_constraint_value：int/float
    不加引号，与 model 值列表的数字 token 一致（修复引号类型不匹配）；
    token 编码值（None / list）无法按原始类型表达，回退按其 PICT token
    格式化（字符串 token 加引号，与 model 值列表的编码 token 一致）。
    """
    fv = _format_constraint_value(v)
    if fv is not None:
        return fv
    token = encode_pict_value(v, "_constraint_fallback_", {})
    if token is None:
        return None
    return '"{}"'.format(token)

def encode_pict_value(raw_value, pict_column_name, column_token_map):
    """把（可能是非标量的）值编码为 PICT token；标量值原样返回其格式化结果。

    :param raw_value: domain 数据中的原始值（可能为 None / list / 标量）
    :param pict_column_name: 所属 PICT 列名（形如 "{param}_{attr}"），token 命名空间
    :param column_token_map: {列名: {token: 原值}}，仅记录非标量值的编码，供行解析反解
    :return: 编码后的 token 字符串；编码失败返回 None（调用方按原逻辑剔除该值）
    """
    if raw_value is None:
        candidate_token = PICT_NONE_TOKEN
    elif isinstance(raw_value, list):
        token_body = "_".join(str(element) for element in raw_value)
        candidate_token = "{}{}{}".format(PICT_LIST_TOKEN_PREFIX, token_body, PICT_LIST_TOKEN_SUFFIX)
    else:
        # 标量：先尝试 _format_pict_value（普通字母数字 token 直接原样返回，不进映射表）。
        # 若返回 None（如含逗号/箭头/空格的字符串值 equation="abcd,abced->abce"），
        # 改走 token 映射路径：把原始值规范化为安全 token，记录到 column_token_map，
        # 这样 PICT 模型能保留该列、约束翻译能命中、行解析阶段可反解回原值。
        direct = _format_pict_value(raw_value)
        if direct is not None:
            return direct
        if isinstance(raw_value, bool):
            return None  # bool 已被 _format_pict_value 处理，不会落到这里
        if isinstance(raw_value, str):
            # 把含特殊字符的字符串规范化为安全 token（只保留 [A-Za-z0-9_.\-]）
            token_body = re.sub(r"[^A-Za-z0-9_.\-]", "_", raw_value)
            if not token_body:
                return None
            candidate_token = "{}{}{}".format(PICT_LIST_TOKEN_PREFIX, token_body, PICT_LIST_TOKEN_SUFFIX)
        else:
            return None
    if not _SAFE_VALUE_TOKEN.match(candidate_token):
        return None                                    # 含非常规字符（如引号），放弃编码
    tokens_of_column = column_token_map.setdefault(pict_column_name, {})
    if candidate_token in tokens_of_column and tokens_of_column[candidate_token] != raw_value:
        # 撞名且原值不同：退化为该列内唯一计数 token
        collision_counter = len(tokens_of_column)
        while True:
            candidate_token = PICT_TOKEN_COLLISION_FALLBACK_TEMPLATE.format(ordinal=collision_counter)
            if candidate_token not in tokens_of_column:
                break
            collision_counter += 1
    tokens_of_column[candidate_token] = raw_value
    return candidate_token


def _build_model_text(parameters: Dict[str, List[Any]], pict_constraints: List[str]) -> str:
    lines: List[str] = []
    for col, values in parameters.items():
        parts = [_format_pict_value(v) for v in values if _format_pict_value(v) is not None]
        if parts:
            lines.append("{}: {}".format(col, ", ".join(parts)))
    if pict_constraints:
        lines.append("")
        lines.extend(pict_constraints)
    return "\n".join(lines) + "\n"


# ---- AST 约束翻译 ---------------------------------------------------------- #

_PICT_CMP = {
    ast.Eq: "=",
    ast.NotEq: "<>",
    ast.Lt: "<",
    ast.LtE: "<=",
    ast.Gt: ">",
    ast.GtE: ">=",
}

_PICT_CMP_INVERT = {
    ast.Eq: ast.Eq,
    ast.NotEq: ast.NotEq,
    ast.Lt: ast.Gt,
    ast.LtE: ast.GtE,
    ast.Gt: ast.Lt,
    ast.GtE: ast.LtE,
}


def _operand_column(node: ast.AST) -> Optional[str]:
    """若操作数是属性引用（如 x.dtype），返回其列名（x_dtype）。"""
    if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
        return "{}_{}".format(node.value.id, node.attr)
    return None


def _translate_operand(node: ast.AST, columns: set, warnings: List[str]) -> Optional[str]:
    """把常量/属性引用操作数翻译为 PICT 操作数。

    裸标识符（如 `x.dtype == FLOAT32` 中的 FLOAT32）在约束 evaluate 语义里是
    未定义变量（EvalState.UNKNOWN），因此不参与 PICT 翻译，返回 None。
    len(<param>.shape) 秩操作数映射为 [{param}_dimension] 列引用。

    """
    if isinstance(node, ast.Constant):
        v = node.value
        if v is None:
            return None
        fmt = _format_constraint_value(v)
        return fmt
    if isinstance(node, ast.Attribute):
        param = getattr(node.value, "id", None)
        if param is None or not isinstance(node.value, ast.Name):
            return None
        col = "{}_{}".format(param, node.attr)
        if col not in columns:
            warnings.append("constraint references unknown column '{}'".format(col))
            return None
        return "[{}]".format(col)
    if isinstance(node, ast.Name):
        if node.id == "True":
            return '"true"'
        if node.id == "False":
            return '"false"'
        return None
    if isinstance(node, ast.Call) and getattr(node.func, "id", "") == "len" and len(node.args) == 1:
        # len(param.shape) == k 的操作数映射：len 是秩（维度数）语义，
        # 对应 PICT 列 {param}_dimension。打通 C-019 类「枚举参数 ↔ tensor 秩」
        # 联动进组合层（glt∈{0,1} ⇒ gl 1 维；glt=2 ⇒ gl 2 维）——此前该形态
        # 落到末行 return None，IfExp 叶子全部不可译、联动约束整条被 drop
        # （2026-10-17 实证：组合层 (glt,dim) 矛盾态 138/314）。
        arg = node.args[0]
        if isinstance(arg, ast.Attribute) and arg.attr == "shape" and isinstance(arg.value, ast.Name):
            dim_col = "{}_dimension".format(arg.value.id)
            if dim_col in columns:
                return "[{}]".format(dim_col)
            warnings.append("constraint references unknown column '{}'".format(dim_col))
            return None
        return None
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub) and isinstance(node.operand, ast.Constant):
        return repr(-node.operand.value)
    return None


# PICT 判断一列是不是数值列
_NUMERIC_PICT_TOKEN = re.compile(r"-?\d+(?:\.\d+)?")


def _pict_column_kind(values: List[Any]) -> str:
    """判断一列在 PICT 里是数值列（取值全是数字）还是文本列；取值为空或含 None 时返回 ""。"""
    if not values or any(v is None for v in values):
        return ""
    tokens = [_format_pict_value(v) for v in values]
    if any(token is None for token in tokens):
        return "text"
    return "num" if all(_NUMERIC_PICT_TOKEN.fullmatch(token) for token in tokens) else "text"


def _native_cross_comparison(left_col: str, op: ast.cmpop, right_col: str, columns: set,
                             parameters: Optional[Dict[str, List[Any]]]) -> Optional[str]:
    """两列比较写成 PICT 自带的 ``[left] op [right]``；不能这样写时返回 None。"""
    op_sym = _PICT_CMP.get(type(op))
    if op_sym is None:
        return None
    if left_col == right_col or left_col not in columns or right_col not in columns:
        return None
    parameters = parameters or {}
    left_kind = _pict_column_kind(parameters.get(left_col, []))
    right_kind = _pict_column_kind(parameters.get(right_col, []))
    if not left_kind or left_kind != right_kind:
        return None
    return "[{}] {} [{}]".format(left_col, op_sym, right_col)


def _translate_compare(node: ast.Compare, columns: set, warnings: List[str],
                       parameters: Optional[Dict[str, List[Any]]] = None) -> Optional[str]:
    """翻译单个（或链式）比较为 PICT。

    PICT 要求列引用在比较符左侧（`0 <= [a]` 会被当作参数声明解析失败），
    因此常量为左的操作数会被交换并反转比较符（`0 <= [a]` -> `[a] >= 0`）。
    链式比较 `a <= x <= b` 展开为 `([x] >= a) AND ([x] <= b)`。
    两个操作数都是列引用（跨参数比较，如 `x.dimension <= y.dimension`）时，
    写成 PICT 自带的两列比较 `[x_dimension] <= [y_dimension]`；不能这样写时判为不可翻译。
    """
    parameters = parameters or {}
    if len(node.ops) > 1:
        parts = []
        operands = [node.left] + list(node.comparators)
        for i, op in enumerate(node.ops):
            sub = ast.Compare(left=operands[i], ops=[op], comparators=[operands[i + 1]])
            r = _translate_compare(sub, columns, warnings, parameters)
            if r is None:
                return None
            parts.append("({})".format(r))
        return " AND ".join(parts)
    op = node.ops[0]
    if isinstance(op, (ast.In, ast.NotIn)):
        left = _translate_operand(node.left, columns, warnings)
        if left is None:
            return None
        vals = _translate_value_set(node.comparators[0], columns, warnings)
        if vals is None:
            return None
        body = "{} in {{{}}}".format(left, vals)
        return body if not isinstance(op, ast.NotIn) else "NOT ({})".format(body)
    op_sym = _PICT_CMP.get(type(op))
    if op_sym is None:
        warnings.append("unsupported comparison operator")
        return None
    left_node = node.left
    right_node = node.comparators[0]
    left_col = _operand_column(left_node)
    right_col = _operand_column(right_node)
    # 跨参数比较：两边都是列引用，能写就写成 PICT 自带的两列比较
    if left_col is not None and right_col is not None:
        native = _native_cross_comparison(left_col, op, right_col, columns, parameters)
        if native is not None:
            return native
        warnings.append(
            "cross-parameter comparison '[{}] {} [{}]' not expressible in PICT".format(left_col, op_sym, right_col))
        return None
    # PICT 要求列在左侧；常量在左时交换并反转比较符
    if left_col is None and right_col is not None:
        left_node, right_node = right_node, left_node
        op_sym = _PICT_CMP[_PICT_CMP_INVERT[type(op)]]
    left = _translate_operand(left_node, columns, warnings)
    right = _translate_operand(right_node, columns, warnings)
    if left is None or right is None:
        return None
    return "{} {} {}".format(left, op_sym, right)


def _common_values(left_col: str, right_col: str,
                   parameters: Dict[str, List[Any]]) -> List[Any]:
    """返回两列取值域的交集（保持 left 列顺序，用 repr 去重）。"""
    parameters = parameters or {}
    left_vals = parameters.get(left_col, [])
    right_vals = parameters.get(right_col, [])
    right_reprs = {repr(v) for v in right_vals}
    common: List[Any] = []
    seen = set()
    for v in left_vals:
        key = repr(v)
        if key in right_reprs and key not in seen:
            seen.add(key)
            common.append(v)
    return common


def _expand_cross_equality(left_col: str, right_col: str,
                           parameters: Dict[str, List[Any]],
                           warnings: List[str]) -> Optional[List[str]]:
    """把跨参数相等 `[left_col] == [right_col]` 展开为值枚举的 IF-THEN 约束。

    不能直接写成 PICT 自带的 `[a] = [b]` 时使用：对两列取值交集中的
    每个公共值 v 生成 `IF [a]=v THEN [b]=v;`（单向）。当值域一致时单向枚举即可
    完全表达相等（a 取任意值都被强制等于 b）；值域不对称或链式比较的传递性缺口，
    由后续约束二次过滤兜底。
    """
    parameters = parameters or {}
    common = _common_values(left_col, right_col, parameters)
    if not common:
        warnings.append(
            "cross-parameter equality '[{}] = [{}]' has no common value, dropped".format(left_col, right_col))
        return None
    lines: List[str] = []
    for v in common:
        fv = _format_domain_value(v)
        if fv is None:
            continue
        lines.append("IF [{}] = {} THEN [{}] = {};".format(left_col, fv, right_col, fv))
    if not lines:
        warnings.append(
            "cross-parameter equality '[{}] = [{}]' values not formattable, dropped".format(left_col, right_col))
        return None
    return lines


def _translate_value_set(node: ast.AST, columns: set, warnings: List[str]) -> Optional[str]:
    """把 `in [...]` 右侧的列表翻译为 PICT `{v1, v2, ...}`。"""
    if not isinstance(node, (ast.List, ast.Tuple)):
        return None
    parts = []
    for elem in node.elts:
        v = _translate_operand(elem, columns, warnings)
        if v is None:
            return None
        parts.append(v)
    if not parts:
        return None
    return ", ".join(parts)


def _translate_relation(node: ast.AST, columns: set, warnings: List[str],
                        parameters: Optional[Dict[str, List[Any]]] = None) -> Optional[str]:
    """把表达式翻译为 PICT 关系串（支持 AND/OR/NOT，不含 IF THEN）。

    扩展支持：
    - 裸布尔属性引用 `x.is_present` -> `[x_is_present] = "true"`；
    - `not x.is_present` -> `[x_is_present] = "false"`；
    - AND 中局部不可翻译的子项被剔除（OR 保持严格，避免语义破坏）。
    """
    if isinstance(node, ast.Attribute):
        col = _operand_column(node)
        if col is None or col not in columns:
            warnings.append("constraint references unknown column '{}'".format(col))
            return None
        return '[{}] = "true"'.format(col)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
        if isinstance(node.operand, ast.Attribute):
            col = _operand_column(node.operand)
            if col is None or col not in columns:
                warnings.append("constraint references unknown column '{}'".format(col))
                return None
            return '[{}] = "false"'.format(col)
        inner = _translate_relation(node.operand, columns, warnings, parameters)
        if inner is None:
            return None
        return "NOT ({})".format(inner)
    if isinstance(node, ast.Compare):
        return _translate_compare(node, columns, warnings, parameters)
    if isinstance(node, ast.BoolOp):
        parts = []
        for v in node.values:
            p = _translate_relation(v, columns, warnings, parameters)
            if p is None:
                if isinstance(node.op, ast.And):
                    warnings.append("dropped untranslatable AND sub-term")
                    continue
                return None
            parts.append("({})".format(p))
        if not parts:
            return None
        sep = " AND " if isinstance(node.op, ast.And) else " OR "
        return sep.join(parts)
    if isinstance(node, ast.Call):
        return _translate_anyall(node, columns, warnings, parameters)
    return None


def _translate_condition(node: ast.AST, columns: set, warnings: List[str],
                         parameters: Optional[Dict[str, List[Any]]] = None) -> Optional[str]:
    """三元表达式 test 分支翻译（同样支持 AND/OR/NOT 的守卫）。"""
    return _translate_relation(node, columns, warnings, parameters)


def _collect_ternary(node: ast.AST, guard_terms: List[str], columns: set,
                     warnings: List[str], parameters: Optional[Dict[str, List[Any]]] = None) -> Optional[List[str]]:
    """把 `A if C else B`（可嵌套）展开为多个 `IF guard THEN concl;` 行。

    guard 是 PICT 支持的合取条件（含 NOT），例如 `(C) AND (NOT C2)`。
    """
    if isinstance(node, ast.IfExp):
        cond = _translate_condition(node.test, columns, warnings, parameters)
        if cond is None:
            return None
        pos = guard_terms + ["({})".format(cond)]
        neg = guard_terms + ["(NOT ({}))".format(cond)]
        left = _collect_ternary(node.body, pos, columns, warnings, parameters)
        if left is None:
            return None
        right = _collect_ternary(node.orelse, neg, columns, warnings, parameters)
        if right is None:
            return None
        return left + right
    # 叶子为跨参数相等（如 input.dtype == output.dtype）：有守卫时写成 `IF guard THEN ([left] = [right]);`，
    # 不能直接写两列比较时退回按公共值展开
    if isinstance(node, ast.Constant) and node.value is True:
        return []
    if isinstance(node, ast.Constant) and node.value is False:
        warnings.append("boolean False conclusion cannot be expressed in PICT")
        return None
    if isinstance(node, ast.Compare) and len(node.ops) == 1 and isinstance(node.ops[0], ast.Eq):
        left_col = _operand_column(node.left)
        right_col = _operand_column(node.comparators[0])
        if left_col is not None and right_col is not None:
            if not guard_terms:
                # 没有守卫时就是一条普通比较
                return _translate_compare_expr(node, columns, warnings, parameters)
            native = _native_cross_comparison(left_col, node.ops[0], right_col, columns, parameters)
            if native is not None:
                return ["IF {} THEN ({});".format(" AND ".join(guard_terms), native)]
            eq_lines = _expand_cross_equality(left_col, right_col, parameters or {}, warnings)
            if eq_lines is None:
                return None
            guard_str = " AND ".join(guard_terms)
            out: List[str] = []
            for ln in eq_lines:
                # eq_line 形如 "IF [l] = v THEN [r] = v;" -> 前置 guard 合取
                cond, _, concl = ln[3:-1].partition(" THEN ")
                out.append("IF {} AND {} THEN {};".format(guard_str, cond, concl))
            return out
    concl = _translate_relation(node, columns, warnings, parameters)
    if concl is None:
        return None
    if not guard_terms:
        return ["({});".format(concl)]
    return ["IF {} THEN ({});".format(" AND ".join(guard_terms), concl)]


def _collect_or_term(node: ast.AST, columns: set, warnings: List[str],
                     parameters: Dict[str, List[Any]],
                     not_guards: List[str], neg_guards: List[str],
                     cross_eqs: List[Tuple[str, str]]) -> bool:
    """递归拆 And，提取其中的跨参相等/not/普通项；不可翻译子项（如算术）局部剔除。

    返回是否有任何产出（True=至少提取了一项）。
    """
    produced = [False]

    def walk(n: ast.AST) -> None:
        if isinstance(n, ast.BoolOp) and isinstance(n.op, ast.And):
            for sub in n.values:
                walk(sub)
            return
        if isinstance(n, ast.UnaryOp) and isinstance(n.op, ast.Not):
            inner = _translate_relation(n.operand, columns, warnings, parameters)
            if inner is not None:
                not_guards.append(inner)
                produced[0] = True
            return
        if isinstance(n, ast.Compare) and len(n.ops) == 1 and isinstance(n.ops[0], ast.Eq):
            left_col = _operand_column(n.left)
            right_col = _operand_column(n.comparators[0])
            if left_col is not None and right_col is not None:
                cross_eqs.append((left_col, right_col))
                produced[0] = True
                return
        r = _translate_relation(n, columns, warnings, parameters)
        if r is not None:
            neg_guards.append(r)
            produced[0] = True

    walk(node)
    return produced[0]


def _translate_or_base(node: ast.BoolOp, columns: set, warnings: List[str],
                  parameters: Optional[Dict[str, List[Any]]] = None) -> Optional[List[str]]:
    """把顶层 `... or ...` 翻译为 PICT。

    - 不含跨参数相等：`(a) OR (b)`，或含单个 `not A` 时转蕴含 `IF (A) THEN (rest);`；
    - 含跨参数相等：转蕴含，相等写成 PICT 自带的两列比较，例如 `(A == False) or (x.length == weight.length)` ->
      `IF (NOT ([A] = "false")) THEN [x_length] = [weight_length];`；
      不能这样写时改按公共值枚举展开进 THEN ->
      `IF NOT ([A] = "false") AND [x_length] = v THEN [weight_length] = v;`（双向）。
    """
    parameters = parameters or {}
    not_guards: List[str] = []
    neg_guards: List[str] = []
    cross_eqs: List[Tuple[str, str]] = []
    ternary_or_terms: List[List[str]] = []
    for v in node.values:
        if isinstance(v, ast.UnaryOp) and isinstance(v.op, ast.Not):
            inner = _translate_relation(v.operand, columns, warnings, parameters)
            if inner is None:
                return None
            not_guards.append(inner)
            continue
        if isinstance(v, ast.Compare) and len(v.ops) == 1 and isinstance(v.ops[0], ast.Eq):
            left_col = _operand_column(v.left)
            right_col = _operand_column(v.comparators[0])
            if left_col is not None and right_col is not None:
                cross_eqs.append((left_col, right_col))
                continue
        # 优先整体翻译（_translate_relation 会局部剔除不可翻译项）
        r = _translate_relation(v, columns, warnings, parameters)
        if r is not None:
            neg_guards.append(r)
            continue
        # 修复（C10）：OR 分支为三元表达式（如 `(x==3) if (fmt=="NCL") else ...`）。
        # 先经 _collect_ternary 展开为多条 IF-THEN 行收集到 ternary_or_terms，
        # 由下方 ternary 分支统一处理：`A or B` == `NOT(A) -> B`，
        # 即把 guard（A 的取反）合取进每条三元行的 IF 条件前部。
        if isinstance(v, ast.IfExp):
            ternary_lines = _collect_ternary(v, [], columns, warnings, parameters)
            if ternary_lines is not None:
                ternary_or_terms.append(ternary_lines)
                continue
            return None
        # 整体失败：若为 And，递归提取其中的跨参相等
        if isinstance(v, ast.BoolOp) and isinstance(v.op, ast.And):
            if _collect_or_term(v, columns, warnings, parameters,
                                not_guards, neg_guards, cross_eqs):
                continue
        return None

    if not cross_eqs and not ternary_or_terms:
        if not not_guards:
            return ["({});".format(" OR ".join("({})".format(p) for p in neg_guards))]
        if len(not_guards) == 1 and neg_guards:
            rest = " OR ".join("({})".format(p) for p in neg_guards)
            return ["IF ({}) THEN ({});".format(not_guards[0], rest)]
        # 多个 NOT 子项且无普通子项，即 `not A or not B ...`。
        # 数学等价于 `NOT (A AND B ...)`（A、B 不同时成立），PICT 无法表达
        # ELSE，但可把除第一个外的 NOT 子项取反后并入 THEN（合取必真）：
        # `not A or not B` == `A -> (NOT B)`，即 `IF (A) THEN (NOT (B));`。
        if len(not_guards) == 2 and not neg_guards:
            for g in not_guards[1:]:
                if " in {" in g:
                    warnings.append("multiple NOT with 'in' guard unsupported")
                    return None
            concl = " AND ".join("(NOT ({}))".format(g) for g in not_guards[1:])
            return ["IF ({}) THEN {};".format(not_guards[0], concl)]
        warnings.append("multiple NOT or bare NOT clauses unsupported")
        return None


    # guard = 正向 not 子项 + 普通子项取反
    guards = ["({})".format(p) for p in not_guards] + ["(NOT ({}))".format(r) for r in neg_guards]

    # OR 含三元分支（ternary_or_terms）时。
    # OR 语义 `A or B` 等价于 `NOT(A) -> B`：guard 为真时（A 全部不成立），
    # 三元链必须成立，故把 guard 合取进每条三元行的 IF 条件前部。
    # 例如 `(bias.is_present == False) or ((bias.dimension==3) if (bias.format=="NCL") ...)`
    # -> `IF (NOT ([bias_is_present] = "false")) AND ([bias_format] = "NCL") THEN ([bias_dimension] = 3);`
    if ternary_or_terms and not cross_eqs:
        if not guards:
            warnings.append("ternary OR without any guard cannot be expressed")
            return None
        if any(" in {" in g for g in guards):
            warnings.append("ternary OR with 'in' guard is too expensive for PICT; dropped")
            return None
        guard_str = " AND ".join(guards)
        lines: List[str] = []
        for term_lines in ternary_or_terms:
            for line in term_lines:
                if not line.startswith("IF "):
                    # 无条件结论：`A or B` 中 B 恒真 => 整条恒真，无需约束行
                    continue
                cond, _, concl = line[3:-1].partition(" THEN ")
                lines.append("IF {} AND {} THEN {};".format(guard_str, cond, concl))
        return lines or None

    if ternary_or_terms and cross_eqs:
        # 三元分支与跨参相等混用：展开语义叠加复杂，显式拒绝交二次过滤兜底
        warnings.append("ternary branch mixed with cross-parameter equality unsupported")
        return None

    if not guards:
        warnings.append("cross-parameter equality OR without any guard cannot be expressed")
        return None
    # PICT 对「in 集合 guard 的 3-way IF-THEN」求解会爆炸（实测 >180s 无结果），
    # 这类约束不展开，交二次约束过滤兜底；单值/NOT guard 的 3-way 仍是快速的。
    if any(" in {" in g for g in guards):
        warnings.append(
            "cross-parameter equality OR with 'in' guard is too expensive for PICT; dropped")
        return None
    guard_str = " AND ".join(guards)

    lines: List[str] = []
    # 不能直接写两列比较、要按公共值展开的列对
    pairs_to_expand: List[Tuple[str, str]] = []
    for left_col, right_col in cross_eqs:
        native = _native_cross_comparison(left_col, ast.Eq(), right_col, columns, parameters)
        if native is not None:
            lines.append("IF {} THEN {};".format(guard_str, native))
        else:
            pairs_to_expand.append((left_col, right_col))
    # 共享左列的多个跨参相等（如 bias.dtype==input.dtype and
    # bias.dtype==weight.dtype）按展开规模设上限：
    # 预计生成行数 = sum(各 pair 公共值数)，超限才拒绝（仍交二次过滤兜底）。
    left_cols = [lc for lc, _ in pairs_to_expand]
    if len(left_cols) != len(set(left_cols)):
        est_lines = 0
        for left_col, right_col in pairs_to_expand:
            est_lines += len(_common_values(left_col, right_col, parameters))
        if est_lines > _CROSS_EQ_SHARED_LEFT_MAX_LINES:
            warnings.append(
                "cross-parameter equality OR with shared left column is too expensive for PICT; dropped")
            return None
    for left_col, right_col in pairs_to_expand:
        common = _common_values(left_col, right_col, parameters)
        if not common:
            warnings.append(
                "cross-parameter equality '[{}] = [{}]' has no common value, dropped".format(left_col, right_col))
            continue
        for v in common:
            fv = _format_domain_value(v)
            if fv is None:
                continue
            lines.append("IF {} AND [{}] = {} THEN [{}] = {};".format(
                guard_str, left_col, fv, right_col, fv))
    return lines or None

def _col_eq_pairs(node: ast.AST) -> List[Tuple[str, str]]:
    """提取跨参等式链中的相邻列对。

    节点为「所有比较符均为 == 且两侧都是列引用」的单个/链式比较时，返回相邻两两
    ``(列, 列)`` 列表；否则返回空列表。

    示例：``x.dtype == y.dtype``            -> ``[("x_dtype", "y_dtype")]``
          ``x.dtype == y.rank == z.rank``   -> ``[("x_dtype", "y_rank"), ("y_rank", "z_rank")]``

    :param node: 待检查的 AST 节点
    :return: 相邻列引用对列表；非跨参等式时为空
    """
    if isinstance(node, ast.Compare) and node.ops and all(isinstance(op, ast.Eq) for op in node.ops):
        operands = [node.left] + list(node.comparators)
        cols = [_operand_column(operand) for operand in operands]
        if all(col is not None for col in cols):
            return [(cols[index], cols[index + 1]) for index in range(len(cols) - 1)]
    return []


def _const_literal(node: ast.AST) -> Optional[str]:
    """取常量节点的 PICT 字面量。

    识别 ``ast.Constant`` 与负数形式 ``UnaryOp(op=USub(), operand=Constant)``；
    字面量统一走 ``_format_constraint_value``，即字符串/布尔加**双引号**、数值不加引号。

    示例：``-1`` -> ``-1``；``3`` -> ``3``；``"FLOAT32"`` -> ``"FLOAT32"``；``True`` -> ``"true"``

    :param node: 待取值的 AST 节点
    :return: PICT 字面量；非常量返回 ``None``
    """
    if isinstance(node, ast.Constant):
        return _format_constraint_value(node.value)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub) \
            and isinstance(node.operand, ast.Constant):
        return _format_constraint_value(-node.operand.value)
    return None


def _pin_values(node: ast.AST) -> Set[Tuple[str, str]]:
    """收集析取项内的钉值集合，用于判定析取项之间是否互斥。

    收集 ``[列] == 常量`` 与 ``[列] in [常量...]`` 形式；``[列] == [列]``（跨参等式）不算钉值。
    ``in`` 集合的每个常量各算一个钉值（同列多值），供守卫按列分组做笛卡尔积。

    示例：``x.dtype == "FLOAT32"``  -> ``{("x_dtype", '"FLOAT32"')}``
          ``x.dtype == y.dtype``    -> ``set()``
          splitItem.range_value in [0, 1] → {("splitItem_range_value", "0"), ("splitItem_range_value", "1")}

    :param node: 析取项 AST
    :return: ``(列, 常量文本)`` 集合
    """
    pins: Set[Tuple[str, str]] = set()

    def _walk(current: ast.AST) -> None:
        if isinstance(current, ast.BoolOp):
            for value in current.values:
                _walk(value)
            return
        if isinstance(current, ast.Compare) and len(current.ops) == 1 \
                and isinstance(current.ops[0], ast.In):
            right = current.comparators[0]
            if isinstance(right, (ast.List, ast.Tuple)):
                col = _operand_column(current.left)
                if col is None:
                    return
                for element in right.elts:
                    literal = _const_literal(element)
                    if literal is None:
                        return
                    pins.add((col, literal))
            return
        if isinstance(current, ast.Compare) and len(current.ops) == 1 and isinstance(current.ops[0], ast.Eq):
            left_col = _operand_column(current.left)
            right_col = _operand_column(current.comparators[0])
            if left_col is not None and right_col is not None:
                return
            left_literal = _const_literal(current.left)
            right_literal = _const_literal(current.comparators[0])
            if left_col is not None and right_literal is not None:
                pins.add((left_col, right_literal))
            elif right_col is not None and left_literal is not None:
                pins.add((right_col, left_literal))

    _walk(node)
    return pins


def _guarded_cross_eq_lines(node: ast.BoolOp, columns: set, warnings: List[str],
                            parameters: Optional[Dict[str, List[Any]]] = None) -> List[str]:
    """互斥 OR 内的跨参等式守卫式展开。

    各析取项把同一列钉在不同常量（互斥）时，对每个 And 型析取项，把其中的跨参等式按
    公共值枚举为受「钉值守卫」约束的 IF-THEN 行：

        IF [钉值] AND [l] = v THEN [r] = v;

    守卫是析取项前缀的子集，故新增行被原约束蕴含（只放宽、不收紧）；守卫落到
    ``in {...}`` 集合形式时跳过该析取项（PICT 对含集合守卫的 3-way IF-THEN 求解会爆炸）。

    示例：``(groupType.range_value == -1 and x.dtype == y.dtype) or (groupType.range_value == 0)``，
    ``x.dtype`` / ``y.dtype`` 取值域均为 ``["FLOAT32", "FLOAT16"]`` ——>
    ``IF ([groupType_range_value] = -1) AND [x_dtype] = "FLOAT32" THEN [y_dtype] = "FLOAT32";``
    ``IF ([groupType_range_value] = -1) AND [x_dtype] = "FLOAT16" THEN [y_dtype] = "FLOAT16";``

    :param node: 顶层 OR 布尔节点
    :param columns: PICT 合法列集合
    :param warnings: 告警收集器（原地追加）
    :param parameters: 各列取值域，用于求公共值
    :return: 守卫式 IF-THEN 行列表；不满足条件时返回空列表
    """
    parameters = parameters or {}
    disjuncts = list(node.values)
    pins = [_pin_values(disjunct) for disjunct in disjuncts]
    exclusive = any(
        left_col == right_col and left_literal != right_literal
        for i in range(len(pins)) for j in range(i + 1, len(pins))
        for (left_col, left_literal) in pins[i] for (right_col, right_literal) in pins[j]
    )
    if not exclusive:
        return []
    out: List[str] = []
    for index, disjunct in enumerate(disjuncts):
        if not (isinstance(disjunct, ast.BoolOp) and isinstance(disjunct.op, ast.And)):
            continue
        pairs: List[Tuple[str, str]] = []

        def _walk(current: ast.AST) -> None:
            if isinstance(current, ast.BoolOp) and isinstance(current.op, ast.And):
                for value in current.values:
                    _walk(value)
                return
            found = _col_eq_pairs(current)
            if found:
                pairs.extend(found)

        _walk(disjunct)
        if not pairs:
            continue
        grouped: Dict[str, List[str]] = {}
        for col, const in pins[index]:
            grouped.setdefault(col, []).append(const)
        combo_count = 1
        for consts in grouped.values():
            combo_count *= len(consts)
        if combo_count > _GUARD_COMBO_MAX:
            warnings.append("guard combination count {} exceeds limit; disjunct skipped".format(combo_count))
            continue
        guard_cols = sorted(grouped)
        for combo in _product(*(sorted(grouped[col]) for col in guard_cols)):
            guard_str = " AND ".join(
                "([{}] = {})".format(col, const) for col, const in zip(guard_cols, combo)
            )
            for (left_col, right_col) in pairs:
                for value in _common_values(left_col, right_col, parameters):
                    formatted = _format_domain_value(value)
                    if formatted is None:
                        continue
                    out.append("IF {} AND [{}] = {} THEN [{}] = {};".format(
                        guard_str, left_col, formatted, right_col, formatted))
    return out


def _split_branches_by_second_factor(bodies: List[ast.AST], columns: set,
                                      parameters: Optional[Dict[str, List[Any]]],
                                      warnings_note: List[str],
                                      max_line_len: int = 500) -> Optional[List[str]]:
    """把分组内的 And 支按后续判别因子递归拆分为嵌套 IF-AND 行。

    对所有支共有的前导相等比较逐级处理：
    - 单值因子：并入 IF 前缀（fixed），继续提取下一级；
    - 多值同列因子：按取值分区，每个分区递归处理剩余合取，
      直至单行 THEN 体不超过 max_line_len（叶子，深度上限 8）。
    未出现的分区取值以 FALSE 哨兵标记；恒真/恒假分区由调用方**直接省略**
    ——PICT 语法三条铁律（实测 rc=5 实证）：THEN 后必须是比较式（裸 True/False
    非法）、THEN 不得引用 IF 已约束参数（自反式非法）。省略区域由 Python
    后过滤兜底（"PICT 候选 + 约束二次过滤"架构的本来分工）。

    :param bodies: 一级分组剥离首因子后的 And 支列表
    :param columns: PICT 合法列集合
    :param parameters: 各列取值域
    :param warnings_note: 告警收集器（原地追加）
    :param max_line_len: 单行 THEN 体长度目标上限
    :return: 递归拆分后的标记行（__FIXED__ / __SPLIT__|cond|body）；不适用时 None
    """

    def render_or(nodes: List[ast.AST]) -> Optional[str]:
        probe = _translate_or_base(ast.BoolOp(op=ast.Or(), values=nodes), columns, warnings_note, parameters)
        if probe is None:
            return None
        return " OR ".join(part.rstrip(";") for part in probe)

    def recurse(working: List[ast.AST], depth: int) -> Optional[List[Tuple[str, str]]]:
        """递归分区。返回 [(条件增量, THEN 体)] 列表；体为 TRUE/FALSE 哨兵或表达式。"""
        joined = render_or(working)
        if joined is None:
            return None
        if len(joined) <= max_line_len or depth >= 8:
            # 叶子：短体直接返回（depth 上限时接受现状，避免无限递归）
            return [("", joined)]
        # 提取所有支共有的前导相等比较（每支首项须为「同列 == 常量」）
        candidate: Dict[Tuple[str, str], List[List[ast.AST]]] = {}
        for body in working:
            terms = body.values if (isinstance(body, ast.BoolOp) and isinstance(body.op, ast.And)) else [body]
            if not terms:
                return None
            first = terms[0]
            if not (isinstance(first, ast.Compare) and len(first.ops) == 1
                    and isinstance(first.ops[0], ast.Eq)):
                return None
            col2 = _operand_column(first.left)
            val2 = first.comparators[0]
            if col2 is None or not isinstance(val2, ast.Constant):
                return None
            candidate.setdefault((col2, repr(val2.value)), []).append(list(terms[1:]))
        cols_seen = {c for (c, _) in candidate}
        if len(cols_seen) != 1:
            return None
        split_col = next(iter(cols_seen))
        out: List[Tuple[str, str]] = []
        covered: set = set()
        for (c, v), rests in candidate.items():
            covered.add(v)
            rest_nodes = [ast.BoolOp(op=ast.And(), values=rest) if len(rest) > 1
                          else (rest[0] if rest else ast.Constant(value=True))
                          for rest in rests]
            # 全部剩余为恒真：该分区恒真
            if all(isinstance(n, ast.Constant) and n.value is True for n in rest_nodes):
                out.append(("[{}] = {}".format(split_col, _format_domain_value(ast.literal_eval(v))), "TRUE"))
                continue
            sub_result = recurse(rest_nodes, depth + 1)
            if sub_result is None:
                return None
            for cond_inc, body_text in sub_result:
                cond = "[{}] = {}".format(split_col, _format_domain_value(ast.literal_eval(v)))
                if cond_inc:
                    cond += " AND {}".format(cond_inc)
                out.append((cond, body_text))
        # 未出现的分区取值补恒假哨兵（由调用方省略，语义由后过滤兜底）
        for raw2 in (parameters or {}).get(split_col, []):
            if repr(raw2) in covered:
                continue
            fv2 = _format_domain_value(raw2)
            if fv2 is None:
                continue
            out.append(("[{}] = {}".format(split_col, fv2), "FALSE"))
        return out

    # 前导单值因子并入 __FIXED__ 前缀
    fixed_parts: List[str] = []
    working = list(bodies)
    for _ in range(8):
        joined_probe = render_or(working)
        if joined_probe is None:
            return None
        if len(joined_probe) <= max_line_len:
            return None
        candidate: Dict[Tuple[str, str], List[List[ast.AST]]] = {}
        ok = True
        for body in working:
            terms = body.values if (isinstance(body, ast.BoolOp) and isinstance(body.op, ast.And)) else [body]
            first = terms[0] if terms else None
            if not (isinstance(first, ast.Compare) and len(first.ops) == 1
                    and isinstance(first.ops[0], ast.Eq)):
                ok = False
                break
            col2 = _operand_column(first.left)
            val2 = first.comparators[0]
            if col2 is None or not isinstance(val2, ast.Constant):
                ok = False
                break
            candidate.setdefault((col2, repr(val2.value)), []).append(list(terms[1:]))
        if not ok:
            return None
        cols_seen = {c for (c, _) in candidate}
        if len(cols_seen) != 1:
            return None
        vals_seen = {v for (_, v) in candidate}
        if len(vals_seen) == 1:
            fv2 = _format_domain_value(ast.literal_eval(next(iter(vals_seen))))
            if fv2 is None:
                return None
            fixed_parts.append("[{}] = {}".format(next(iter(cols_seen)), fv2))
            working = [ast.BoolOp(op=ast.And(), values=rest) if len(rest) > 1
                       else (rest[0] if rest else ast.Constant(value=True))
                       for rest in next(iter(candidate.values()))]
            continue
        break
    else:
        return None
    result = recurse(working, 0)
    if result is None:
        return None
    lines: List[str] = []
    for cond, body_text in result:
        lines.append("__SPLIT__|{}|{}".format(cond, body_text))
    if fixed_parts:
        lines.insert(0, "__FIXED__|" + " AND ".join(fixed_parts))
    return lines


def _or_group_by_discriminator(node: ast.BoolOp, columns: set,
                               parameters: Optional[Dict[str, List[Any]]] = None,
                               max_disjuncts: int = 20,
                               warnings: Optional[List[str]] = None) -> Optional[List[str]]:
    """超大顶层 OR 的判别因子分组改写。

    背景（gmmV5 实证）：dtype 组合大表翻译为单行 17,247 字符 / 102 个析取支，
    PICT 对每个候选行整式求值 102 支，是 60s 超时的主因。所有支的首合取项
    都是同一因子的相等比较（本例 x.dtype），按其取值分组改写为
    `IF [因子] = V THEN ( (组内支1) OR (组内支2) ... );`，每组支数大幅下降。
    组内 THEN 仍超长时由 _split_branches_by_second_factor 递归拆分。
    恒真/恒假分区直接省略（PICT 语法限制，违规区域由后过滤兜底）。
    泛化性（2026-11-16 全量普查）：137 算子 / 2,080 条约束中，18 条大 OR
    （8 个量化类算子）形态假设 100% 命中；形态不匹配时返回 None 安全回退。

    :param node: 顶层 OR 的 ast.BoolOp 节点
    :param columns: PICT 合法列集合
    :param parameters: 各列取值域（列名 -> 值列表）
    :param max_disjuncts: 分组触发的支数阈值，默认 20
    :param warnings: 告警收集器（原地追加）
    :return: 改写后的 PICT 约束行；不满足分组条件时 None，调用方保持原翻译。
    """
    if len(node.values) <= max_disjuncts:
        return None
    # 收集每支首合取项的因子相等比较（因子 == 常量）
    groups: Dict[Tuple[str, str], List[ast.AST]] = {}
    for v in node.values:
        terms = v.values if (isinstance(v, ast.BoolOp) and isinstance(v.op, ast.And)) else [v]
        if not terms:
            return None
        first = terms[0]
        if not (isinstance(first, ast.Compare) and len(first.ops) == 1
                and isinstance(first.ops[0], ast.Eq)):
            return None
        col = _operand_column(first.left)
        val = first.comparators[0]
        if col is None or not isinstance(val, ast.Constant):
            return None
        # 剥离首项后的剩余合取子式；单支仅剩首项时以 True 占位
        if len(terms) > 2:
            body = ast.BoolOp(op=ast.And(), values=list(terms[1:]))
        elif len(terms) == 2:
            body = terms[1]
        else:
            body = ast.Constant(value=True)
        groups.setdefault((col, repr(val.value)), []).append(body)
    # 分组数须 >= 2（单组无分区意义）且每组仍为可翻译结构
    if len(groups) < 2:
        return None
    warnings_note: List[str] = []
    lines: List[str] = []
    for (col, val_repr), bodies in groups.items():
        if len(bodies) == 1 and isinstance(bodies[0], ast.Constant) and bodies[0].value is True:
            # 恒真分区无信息量，不生成 PICT 行（自反式同样被 PICT 拒绝，
            # 2026-11-16 实证；省略后该区域不受约束，语义无损）
            continue
        fv = _format_domain_value(ast.literal_eval(val_repr))
        if fv is None:
            return None
        # 递归拆分：THEN 内 Or 仍超长时按后续判别因子逐级再分区（嵌套 IF-AND）
        sub_lines = _split_branches_by_second_factor(bodies, columns, parameters, warnings_note)
        if sub_lines is not None:
            fixed_cond = ""
            for split_line in sub_lines:
                if split_line.startswith("__FIXED__|"):
                    # 所有支共有的单值前导因子：并入每条 IF 条件
                    fixed_cond = split_line[len("__FIXED__|"):]
                    continue
                # 形态 __SPLIT__|cond_inc|body → IF [一级]=V [AND fixed] AND cond_inc THEN body;
                payload = split_line[len("__SPLIT__"):]
                _, cond_inc, body = payload.split("|", 2)
                body = body.strip()
                cond = "[{}] = {}".format(col, fv)
                if fixed_cond:
                    cond += " AND {}".format(fixed_cond)
                if cond_inc:
                    cond += " AND {}".format(cond_inc)
                if body == "FALSE":
                    # 恒假分区（未出现的取值区域）不生成 PICT 行——自反式
                    # THEN [x] <> [x] 被 PICT 拒绝（THEN 不得引用 IF 已约束参数，
                    # 2026-11-16 实证 rc=5 十八轮全在剔除该形态）。省略后 PICT
                    # 模型对该区域宽松，违规组合由 Python 后过滤兜底。
                    continue
                elif body == "TRUE":
                    # 恒真分区：约束本身无信息（该区域恒满足），同样省略
                    continue
                elif body:
                    lines.append("IF {} THEN {};".format(cond, body))
                else:
                    return None
            continue
        inner = _translate_or_base(ast.BoolOp(op=ast.Or(), values=bodies), columns, warnings_note, parameters)
        if inner is None:
            return None
        lines.append("IF [{}] = {} THEN {};".format(col, fv, " OR ".join(
            part.rstrip(";") for part in inner)))
    if warnings is not None:
        warnings.extend(warnings_note)
    return lines


def _translate_or(node: ast.BoolOp, columns: set, warnings: List[str],
                  parameters: Optional[Dict[str, List[Any]]] = None) -> Optional[List[str]]:
    """``_translate_or_base`` 的外层包装：在既有翻译结果之上追加守卫式跨参等式展开行。

    返回值 = 基函数结果 + ``_guarded_cross_eq_lines`` 产出的守卫行；守卫展开抛异常时
    只记录告警、保持基函数行为不变。

    示例：``(groupType.range_value == -1 and x.length == weight.length) or (groupType.range_value == 0)``
          -> 基函数的 OR 行 + ``IF ([groupType_range_value] = -1) AND [x_length] = 128 THEN [weight_length] = 128;``

    :param node: 顶层 OR 布尔节点
    :param columns: PICT 合法列集合
    :param warnings: 告警收集器（原地追加）
    :param parameters: 各列取值域
    :return: 合并后的 PICT 约束行；两者皆空时返回 ``None``
    """
    # M2：超大 OR 先尝试判别因子分组改写（降低 PICT 单约束求值代价）
    grouped = _or_group_by_discriminator(node, columns, parameters)
    if grouped is not None:
        return grouped
    base = _translate_or_base(node, columns, warnings, parameters)
    extra: List[str] = []
    try:
        extra = _guarded_cross_eq_lines(node, columns, warnings, parameters)
    except Exception as exc:  # 守卫展开失败不改动基函数结果，仅记录告警
        warnings.append("guarded cross-eq expansion failed: {}".format(exc))
    if base is None and not extra:
        return None
    return (base or []) + extra


def _translate_anyall(node: ast.Call, columns: set, warnings: List[str],
                      parameters: Optional[Dict[str, List[Any]]] = None) -> Optional[List[str]]:
    func = node.func
    if not isinstance(func, ast.Name) or func.id not in ("any", "all"):
        warnings.append("unsupported function call '{}'".format(getattr(func, "id", "?")))
        return None
    if not node.args or not isinstance(node.args[0], (ast.List, ast.Tuple)):
        return None
    parts = []
    for elem in node.args[0].elts:
        p = _translate_relation(elem, columns, warnings, parameters)
        if p is None:
            return None
        parts.append("({})".format(p))
    sep = " OR " if func.id == "any" else " AND "
    return ["({});".format(sep.join(parts))]


def _is_relational_ast(node: ast.AST) -> bool:
    return isinstance(node, (ast.Compare, ast.BoolOp)) or (
            isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not)) or isinstance(node, ast.Call)


def _translate_compare_expr(node: ast.Compare, columns: set, warnings: List[str],
                            parameters: Optional[Dict[str, List[Any]]] = None) -> Optional[List[str]]:
    """把比较表达式翻译为 0..n 条 PICT 约束行（含跨参数相等展开）。"""
    parameters = parameters or {}
    # 链式比较 `a op b op c`：拆成相邻两两比较（AND 语义）
    if len(node.ops) > 1:
        operands = [node.left] + list(node.comparators)
        lines: List[str] = []
        for i, op in enumerate(node.ops):
            sub = ast.Compare(left=operands[i], ops=[op], comparators=[operands[i + 1]])
            sub_lines = _translate_compare_expr(sub, columns, warnings, parameters)
            if sub_lines is None:
                return None
            lines.extend(sub_lines)
        return lines
    op = node.ops[0]
    left_col = _operand_column(node.left)
    right_col = _operand_column(node.comparators[0])
    # 跨参数比较：两边都是列引用，能写就写成 PICT 自带的两列比较
    if left_col is not None and right_col is not None:
        native = _native_cross_comparison(left_col, op, right_col, columns, parameters)
        if native is not None:
            return ["({});".format(native)]
        if isinstance(op, ast.Eq):
            return _expand_cross_equality(left_col, right_col, parameters, warnings)
        warnings.append(
            "cross-parameter comparison '[{}] {} [{}]' not expressible in PICT".format(
                left_col, _PICT_CMP.get(type(op), "?"), right_col))
        return None
    # 等价/蕴含：Eq/NotEq 且两边都是关系表达式
    if isinstance(op, (ast.Eq, ast.NotEq)) \
            and _is_relational_ast(node.left) and _is_relational_ast(node.comparators[0]):
        left_rel = _translate_relation(node.left, columns, warnings, parameters)
        right_rel = _translate_relation(node.comparators[0], columns, warnings, parameters)
        if left_rel is not None and right_rel is not None:
            if isinstance(op, ast.Eq):
                return ["IF ({}) THEN ({});".format(left_rel, right_rel),
                        "IF ({}) THEN ({});".format(right_rel, left_rel)]
            return ["IF ({}) THEN (NOT ({}));".format(left_rel, right_rel),
                    "IF ({}) THEN (NOT ({}));".format(right_rel, left_rel)]
        return None
    # 普通关系（含 In/NotIn、常量比较）
    r = _translate_compare(node, columns, warnings, parameters)
    return ["({});".format(r)] if r is not None else None


def _translate_and_term(node: ast.AST, columns: set, warnings: List[str],
                        parameters: Optional[Dict[str, List[Any]]] = None) -> Optional[List[str]]:
    """翻译 AND 的单个子项为 0..n 条约束行。"""
    if isinstance(node, ast.Compare):
        return _translate_compare_expr(node, columns, warnings, parameters)
    if isinstance(node, ast.BoolOp):
        return _translate_expr(node, columns, warnings, parameters)
    if isinstance(node, ast.Call):
        return _translate_anyall(node, columns, warnings, parameters)
    r = _translate_relation(node, columns, warnings, parameters)
    return ["({});".format(r)] if r is not None else None


def _negate(node: ast.AST) -> Optional[ast.AST]:
    """AST 级取反规范化（德摩根），供顶层 NOT 翻译使用。

    not(a and b) -> or(not a, not b)；not(a or b) -> and(not a, not b)；
    not(x == v) -> x != v；not(x != v) -> x == v；
    not(x in [...]) -> x not in [...]；not(x not in [...]) -> x in [...]；
    not not a -> a；不等号翻转 < <-> >=、> <-> <=。
    不可规范化的形态（函数调用取反等）返回 None，调用方维持旧行为。

    :param node: 待取反的子表达式 AST 节点
    :return: 取反后的等价 AST 节点；不可规范化时 None
    """
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
        return node.operand
    if isinstance(node, ast.BoolOp):
        flip = ast.Or if isinstance(node.op, ast.And) else ast.And
        neg_values = [_negate(v) for v in node.values]
        if any(nv is None for nv in neg_values):
            return None
        return ast.BoolOp(op=flip(), values=neg_values)
    if isinstance(node, ast.Compare) and len(node.ops) == 1:
        left, op, right = node.left, node.ops[0], node.comparators[0]
        if isinstance(op, ast.Eq):
            return ast.Compare(left=left, ops=[ast.NotEq()], comparators=[right])
        if isinstance(op, ast.NotEq):
            return ast.Compare(left=left, ops=[ast.Eq()], comparators=[right])
        if isinstance(op, ast.In):
            return ast.Compare(left=left, ops=[ast.NotIn()], comparators=[right])
        if isinstance(op, ast.NotIn):
            return ast.Compare(left=left, ops=[ast.In()], comparators=[right])
        if isinstance(op, (ast.Lt, ast.LtE, ast.Gt, ast.GtE)):
            flip_map = {ast.Lt: ast.GtE, ast.LtE: ast.Gt, ast.Gt: ast.LtE, ast.GtE: ast.Lt}
            return ast.Compare(left=left, ops=[flip_map[type(op)]()], comparators=[right])
    return None


def _translate_expr(node: ast.AST, columns: set, warnings: List[str],
                    parameters: Optional[Dict[str, List[Any]]] = None) -> Optional[List[str]]:
    """把一条 Python 约束表达式翻译为 0..n 条 PICT 约束行（均已带分号）。"""
    if isinstance(node, ast.IfExp):
        return _collect_ternary(node, [], columns, warnings, parameters)
    if isinstance(node, ast.Compare):
        return _translate_compare_expr(node, columns, warnings, parameters)
    if isinstance(node, ast.BoolOp):
        if isinstance(node.op, ast.Or):
            return _translate_or(node, columns, warnings, parameters)
        # And：拆分为多条独立约束（PICT 多条约束之间为 AND 语义）
        lines: List[str] = []
        for v in node.values:
            sub = _translate_and_term(v, columns, warnings, parameters)
            if sub is None:
                warnings.append("dropped untranslatable AND sub-term")
                continue
            lines.extend(sub)
        return lines or None
    if isinstance(node, ast.Call):
        return _translate_anyall(node, columns, warnings, parameters)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
        # M3：德摩根规范化后再走常规翻译（gmmV5 的 3 条 not(...) 维度规则由此找回）；
        # 不可规范化形态维持原行为（告警 + None）
        normalized = _negate(node.operand)
        if normalized is not None:
            return _translate_expr(normalized, columns, warnings, parameters)
        warnings.append("top-level NOT cannot be expressed as a bare PICT constraint")
        return None
    if isinstance(node, ast.Constant):
        if node.value is True:
            return []
        warnings.append("constant-only constraint unsupported")
        return None
    warnings.append("unsupported constraint expression")
    return None


# ---- max()/min() 的比较、带算术的比较 ----------------------------------------- #

# 直接参与比较的「参数.属性」最多 3 个（4 个 PICT 会崩溃），其余参数按取值算成常数；
_MAX_MIN_COL_ARGS = 3
# 按取值展开的组合数上限如下，键是直接参与比较的「参数.属性」个数
_MAX_MIN_COMBOS = {3: 1, 2: 8, 1: 64, 0: 512}


def _max_min_func(node: ast.AST) -> Optional[str]:
    """node 是 max(...)/min(...) 调用时返回函数名。"""
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.args and not node.keywords \
            and node.func.id in ("max", "min"):
        return node.func.id
    return None


def _has_arith(node: ast.AST) -> bool:
    """式中是否有加减乘除、取模，或对式子取负号（负数常数不算）。"""
    return any(isinstance(s, ast.BinOp) or (isinstance(s, ast.UnaryOp) and isinstance(s.op, (ast.USub, ast.UAdd))
                                             and not isinstance(s.operand, ast.Constant))
               for s in ast.walk(node))


def _wrap_arith(node: ast.AST) -> ast.AST:
    """把比较里带算术、又不是 max()/min() 的一边包成 max(n)，让它按 max()/min() 的比较改写。"""

    class Wrap(ast.NodeTransformer):
        def visit_Compare(self, compare: ast.Compare) -> ast.AST:
            if not any(type(op) in _PICT_CMP for op in compare.ops):
                return compare
            # 只包这一层比较的两边，不进入两边的内部
            operands = [n if _max_min_func(n) is not None or not _has_arith(n)
                        else ast.Call(func=ast.Name(id="max"), args=[n], keywords=[])
                        for n in [compare.left] + list(compare.comparators)]
            return ast.Compare(left=operands[0], ops=compare.ops, comparators=operands[1:])

    return ast.fix_missing_locations(Wrap().visit(node))


def _is_max_min_compare(node: ast.AST) -> bool:
    """是否为含 max()/min() 的比较（比较符限 = != < <= > >=）。"""
    if not isinstance(node, ast.Compare):
        return False
    operands = [node.left] + list(node.comparators)
    return any(type(op) in _PICT_CMP and (_max_min_func(a) or _max_min_func(b))
               for a, op, b in zip(operands, node.ops, operands[1:]))


def _has_max_min_compare(node: ast.AST) -> bool:
    """表达式里是否有 max()/min() 的比较。"""
    return any(_is_max_min_compare(sub) for sub in ast.walk(node))


def _is_bool(node: ast.AST, value: bool) -> bool:
    return isinstance(node, ast.Constant) and node.value is value


def _bool_node(items: List[ast.AST], is_and: bool = True) -> ast.AST:
    """合成「全部成立」或「至少一个成立」(is_and=False)；不影响结果的常数项去掉，只剩一项时直接返回它。"""
    items = [item for item in items if not _is_bool(item, is_and)]
    if len(items) == 1:
        return items[0]
    if not items or any(isinstance(item, ast.Constant) for item in items):
        return ast.Constant(value=not is_and if items else is_and)
    return ast.BoolOp(op=ast.And() if is_and else ast.Or(), values=items)


def _require_if(cond: ast.AST, items: List[ast.AST]) -> List[ast.AST]:
    """「cond 成立时这些式子都要成立」拆成若干项；其中有恒假项时只留一条：cond 不能成立。"""
    items = [item for item in items if not _is_bool(item, True)]
    false = any(_is_bool(item, False) for item in items)
    if isinstance(cond, ast.Constant):          # 没有条件：直接要求；条件恒假：什么都不用要求
        return [] if false or not cond.value else items
    if false:
        return [cond.operand if isinstance(cond, ast.UnaryOp) else ast.UnaryOp(op=ast.Not(), operand=cond)]
    return [ast.IfExp(test=cond, body=item, orelse=ast.Constant(value=True)) for item in items]


def _expand_max_min(node: ast.Compare, parameters: Optional[Dict[str, List[Any]]],
                    conds: List[ast.AST]) -> Optional[List[ast.AST]]:
    """把「某项与 max()/min() 相比」改写成等价的若干项（全部成立）；超出 PICT 承受能力时返回 None。

    常数和「参数.属性」直接参与比较；其余的式子（算术、三元、嵌套的 max()/min()）按它引用的列的候选值
    逐个组合算成常数，每个组合带条件 ``[列] = 值``。conds 是外层条件，和它一起放进 IF。
    """
    parameters = parameters or {}
    op, left, call = type(node.ops[0]), node.left, node.comparators[0]
    if _max_min_func(left) and not _max_min_func(call):
        left, call, op = call, left, _PICT_CMP_INVERT[op]        # max()/min() 在左边：两边对调，比较符反向
    func = _max_min_func(call)

    def is_plain(n: ast.AST) -> bool:
        return isinstance(n, ast.Constant) or _operand_column(n) is not None

    # 算术、三元等式子里的列要按候选值逐个取值才能算成常数
    enum_cols = list(dict.fromkeys(
        _operand_column(sub) for n in [left] + list(call.args) if not is_plain(n)
        for sub in ast.walk(n) if _operand_column(sub)))
    # 直接参与比较的「参数.属性」只留前 3 个，多出来的也按候选值取值
    kept = [col for col in dict.fromkeys(_operand_column(n) for n in call.args if isinstance(n, ast.Attribute))
            if col not in enum_cols]
    enum_cols += kept[_MAX_MIN_COL_ARGS:]
    domains = [parameters.get(col) or [] for col in enum_cols]
    if any(not values for values in domains) or math.prod(len(values) for values in domains) > \
            _MAX_MIN_COMBOS[min(len(kept), _MAX_MIN_COL_ARGS)]:
        return None
    node_of = {_operand_column(sub): sub for sub in ast.walk(node) if _operand_column(sub)}
    evaluator = ConstraintEvaluator()      # 项目的约束求值器，和出表后的逐行检查是同一个

    def compare(op: type, a: ast.AST, b: ast.AST) -> ast.AST:
        """两项比较；两边都是常数或同一列时，结果与取值无关，直接算出来。"""
        if isinstance(a, ast.Attribute) and _operand_column(a) == _operand_column(b):
            a = b = ast.Constant(value=1)
        if isinstance(a, ast.Constant) and isinstance(b, ast.Constant):
            return ast.Constant(value=evaluator.compare(op(), a.value, b.value))
        return ast.Compare(left=a, ops=[op()], comparators=[b])

    def resolved(n: ast.AST) -> ast.AST:
        """常数和没被取值的「参数.属性」原样保留，其余用当前取值算成常数。"""
        if is_plain(n) and _operand_column(n) not in enum_cols:
            return n
        if _max_min_func(n) and len(n.args) == 1:          # 只有一个参数的 max()/min() 就是这个参数本身
            n = n.args[0]
        value = evaluator.visit(n)
        if not isinstance(value, (bool, int, float, str)):
            raise ValueError("not a constant: {!r}".format(value))
        return ast.Constant(value=value)

    def decide(x: ast.AST, items: List[ast.AST]) -> List[ast.AST]:
        """取值代进去以后，这个比较写成若干项。"""
        # 常数只留一个（max 留最大的，min 留最小的）；同一个「参数.属性」写了两遍也只留一个
        constants = [item.value for item in items if isinstance(item, ast.Constant)]
        items = list({_operand_column(item): item for item in items if isinstance(item, ast.Attribute)}.values())
        if constants:
            items.append(ast.Constant(value=(max if func == "max" else min)(constants)))

        if op in (ast.Eq, ast.NotEq):
            def pick(i: int) -> List[ast.AST]:
                """X == max(A, B, ...)：A 不小于其余时就是 X == A，否则在其余参数里接着挑最大的。"""
                head, rest = compare(op, x, items[i]), items[i + 1:]
                if not rest:
                    return [head]
                cond = _bool_node([compare(ast.GtE if func == "max" else ast.LtE, items[i], other) for other in rest])
                return _require_if(cond, [head]) + _require_if(ast.UnaryOp(op=ast.Not(), operand=cond), pick(i + 1))
            return pick(0)
        if (func == "max") == (op in (ast.Gt, ast.GtE)):
            return [compare(op, x, item) for item in items]             # X >= max(A, B) 即 X >= A 且 X >= B
        return [_bool_node([compare(op, x, item) for item in items], is_and=False)]   # X < max(A, B) 即 X < A 或 X < B

    terms: List[ast.AST] = []
    undecided = 0
    for values in _product(*domains):
        evaluator.context = {}                 # 取值上下文：{参数: {属性: 取值}}
        for col, value in zip(enum_cols, values):
            evaluator.context.setdefault(node_of[col].value.id, {})[node_of[col].attr] = value
        try:
            x = resolved(left)
            new = decide(x, [resolved(arg) for arg in call.args])
        except Exception:
            undecided += 1       # 这个组合算不出来（例如除数为 0、取值是 None）：不写行，留给出表后的逐行检查
            continue
        here = conds + [ast.Compare(left=node_of[col], ops=[ast.Eq()], comparators=[ast.Constant(value=v)])
                        for col, v in zip(enum_cols, values)]
        if not here and any(_is_bool(item, False) for item in new):
            return None           # 整条恒假：没法写进 PICT
        terms += _require_if(_bool_node(here), new)    # 某个组合下恒假时，这里变成「这些条件不能同时成立」
    # 每个组合都算不出来：没法改写
    return None if undecided == math.prod(len(values) for values in domains) else terms


def _max_min_terms(node: ast.AST, parameters: Optional[Dict[str, List[Any]]],
                   conds: List[ast.AST]) -> Optional[List[ast.AST]]:
    """把表达式改写成若干项（全部成立）；没有可改写的 max()/min() 或算术比较时返回 None。

    conds 是外层条件（所在三元的条件成立、所在 or 的其余分支不成立）：改写出来的项只在
    这些条件都成立时才要求。
    """
    if isinstance(node, ast.Compare):
        if len(node.ops) == 1:
            return _expand_max_min(node, parameters, conds) if _is_max_min_compare(node) else None
        operands = [node.left] + list(node.comparators)          # 链式比较：拆成两两比较，按「全部成立」处理
        node = ast.BoolOp(op=ast.And(), values=[ast.Compare(left=a, ops=[op], comparators=[b])
                                                for a, op, b in zip(operands, node.ops, operands[1:])])
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
        negated = _negate(node.operand)        # 先取反再改写，例如 not (X == max(a, b)) -> X != max(a, b)
        return None if negated is None else _max_min_terms(negated, parameters, conds)
    if isinstance(node, ast.BoolOp) and isinstance(node.op, ast.And):
        # and：带比较的项各自改写；其余项在顶层照常翻译，在三元、or 里面则作为条件带上
        plain = [value for value in node.values if not _has_max_min_compare(value)]
        if len(plain) == len(node.values):
            return None
        terms = []
        for value in node.values:
            if value in plain:
                terms += _require_if(_bool_node(conds), [value])
                continue
            part = _max_min_terms(value, parameters, conds + [_bool_node(plain)] if plain and conds else conds)
            # 改写不了的项照常翻译，翻译不了就丢掉，不影响其他项
            terms += part if part else _require_if(_bool_node(conds), [value])
        return terms
    # or：其余分支都不成立时，这一支才必须成立；三元：条件成立时要求一个分支，不成立时要求另一个分支
    if isinstance(node, ast.BoolOp) and isinstance(node.op, ast.Or):
        branches = [(value, [v for j, v in enumerate(node.values) if j != i]) for i, value in enumerate(node.values)]
    elif isinstance(node, ast.IfExp):
        branches = [(node.body, [ast.UnaryOp(op=ast.Not(), operand=node.test)]), (node.orelse, [node.test])]
    else:
        return None
    terms = []
    for branch, others in branches:
        if not _has_max_min_compare(branch) and not isinstance(node, ast.IfExp):
            continue                      # or 的这一支不要求成立
        rest = _negate(others[0] if len(others) == 1 else ast.BoolOp(op=ast.Or(), values=others))
        if rest is None or any(_has_max_min_compare(o) for o in others):    # 其余分支里也有 max()/min() 的比较，没法取反
            return None
        # 三元里不含 max()/min() 比较的分支，在其余条件下也必须成立
        part = _max_min_terms(branch, parameters, conds + [rest]) if _has_max_min_compare(branch) \
            else _require_if(_bool_node(conds + [rest]), [branch])
        if part is None:
            return None
        terms += part
    return terms or None


# ---- 稀疏析取判定（origin/main: 81023a5）------------------------------------------- #
_SPARSE_MIN_BRANCHES = 20            # 只有支数 >= 20 的析取才进入候选池
_SPARSE_DENSITY_THRESHOLD = 1e-4     # 主判据：允许密度低于该值 -> PICT 基本命中不了
_SPARSE_FALLBACK_MIN_COLUMNS = 10    # 备用判据（拿不到值域时）：引用列数
_SPARSE_FALLBACK_MIN_CMP_PER_BRANCH = 8.0  # 备用判据：每支的原子比较数


def sparse_disjunction_metrics(expr, domains: Optional[Dict[str, int]] = None):
    """统计一条约束里「最大析取」的规模指标，用于判定 PICT 是否可能解动。

    标定依据（2026-12-07，13 份 test_data + 24 份 domain_data 全量普查，只有 2 条命中候选池）：
      A dtype 组合表 : 103 支 / 6 列 / 4.7 比较每支 / 密度 1.43e-2 -> PICT 实测**收敛**
      B 多列白名单表 :  26 支 / 16 列 / 11.7 比较每支 / 密度 2.09e-6 -> PICT 实测**单条即超时**
    两者密度相差约 6,800 倍，阈值 1e-4 位于其间（距 A 143 倍、距 B 48 倍余量）。

    :param expr: 约束表达式文本
    :param domains: {列名: 取值数}，用于精确密度；缺列时密度为 None
    :return: dict(branches, columns, comparisons, cmp_per_branch, density) 或 None（不是大 Or）
    """
    try:
        body = ExpressionPreprocessor.parse_expression(expr)
    except SyntaxError:
        return None
    best = None
    for node in ast.walk(body):
        if not (isinstance(node, ast.BoolOp) and isinstance(node.op, ast.Or)):
            continue
        branches = len(node.values)
        if branches < _SPARSE_MIN_BRANCHES:
            continue
        columns: List[str] = []
        comparisons = 0
        for sub in ast.walk(node):
            if not isinstance(sub, ast.Compare):
                continue
            comparisons += 1
            left = getattr(sub, "left", None)
            if isinstance(left, ast.Attribute) and isinstance(left.value, ast.Name):
                column = left.value.id + "_" + left.attr
                if column not in columns:
                    columns.append(column)
        product = 1
        unknown = 0
        for column in columns:
            size = (domains or {}).get(column)
            if size:
                product *= size
            else:
                unknown += 1
        density = None
        if unknown == 0 and product > 1:
            density = branches / product
        candidate = {
            "branches": branches,
            "columns": len(columns),
            "comparisons": comparisons,
            "cmp_per_branch": comparisons / branches,
            "density": density,
        }
        if best is None or candidate["branches"] > best["branches"]:
            best = candidate
    return best


def pict_unsolvable_reason(expr, domains: Optional[Dict[str, int]] = None) -> Optional[str]:
    """该约束是否「PICT 表达/求解不了」；命中时返回原因字符串（用于日志与记账）。"""
    metrics = sparse_disjunction_metrics(expr, domains)
    if metrics is None:
        return None
    if metrics["density"] is not None and metrics["density"] < _SPARSE_DENSITY_THRESHOLD:
        return "sparse_disjunction(density={:.2e},branches={},columns={})".format(
            metrics["density"], metrics["branches"], metrics["columns"])
    if (metrics["columns"] >= _SPARSE_FALLBACK_MIN_COLUMNS
            and metrics["cmp_per_branch"] >= _SPARSE_FALLBACK_MIN_CMP_PER_BRANCH):
        return "sparse_disjunction(fallback:columns={},cmp_per_branch={:.1f},branches={})".format(
            metrics["columns"], metrics["cmp_per_branch"], metrics["branches"])
    return None



def _translate_constraint(expr: str, columns: set,
                          parameters: Optional[Dict[str, List[Any]]] = None,
                          param_names=None, rewrite_arithmetic: bool = True) -> Tuple[Optional[str], List[str]]:
    """翻译单条约束；返回 (pict_text 或 None, warnings)。None 表示应剔除。

    ``rewrite_arithmetic`` 为假时，带算术的比较不做改写。
    ``param_names`` 为真实参数名清单：若参数名是 Python 关键字（如 ``from``），
    先在文本层转义为 ``from_`` 通过 ast.parse，再还原 AST 名称，下游列名仍按
    真实参数名（``from_range_value``）生成。
    """
    warnings: List[str] = []
    if not isinstance(expr, str) or not expr.strip():
        return None, ["empty constraint"]
    try:
        tree = ExpressionPreprocessor.parse_expression(expr, param_names)
    except SyntaxError as exc:
        return None, ["python syntax error: {}".format(exc)]
    original, node = tree.body, tree.body
    if rewrite_arithmetic and _has_arith(node):
        # 比较的一方带算术：包成只有一个参数的 max()，和 max()/min() 的比较用同一个办法改写
        node = _wrap_arith(node)
    lines = None
    if _has_max_min_compare(node):
        # 有 max()/min() 的比较：先改写成只用两列比较的若干项，逐项翻译（翻译不了的项按 and 的原规则丢掉）
        terms = _max_min_terms(node, parameters, [])
        if terms is not None:
            parts = [_translate_expr(term, columns, warnings, parameters) for term in terms]
            if not terms or any(part is not None for part in parts):
                lines = [line for part in parts if part for line in part]
        if lines is None:
            # 超出 PICT 承受能力，或这个位置没法改写：按原表达式处理
            warnings.append("comparison with max()/min() or arithmetic not rewritten: "
                            "too large for PICT or not expressible")
    if lines is None:
        lines = _translate_expr(original, columns, warnings, parameters)
    if lines is None:
        return None, warnings
    if not lines:
        return "", warnings
    return "\n".join(lines), warnings


# --------------------------------------------------------------------------- #
# PICT 输入转换（domain_data dict -> model txt）
# --------------------------------------------------------------------------- #

def convert_domain_json_to_pict_model(operator_name: str,
                                      domain_data: Dict,
                                      output_txt_path: Optional[str] = None,
                                      ) -> PictModel:
    """把 domain_data dict 直接转换为 PICT 可接受的 model txt。

    输入格式：{ "parameters": {param: {attr: [values]}}, "constraints": [expr, ...] }。
    参数被展平为 {param}_{attr} 列；为保证 model.txt 绝对合法：
    - 空值域属性 / 非标量取值（null、list 等）被剔除，剔除后为空的列整体跳过；
    - 字符串值不加引号（PICT 值列表中的引号会被当作值的一部分）；
    - 约束经 AST 尽力翻译为合法 PICT 语法，无法翻译的约束原地剔除并记录 warning。

    保存位置由 output_txt_path 指定。
    """

    raw_parameters = domain_data.get("parameters")
    if not isinstance(raw_parameters, dict):
        raise ValueError("'{}' has no 'parameters' dict".format(operator_name))

    parameters: Dict[str, List[Any]] = {}
    typed_domains: Dict[str, List[Any]] = {}
    col_map: Dict[str, Tuple[str, str]] = {}
    columns: List[str] = []
    warnings: List[str] = []
    token_map: Dict[str, Dict[str, Any]] = {}

    for param, attrs in raw_parameters.items():
        if not isinstance(attrs, dict):
            warnings.append("parameter '{}' attributes is not a dict, skipped".format(param))
            continue
        for attr, attribute_values in attrs.items():
            if not isinstance(attribute_values, list):
                continue
            pict_column_name = "{}_{}".format(param, attr)
            column_typed_values: List[Any] = []
            column_token_values: List[str] = []
            for raw_value in attribute_values:
                pict_token = encode_pict_value(raw_value, pict_column_name, token_map)
                if pict_token is None:
                    if raw_value is not None:
                        warnings.append(
                            "non-scalar value skipped in {}.{}: {}".format(param, attr, repr(raw_value)[:60]))
                    continue
                if pict_token not in column_token_values:
                    column_token_values.append(pict_token)
                    column_typed_values.append(raw_value)
            if column_token_values:
                parameters[pict_column_name] = column_token_values
                typed_domains[pict_column_name] = column_typed_values
                col_map[pict_column_name] = (param, attr)
                columns.append(pict_column_name)
            else:
                warnings.append("empty column skipped: {}".format(pict_column_name))

    constraints = domain_data.get("constraints")
    if not isinstance(constraints, list):
        constraints = []
    constraints = [c for c in constraints if isinstance(c, str)]

    pict_constraints: List[str] = []
    dropped_constraints: List[str] = []
    unsolvable_constraints: List[str] = []
    constraint_map: Dict[str, List[str]] = {}
    lines_without_arithmetic: List[str] = []
    col_set = set(columns)
    param_names = list(raw_parameters.keys())
    # 列名 -> 取值数：密度判据用（parameters 是展平后的 {列: token 列表}）
    column_domain_sizes = {
        name: len(values) for name, values in (parameters or {}).items() if isinstance(values, list)
    }
    for c in constraints:
        # 稀疏大析取：PICT 表达得出来但搜索命中不了（实测 26 支 / 16 列 / 密度 2e-6 -> 30 s 超时）。
        # 这类约束不进模型，改由 Z3 逐 case 保证（Z3 拿的是全量 constraints_in_parameters）。
        unsolvable_reason = pict_unsolvable_reason(c, column_domain_sizes)
        if unsolvable_reason:
            unsolvable_constraints.append(c)
            warnings.append(
                "pict-unsolvable constraint excluded from model ({}): {}".format(
                    unsolvable_reason, c[:80]))
            logger.warning(
                "operator=%s PICT cannot solve this constraint reliably, excluded from model "
                "(enforced by Z3 instead): %r | %s",
                operator_name, c[:120], unsolvable_reason)
            continue
        translated, ws = _translate_constraint(c, col_set, typed_domains, param_names)
        if translated is None:
            dropped_constraints.append(c)
            warnings.extend(ws or ["untranslatable constraint dropped: {}".format(c[:80])])
            # 翻译失败不再静默——WARNING 级日志留痕，便于排查
            # “约束缺席导致 PICT 生成大量非法组合”类问题
            logger.warning(
                "operator=%s PICT constraint translation failed, dropped (this may cause "
                "post-filter to kill many rows). constraint=%r warnings=%s",
                operator_name, c, ws or ["no specific reason"])
        elif translated:
            pict_lines = [line for line in translated.splitlines() if line.strip()]
            constraint_map[c] = pict_lines
            pict_constraints.extend(pict_lines)
            without_arith, _ = _translate_constraint(c, col_set, typed_domains, param_names, False)
            lines_without_arithmetic += (without_arith or "").splitlines()
            logger.info("[pict-translate] MAPPED  : %s || -> %d pict line(s)", c, len(pict_lines))
            for line in pict_lines:
                logger.info("[pict-translate]    ->   : %s", line)
            if ws:
                # 部分子项没翻出来（其余照常进模型）：原先只有 INFO 行，排查时看不出「这条约束有损失」
                logger.warning(
                    "operator=%s PICT constraint translated with loss (some sub-terms are not in the model). "
                    "constraint=%r warnings=%s",
                    operator_name, c, ws)
        else:
            # translated == ""：恒真约束（如化简后为 True），0 行，不进 model
            constraint_map[c] = []
            logger.info("[pict-translate] VACUOUS : %s || -> 0 pict line(s) (always-true)", c)

    model_text = _build_model_text(parameters, pict_constraints)

    if output_txt_path:
        out = os.path.abspath(output_txt_path)
        parent = os.path.dirname(out)
        if parent:
            os.makedirs(parent, exist_ok=True)
        with open(out, "w", encoding="utf-8") as f:
            f.write(model_text)
        logger.info("wrote PICT model (%d columns, %d constraints, %d dropped) -> %s",
                    len(columns), len(pict_constraints), len(dropped_constraints), out)

    return PictModel(
        model_text=model_text,
        columns=columns,
        parameters=parameters,
        col_map=col_map,
        constraints=constraints,
        pict_constraints=pict_constraints,
        dropped_constraints=dropped_constraints,
        unsolvable_constraints=unsolvable_constraints,
        warnings=warnings,
        operator_name=operator_name,
        token_map=token_map,
        constraint_map=constraint_map,
        lines_without_arithmetic=lines_without_arithmetic,
    )


# --------------------------------------------------------------------------- #
# PICT 执行（失败分类 + 多轮非法约束剔除 + 结果落盘）
# --------------------------------------------------------------------------- #

def _split_model(model_text: str) -> Tuple[List[str], List[str]]:
    """把 model 文本拆分为参数行与约束行。"""
    param_lines: List[str] = []
    cons_lines: List[str] = []
    in_params = True
    for raw in model_text.splitlines():
        line = raw.rstrip()
        if not line.strip():
            in_params = False
            continue
        if in_params and re.match(r"^\s*[^:\n]+\s*:", line):
            param_lines.append(line)
        else:
            cons_lines.append(line)
    return param_lines, cons_lines


def _rebuild_model(param_lines: List[str], constraints: List[str]) -> str:
    lines = list(param_lines)
    if constraints:
        lines.append("")
        lines.extend(constraints)
    return "\n".join(lines) + "\n"


def _match_offending(combined: str, constraints: List[str]) -> Optional[int]:
    """从 PICT 报错文本中定位被点名的非法约束下标。"""
    combined = _clean_output(combined)
    if not constraints:
        return None
    for idx, c in enumerate(constraints):
        key = c.strip()
        if key and key in combined:
            return idx
    best = None
    best_score = 0
    token_re = re.compile(r"\[[A-Za-z_][\w]*\]|\"[^\"]*\"")
    for idx, c in enumerate(constraints):
        tokens = token_re.findall(c)
        score = sum(1 for t in tokens if t in combined)
        if score > best_score:
            best_score = score
            best = idx
    return best


def _coerce_value(v: str) -> Any:
    v = v.strip()
    if len(v) >= 2 and v.startswith('"') and v.endswith('"'):
        return v[1:-1]
    if v == "true":
        return True
    if v == "false":
        return False
    try:
        return int(v)
    except ValueError:
        pass
    try:
        return float(v)
    except ValueError:
        return v


def collect_unenforced_origins(model, removed_lines) -> Dict[str, str]:
    """返回「组合期无法保证」的表达式 -> 原因。

    后过滤的判定集 = 全部约束 - 本函数返回的键集合。

    不入集合的三类：
      relaxed            : 该表达式的任一 PICT 行被松弛移除。**部分松弛也算整条**——
                           残留行语义已弱于原文，用原文判会大面积误杀（实测 149/149 全灭）。
      translation_dropped: PICT 无法表达，从未进入模型。
      （恒真：翻译结果为 0 行，永远成立，没有语义可丢，故不记录。）

    这些约束改由 Z3 保证：correct_case -> correct_operator_param -> solve_z3_constraints
    拿到的是全量 constraints_in_parameters，失败即丢弃该 case。

    :param model: PictModel（可为 None，表示模型未建立）
    :param removed_lines: execute_pict 报告的 removed_constraints（PICT 行级）
    :return: {原始表达式: "relaxed" | "translation_dropped"}
    """
    unenforced: Dict[str, str] = {}
    if model is None:
        return unenforced
    removed = set(removed_lines or ())
    for origin, lines in (getattr(model, "constraint_map", None) or {}).items():
        if not lines:
            continue  # 恒真（VACUOUS）：0 行，不判也永远成立
        if removed and any(line in removed for line in lines):
            unenforced[origin] = "relaxed"
    for expr in (getattr(model, "dropped_constraints", None) or ()):
        unenforced[expr] = "translation_dropped"
    # 翻译得出来、但 PICT 搜索命中不了的稀疏大析取：不进模型，同样不参与组合期判定
    for expr in (getattr(model, "unsolvable_constraints", None) or ()):
        unenforced.setdefault(expr, "pict_unsolvable")
    return unenforced

def _parse_tsv(text: str) -> Tuple[List[Dict[str, Any]], List[str]]:
    """解析 PICT TSV 输出（跳过 Constraints Warning / Input Error 等非表格行）。"""
    data = [l for l in text.splitlines() if "\t" in l]
    if not data:
        return [], []
    headers = [h.strip() for h in data[0].split("\t")]
    cases: List[Dict[str, Any]] = []
    for line in data[1:]:
        cells = line.split("\t")
        case: Dict[str, Any] = {}
        for i, h in enumerate(headers):
            if i < len(cells):
                case[h] = _coerce_value(cells[i])
        cases.append(case)
    return cases, headers


def _resolve_result_base(result_output_path: str, default_stem: str) -> str:
    p = os.path.abspath(result_output_path)
    if p.endswith(os.sep) or p.endswith("/") or os.path.isdir(p):
        os.makedirs(p, exist_ok=True)
        return os.path.join(p, default_stem)
    parent = os.path.dirname(p)
    if parent:
        os.makedirs(parent, exist_ok=True)
    stem = os.path.splitext(os.path.basename(p))[0] or default_stem
    return os.path.join(parent, stem)


def _write_json(path: str, data: Any) -> None:
    parent = os.path.dirname(os.path.abspath(path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def _dataclass_to_dict(obj: Any) -> Any:
    return asdict(obj)


@track("execute_pict")
def execute_pict(
        operator_name: str,
        model: Union[str, PictModel],
        result_output_path: str,
        *,
        strength: int = 2,
        seed: Optional[int] = None,
        timeout: int = 60,
        max_rounds: int = 20,
        pict_exe: Optional[str] = None,
        wsl_distro: Optional[str] = None,
        write_artifacts: bool = True,
) -> PictRunReport:
    """执行 PICT；失败分类并日志记录；非法约束多轮剔除；结果保存到 result_output_path。

    result_output_path 为目录或文件路径；产出的结果三件套：
        {base}_raw.tsv / {base}_cases.json / {base}_report.json
    另按轮保存 {base}_round_NN_model.txt / {base}_round_NN_stderr.txt 留痕。
    """
    started = time.perf_counter()
    base = ""
    rounds_dir: Optional[str] = None
    try:
        constraint_map: Dict[str, List[str]] = {}
        if isinstance(model, PictModel):
            model_text = model.model_text
            constraint_map = getattr(model, "constraint_map", {})
        else:
            with open(model, encoding="utf-8") as f:
                model_text = f.read()
        base = _resolve_result_base(result_output_path, "{}_combination_data.json".format(operator_name))
        if write_artifacts:
            rounds_dir = os.path.dirname(base) or "."
        else:
            rounds_dir = tempfile.mkdtemp(prefix="pict_exec_")

        cmd = resolve_pict_command_with_fallback(pict_exe=pict_exe, wsl_distro=wsl_distro,
                                                 timeout=timeout)
        if cmd is None:
            report = PictRunReport(success=False, failure_category=PictFailureCategory.PICT_NOT_FOUND)
            report.elapsed_time = time.perf_counter() - started
            return _finish_report(report, base, write_artifacts)

        param_lines, cons_lines = _split_model(model_text)
        remaining = list(cons_lines)
        # 不改写算术时的约束行；模型里有按算术改写的行时，第一次超时就换成它们重试
        plain = list(getattr(model, "lines_without_arithmetic", None) or [])
        plain = [] if plain == remaining else plain
        rounds: List[PictRoundResult] = []
        removed: List[str] = []
        final_category = PictFailureCategory.MODEL_SYNTAX_ERROR
        success_stdout: Optional[str] = None
        final_model_text: Optional[str] = None

        for round_idx in range(max_rounds):
            current_text = _rebuild_model(param_lines, remaining)
            round_model_path = os.path.join(rounds_dir, "round_{:02d}_model.txt".format(round_idx))
            with open(round_model_path, "w", encoding="utf-8") as f:
                f.write(current_text)
            try:
                res, dt = _run_pict(cmd, round_model_path, strength, seed, timeout)
            except subprocess.TimeoutExpired:
                round_result = PictRoundResult(
                    round_index=round_idx, constraints_in_use=len(remaining),
                    failure_category=PictFailureCategory.TIMEOUT, returncode=None,
                    stderr="timeout after {}s".format(timeout), stdout="")
                rounds.append(round_result)
                if plain:
                    # 按算术改写的行有时会让 PICT 超时：第一次超时先换成不改写算术时的约束行再重试。
                    # 这些约束仍由出表后的逐行检查生效，所以不记入 removed
                    kept = [line for line in plain if line not in removed]
                    logger.warning("pict round %d timed out; dropped the lines rewritten from arithmetic "
                                   "(%d -> %d constraint lines) and will retry", round_idx, len(remaining), len(kept))
                    remaining[:] = kept
                    plain = []
                    final_category = PictFailureCategory.TIMEOUT
                    continue
                # M1-2：超时批量松弛。依据（2026-11-17 实测）：PICT 对这类模型呈
                # 双峰分布——可解时 1s 出结果，不可解时 600s 也无进展；且瓶颈是
                # 模型级耦合总量而非单行复杂度（移除组与保留组的单行复杂度区间
                # 重叠，无单行阈值可分）。故首轮超时即批量移除「可松弛行（非 IF
                # 分区行——dtype 语义载体，松弛会连带 M7 丢失后过滤兜底）中
                # 长度 TOP ⌈半数⌉」，仍超时再对余下可松弛行取半，最多 log₂ 轮。
                relaxable = [i for i, l in enumerate(remaining) if not l.startswith("IF ")]
                n_drop = (len(relaxable) + 1) // 2
                if round_idx + 1 < max_rounds and n_drop > 0:
                    drop_idx = set(sorted(relaxable, key=lambda i: -len(remaining[i]))[:n_drop])
                    dropped_lines = [remaining[i] for i in sorted(drop_idx, reverse=True)]
                    for i in sorted(drop_idx, reverse=True):
                        remaining.pop(i)
                    removed.extend(dropped_lines)
                    round_result.removed_constraint = dropped_lines[0]
                    logger.warning("pict round %d timed out; dropped %d longest non-partition "
                                   "constraint(s) (max len=%d) and will retry",
                                   round_idx, len(dropped_lines), len(dropped_lines[0]))
                    final_category = PictFailureCategory.TIMEOUT
                    continue
                final_category = PictFailureCategory.TIMEOUT
                break

            combined = _clean_output((res.stdout or "") + "\n" + (res.stderr or ""))
            category = _classify_failure(res.returncode, combined, cmd)
            logger.info("pict round %d: rc=%s category=%s constraints=%d",
                        round_idx, res.returncode, category, len(remaining))
            cleaned_err = _clean_output(res.stderr or "")
            cleaned_out = _clean_output(res.stdout or "")
            round_result = PictRoundResult(
                round_index=round_idx, constraints_in_use=len(remaining),
                failure_category=category, returncode=res.returncode,
                stderr=cleaned_err, stdout=cleaned_out)
            rounds.append(round_result)
            if category == PictFailureCategory.TIMEOUT and plain:     # 同上：换成不改写算术时的约束行
                kept = [line for line in plain if line not in removed]
                logger.warning("pict round %d timed out (exit); dropped the lines rewritten from arithmetic "
                               "(%d -> %d constraint lines) and will retry", round_idx, len(remaining), len(kept))
                remaining[:] = kept
                plain = []
                final_category = PictFailureCategory.TIMEOUT
                continue

            if write_artifacts:
                _write_json("{}_round_{:02d}_stderr.txt".format(base, round_idx),
                            {"returncode": res.returncode, "category": category, "stderr": cleaned_err})

            if category == PictFailureCategory.SUCCESS:
                success_stdout = cleaned_out
                final_model_text = current_text
                final_category = PictFailureCategory.SUCCESS
                break

            if category in (PictFailureCategory.LAUNCH_FAILURE, PictFailureCategory.PICT_NOT_FOUND,
                            PictFailureCategory.OVER_CONSTRAINED):
                final_category = category
                break
            # TIMEOUT 分类（子进程以超时码退出的形态）同 M1-2：非分区行松弛重试
            if category == PictFailureCategory.TIMEOUT:
                # 同异常路径：批量移除最长非分区行（IF 分区行承载 dtype 语义不松弛）
                relaxable = [i for i, l in enumerate(remaining) if not l.startswith("IF ")]
                n_drop = (len(relaxable) + 1) // 2
                if round_idx + 1 < max_rounds and n_drop > 0:
                    drop_idx = set(sorted(relaxable, key=lambda i: -len(remaining[i]))[:n_drop])
                    dropped_lines = [remaining[i] for i in sorted(drop_idx, reverse=True)]
                    for i in sorted(drop_idx, reverse=True):
                        remaining.pop(i)
                    removed.extend(dropped_lines)
                    round_result.removed_constraint = dropped_lines[0]
                    logger.warning("pict round %d timed out (exit); dropped %d longest non-partition "
                                   "constraint(s) (max len=%d) and will retry",
                                   round_idx, len(dropped_lines), len(dropped_lines[0]))
                    final_category = PictFailureCategory.TIMEOUT
                    continue
                final_category = category
                break

            if not remaining:
                final_category = category
                break

            offender = _match_offending(combined, remaining)
            if offender is None and category == PictFailureCategory.MODEL_SYNTAX_ERROR:
                final_category = category
                break
            if offender is None:
                offender = len(remaining) - 1
            removed_line = remaining.pop(offender)
            removed.append(removed_line)
            round_result.removed_constraint = removed_line
            # 回溯该 PICT 行来自哪条原始表达式（1:N 映射的逆查询）
            origin_expr = next(
                (origin for origin, lines in constraint_map.items() if removed_line in lines), None)
            if origin_expr is not None:
                logger.warning("pict round %d: dropped illegal constraint -> %s || origin: %s",
                               round_idx, removed_line, origin_expr)
            else:
                logger.warning("pict round %d: dropped illegal constraint -> %s || origin: unknown "
                               "(no constraint_map, e.g. model loaded from file)",
                               round_idx, removed_line)
            final_category = PictFailureCategory.CONSTRAINT_PARSE_ERROR

        cases: List[Dict[str, Any]] = []
        if success_stdout is not None:
            cases, headers = _parse_tsv(success_stdout)
            if write_artifacts:
                with open("{}_raw.tsv".format(base), "w", encoding="utf-8") as f:
                    f.write(success_stdout)
                with open("{}_cases.json".format(base), "w", encoding="utf-8") as f:
                    json.dump(cases, f, ensure_ascii=False, indent=2)
                if final_model_text is not None:
                    with open("{}_model.txt".format(base), "w", encoding="utf-8") as f:
                        f.write(final_model_text)

        report = PictRunReport(
            success=success_stdout is not None,
            failure_category=PictFailureCategory.SUCCESS if success_stdout is not None else final_category,
            rounds=rounds,
            removed_constraints=removed,
            case_count=len(cases),
            elapsed_time=time.perf_counter() - started,
            model_path="{}_model.txt".format(base) if (success_stdout is not None and write_artifacts) else "",
            raw_output_path="{}_raw.tsv".format(base) if (success_stdout is not None and write_artifacts) else "",
            cases_output_path="{}_cases.json".format(base) if (success_stdout is not None and write_artifacts) else "",
            report_output_path="{}_report.json".format(base),
            success_stdout=success_stdout or "",
        )
        logger.info("pict finished: success=%s category=%s cases=%d rounds=%d removed=%d",
                    report.success, report.failure_category, report.case_count,
                    len(report.rounds), len(report.removed_constraints))
        return _finish_report(report, base, write_artifacts)
    except Exception as exc:
        logger.exception("execute_pict failed: %s", exc)
        report = PictRunReport(success=False, failure_category=PictFailureCategory.MODEL_SYNTAX_ERROR,
                               elapsed_time=time.perf_counter() - started)
        return _finish_report(report, base, write_artifacts)
    finally:
        if rounds_dir and not write_artifacts:
            shutil.rmtree(rounds_dir, ignore_errors=True)


def _finish_report(report: PictRunReport, base: str, write_artifacts: bool) -> PictRunReport:
    """写 report.json（含失败场景分类记录）并返回 report。"""
    try:
        report.report_output_path = "{}_report.json".format(base)
        if write_artifacts:
            data = _dataclass_to_dict(report)
            data.pop("success_stdout", None)
            _write_json(report.report_output_path, data)
    except Exception as exc:  # 报告落盘失败不影响主流程
        logger.exception("failed to write pict report: %s", exc)
    return report
