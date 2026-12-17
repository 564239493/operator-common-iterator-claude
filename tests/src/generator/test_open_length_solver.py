# -*- coding: utf-8 -*-
"""未声明 array_length 的列表参数：求解器侧回归测试。

覆盖：
1. 哪些列表参数会被当作未声明长度交给 Z3；
2. 哪些参数会加候选上限（长度已唯一确定、行内长度更大的不加）；
3. 什么情况下才去掉上限重解：只有整体无解且冲突原因里确实有上限约束才重解。
"""
from types import SimpleNamespace
import logging
import re

import pytest
import z3

from agent.generators.atk_common_utils.case_config import InputCaseConfig
from agent.generators.common_model_definition import (InterParamConstraint, ValueWithSrcText)
from agent.generators.common_utils.logger_util import init_logger
from agent.generators.data_definition.constants import ParamModelConfig
from agent.generators.param_constraint_solve import param_constraint_utils as pcu
from agent.generators.param_constraint_solve.param_constraint_utils import ParamConstraintUtils
from agent.generators.param_constraint_solve.z3_expression_solver_utils import Z3ConstraintBuilder


@pytest.fixture(autouse=True)
def _init_logger(tmp_path):
    init_logger(log_name="test_open_length_solver", log_dir=str(tmp_path),
                log_level=logging.WARNING, console_output=False)


@pytest.fixture(autouse=True)
def _clean_length_env(monkeypatch):
    monkeypatch.delenv("LENGTH_CANDIDATE_MAX", raising=False)
    monkeypatch.delenv("LENGTH_DERIVE", raising=False)


def _utils(absent=(), lengths=None):
    utils = object.__new__(ParamConstraintUtils)
    # 真实实现每次进入 _solve_z3_constraints_once 都会重置它们；本文件的 fake 不走真实实现
    utils._last_solve_status = None
    utils._last_solve_bound_hit = False
    utils._open_bound_tracks = set()
    lengths = lengths or {}
    utils.case_input_map = {
        "x": SimpleNamespace(type="tensors", length=lengths.get("x")),
        "pinned": SimpleNamespace(type="tensors", length=lengths.get("pinned")),
        "absent_param": SimpleNamespace(type="tensors", length=None),
        "a_tensor": SimpleNamespace(type="tensor", length=None),
    }
    utils.param_combinations = {name: SimpleNamespace(is_present=name not in absent)
                                for name in utils.case_input_map}
    utils.operator_rule_data = SimpleNamespace(
        inputs={
            "x": SimpleNamespace(array_length=ValueWithSrcText(value=[])),
            "pinned": SimpleNamespace(array_length=ValueWithSrcText(value=[4])),
            "absent_param": SimpleNamespace(array_length=ValueWithSrcText(value=[])),
            "a_tensor": SimpleNamespace(array_length=ValueWithSrcText(value=[])),
        },
        outputs={},
    )
    return utils


def _builder(*names):
    return SimpleNamespace(var_map={name: object() for name in names})


def _real_solver_utils(monkeypatch):
    """带真实 Z3ConstraintBuilder 的最小 ParamConstraintUtils；只把与长度求解无关的静态域构造换成空实现。"""
    monkeypatch.setattr(pcu, "derive_reduce_output_shapes", lambda case, rule: True)
    utils = object.__new__(ParamConstraintUtils)
    utils.operator_name = "aclnnOpenLenReal"
    utils.inter_param_constraints = []
    utils.param_combinations = {"x": SimpleNamespace(is_present=True, length_pref_expr=None)}
    utils.operator_rule_data = SimpleNamespace(
        inputs={"x": SimpleNamespace(array_length=ValueWithSrcText(value=[]),
                                      dimensions=ValueWithSrcText(value=[]))},
        outputs={},
    )
    utils.case_input_map = {
        "x": InputCaseConfig(name="x", type="tensors", dtype="fp32", length=None, range_values=[1, 2])
    }
    utils.case = SimpleNamespace(name="aclnnOpenLenReal", inputs=list(utils.case_input_map.values()))
    utils._expr_param_names = ["x"]
    utils._rank_hard_exprs = []
    utils._LEN_REF_RE = re.compile(r"\blen\(\s*([A-Za-z_]\w*)\s*\)")
    utils._RANK_COUPLED_RE = re.compile(r"len\(\s*(\w+)\.shape\s*\)")

    def _noop(*args, **kwargs):
        return None

    for name in ("build_param_dtype_constraint", "build_param_format_constraint",
                 "build_param_shape_constraint", "build_param_range_value_constraint",
                 "build_param_range_value_seed_constraint", "build_param_shape_len_constraint",
                 "build_shape_dim_cap_constraint", "build_param_length_constraint",
                 "choice_no_conflicts_expr_core"):
        monkeypatch.setattr(utils, name, _noop)
    monkeypatch.setattr(utils, "build_axis_plan_hard_exprs", lambda builder: [])
    monkeypatch.setattr(utils, "_shape_dim_cap_exempt_params", lambda builder, constraints: set())
    monkeypatch.setattr(utils, "_static_rank_max_for_unroll", lambda constraints=None, builder=None: {})
    monkeypatch.setattr(utils, "_static_scalar_ranges_for_unroll", lambda constraints=None, builder=None: {})
    monkeypatch.setattr(utils, "_post_check_tensor_rank_and_elements", lambda: True)
    return utils


# ---------------------------------------------------------------------------
# open-length 识别
# ---------------------------------------------------------------------------


def test_open_length_params_only_include_unpinned_present_list_params():
    utils = _utils(absent=("absent_param",))
    assert utils._open_length_params() == {"x"}


def test_declared_array_length_is_not_open():
    utils = _utils()
    assert "pinned" not in utils._open_length_params()


def test_tensor_is_not_a_list_param():
    utils = _utils()
    assert "a_tensor" not in utils._open_length_params()


# ---------------------------------------------------------------------------
# 候选上限登记
# ---------------------------------------------------------------------------


def test_bound_registered_for_plain_open_param():
    utils = _utils(lengths={"x": 1})
    assert utils._open_length_bounds({"x"}, _builder("x"), {}, {}, 8) == {"x": 8}


def test_bound_narrows_to_existing_length_max():
    utils = _utils(lengths={"x": 1})
    assert utils._open_length_bounds({"x"}, _builder("x"), {}, {"x": 4}, 8) == {"x": 4}


def test_no_bound_for_statically_resolved_length():
    # 长度已被约束文本唯一确定：再压上限只会让整体求解必然 UNSAT
    utils = _utils(lengths={"x": 1})
    assert utils._open_length_bounds({"x"}, _builder("x"), {"x": 12}, {}, 8) == {}


def test_bound_raised_to_row_length_within_unroll_limit():
    # 组合行给出 32：上限抬到行值，行内覆盖到的大长度才不会被硬上限吃掉
    utils = _utils(lengths={"x": 32})
    assert utils._open_length_bounds({"x"}, _builder("x"), {}, {}, 8) == {"x": 32}


def test_raised_bound_still_narrows_to_constraint_bound():
    utils = _utils(lengths={"x": 32})
    assert utils._open_length_bounds({"x"}, _builder("x"), {}, {"x": 16}, 8) == {"x": 16}


def test_row_length_above_raise_limit_keeps_candidate_bound():
    # 行值超过 LENGTH_ROW_RAISE_MAX：抬上限会让 all()/any() 按长列表展开（实测 128 行稳定超时），
    # 仍按候选上限处理
    utils = _utils(lengths={"x": 128})
    assert utils._open_length_bounds({"x"}, _builder("x"), {}, {}, 8) == {"x": 8}


def test_row_length_far_above_limit_keeps_candidate_bound():
    utils = _utils(lengths={"x": 1024})
    assert utils._open_length_bounds({"x"}, _builder("x"), {}, {}, 8) == {"x": 8}


def test_row_length_within_bound_still_gets_bound():
    utils = _utils(lengths={"x": 8})
    assert utils._open_length_bounds({"x"}, _builder("x"), {}, {}, 8) == {"x": 8}


def test_no_bound_for_undeclared_param():
    utils = _utils(lengths={"x": 1})
    assert utils._open_length_bounds({"x"}, _builder(), {}, {}, 8) == {}


# ---------------------------------------------------------------------------
# 重解判定
# ---------------------------------------------------------------------------


def test_retries_without_bound_when_bound_is_in_the_unsat_core(monkeypatch):
    utils = _utils()
    calls = []

    def fake_once(z3_constraints, open_bound, open_len=None):
        calls.append(open_bound)
        if len(calls) == 1:
            utils._last_solve_status = z3.unsat
            utils._last_solve_bound_hit = True
            return False
        return True

    monkeypatch.setenv("LENGTH_CANDIDATE_MAX", "3")
    monkeypatch.setattr(utils, "_solve_z3_constraints_once", fake_once)
    assert utils.solve_z3_constraints([]) is True
    assert calls == [3, None]


def test_no_retry_when_bound_is_not_in_the_unsat_core(monkeypatch):
    # 该行本来就无解：上限不在 unsat core 里，重解只会白跑一遍完整求解
    utils = _utils()
    calls = []

    def fake_once(z3_constraints, open_bound, open_len=None):
        calls.append(open_bound)
        utils._last_solve_status = z3.unsat
        utils._last_solve_bound_hit = False
        return False

    monkeypatch.setattr(utils, "_solve_z3_constraints_once", fake_once)
    assert utils.solve_z3_constraints([]) is False
    assert calls == [8]


def test_no_retry_when_first_solve_succeeds(monkeypatch):
    utils = _utils()
    calls = []

    def fake_once(z3_constraints, open_bound, open_len=None):
        calls.append(open_bound)
        return True

    monkeypatch.setattr(utils, "_solve_z3_constraints_once", fake_once)
    assert utils.solve_z3_constraints([]) is True
    assert calls == [8]


def test_open_length_params_computed_once_even_with_retry(monkeypatch):
    # open_len 由 solve_z3_constraints 算一次并传给两次求解，不重复计算
    utils = _utils()
    expected = utils._open_length_params()
    seen = []
    counted = []
    real_open = utils._open_length_params

    def counting_open():
        counted.append(1)
        return real_open()

    def fake_once(z3_constraints, open_bound, open_len=None):
        seen.append(open_len)
        if len(seen) == 1:
            utils._last_solve_status = z3.unsat
            utils._last_solve_bound_hit = True
            return False
        return True

    monkeypatch.setattr(utils, "_open_length_params", counting_open)
    monkeypatch.setattr(utils, "_solve_z3_constraints_once", fake_once)
    assert utils.solve_z3_constraints([]) is True
    assert len(counted) == 1
    assert seen == [expected, expected]


def test_no_retry_when_bounded_solve_times_out(monkeypatch):
    # 超时（unknown）不是上限造成的：去掉上限只会再超时一次
    utils = _utils()
    calls = []

    def fake_once(z3_constraints, open_bound, open_len=None):
        calls.append(open_bound)
        utils._last_solve_status = z3.unknown
        return False

    monkeypatch.setattr(utils, "_solve_z3_constraints_once", fake_once)
    assert utils.solve_z3_constraints([]) is False
    assert calls == [8]


def test_no_retry_when_failure_is_unrelated_to_the_bound(monkeypatch):
    # 求解前（约束恒假 / 转换失败）或求解后（复核拒绝）的失败与上限无关，不重解
    utils = _utils()
    calls = []

    def fake_once(z3_constraints, open_bound, open_len=None):
        calls.append(open_bound)
        return False

    monkeypatch.setattr(utils, "_solve_z3_constraints_once", fake_once)
    assert utils.solve_z3_constraints([]) is False
    assert calls == [8]


def test_no_bound_when_no_open_length(monkeypatch):
    # 长度全部有文档声明：不需要候选上限，只解一次
    utils = _utils()
    utils.case_input_map = {"pinned": SimpleNamespace(type="tensors", length=4)}
    utils.param_combinations = {"pinned": SimpleNamespace(is_present=True)}
    utils.operator_rule_data.inputs = {
        "pinned": SimpleNamespace(array_length=ValueWithSrcText(value=[4])),
    }
    calls = []

    def fake_once(z3_constraints, open_bound, open_len=None):
        calls.append(open_bound)
        return False

    monkeypatch.setattr(utils, "_solve_z3_constraints_once", fake_once)
    assert utils.solve_z3_constraints([]) is False
    assert calls == [None]


# ---------------------------------------------------------------------------
# unsat core 判定（真实求解器）
# ---------------------------------------------------------------------------


def test_unsat_core_detection_uses_tracked_bound_names():
    utils = _utils()
    builder = Z3ConstraintBuilder(timeout_ms=0)
    length = z3.Int("x.length")
    builder.solver.add(length >= 1)
    builder.solver.assert_and_track(length <= 8, "perm_domain:len(x) <= 8")
    builder.solver.assert_and_track(length >= 20, "json:len(x) >= 20")
    assert builder.solver.check() == z3.unsat

    utils._open_bound_tracks = {"perm_domain:len(x) <= 8"}
    assert utils._unsat_core_has_open_bound(builder) is True

    # 上限不在 core 里：UNSAT 与上限无关
    utils._open_bound_tracks = {"perm_domain:len(y) <= 8"}
    assert utils._unsat_core_has_open_bound(builder) is False

    utils._open_bound_tracks = set()
    assert utils._unsat_core_has_open_bound(builder) is False


# ---------------------------------------------------------------------------
# 真实求解器：默认初值 / free_length_params / 去掉上限重解
# ---------------------------------------------------------------------------


def test_open_length_default_initial_value_and_free_params(monkeypatch):
    utils = _real_solver_utils(monkeypatch)
    seen = {}

    def fake_declare(builder, is_print_log=False, free_length_params=None):
        seen["length_at_declare"] = utils.case_input_map["x"].length
        seen["free_length_params"] = set(free_length_params or set())
        seen["builder"] = builder
        builder.declare_var("x", type_hint="tensor_list", dtype="fp32", length=None)

    monkeypatch.setattr(utils, "declare_param_in_z3", fake_declare)
    assert utils._solve_z3_constraints_once([], open_bound=8, open_len={"x"}) is True
    assert seen["length_at_declare"] == ParamModelConfig.DEFAULT_LIST_LENGTH
    assert seen["free_length_params"] == {"x"}
    assert seen["builder"].static_length_max == {"x": 8}


def test_real_solver_retries_without_bound_and_returns_length_12(monkeypatch):
    utils = _real_solver_utils(monkeypatch)

    def fake_declare(builder, is_print_log=False, free_length_params=None):
        builder.declare_var("x", type_hint="tensor_list", dtype="fp32", length=None)

    monkeypatch.setattr(utils, "declare_param_in_z3", fake_declare)
    calls = []
    original_once = utils._solve_z3_constraints_once

    def wrapped_once(z3_constraints, open_bound, open_len=None):
        calls.append(open_bound)
        return original_once(z3_constraints, open_bound=open_bound, open_len=open_len)

    monkeypatch.setattr(utils, "_solve_z3_constraints_once", wrapped_once)
    constraint = InterParamConstraint(expr="len(x) >= 12", expr_type="value_dependency",
                                      relation_params=["x"])
    assert utils.solve_z3_constraints([constraint]) is True
    # 第一次带上限 8 因 len(x) >= 12 触发 UNSAT 且 core 含上限断言，第二次去掉上限成功
    assert calls == [8, None]
    assert utils.case_input_map["x"].length >= 12


def test_builder_last_check_records_sat_unsat_and_unknown():
    sat_builder = Z3ConstraintBuilder(timeout_ms=0)
    assert sat_builder.last_check is None
    sat_builder.solve()
    assert sat_builder.last_check == z3.sat

    unsat_builder = Z3ConstraintBuilder(timeout_ms=0)
    unsat_builder.solver.add(z3.BoolVal(False))
    unsat_builder.solve()
    assert unsat_builder.last_check == z3.unsat

    unknown_builder = Z3ConstraintBuilder(timeout_ms=0)
    unknown_builder.solver = SimpleNamespace(
        set=lambda *args, **kwargs: None, check=lambda: z3.unknown, reason_unknown=lambda: "timeout")
    unknown_builder.solve()
    assert unknown_builder.last_check == z3.unknown


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
