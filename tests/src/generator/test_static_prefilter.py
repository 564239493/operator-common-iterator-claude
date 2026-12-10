# -*- coding: utf-8 -*-
"""确定性预检（static_prefilter）：求值器能力、摘除顺序、整除可行性、用户反馈算子的复现。

运行：.venv/Scripts/python.exe -m pytest tests/src/generator/test_static_prefilter.py --basetemp=.tmp_pytest/p1
"""
import ast
from types import SimpleNamespace

import pytest

from agent.generators.common_utils.logger_util import init_logger
from agent.generators.data_definition.constants import GlobalConfig, ParamModelConfig
from agent.generators.param_constraint_solve import static_prefilter as sp
from agent.generators.param_constraint_solve.static_prefilter import (
    run_static_prefilter,
    static_channel,
    static_prefilter_enabled,
    static_prefilter_repair_enabled,
)

DTYPE_GUARD = '(headSize.range_value % 32 == 0) if (queryIn.dtype in ["BFLOAT16", "FLOAT16"]) else (headSize.range_value % 16 == 0)'


@pytest.fixture(scope="module", autouse=True)
def _logger(tmp_path_factory):
    # 生成器模块的 LazyLogger 需要显式初始化（与真实运行一致）。
    init_logger(log_name="test_static_prefilter", log_dir=str(tmp_path_factory.mktemp("logs")))


def _case(name, type_="tensor", dtype=None, shape=None, value=None, fmt=None, length=None):
    return SimpleNamespace(name=name, type=type_, dtype=dtype, shape=shape, format=fmt,
                           range_values=value, length=length)


def _run(cases, constraints, statics, outputs=(), derived=(), repair=False):
    return run_static_prefilter("aclnnPrefilterTest", cases, constraints, statics,
                                set(outputs), set(derived), list(cases), repair=repair)


def _reasons(result):
    return {static: reason for static, reason, _ in result.dropped}


# ---------------------------------------------------------------------------
# 求值器：量词展开式、列表长度、裸标量算术、dtype 字面量
# ---------------------------------------------------------------------------


def test_quantifier_with_range_and_broadcast_is_decidable():
    cases = {"x": _case("x", shape=[2, 4]), "y": _case("y", shape=[8, 9])}
    broadcast = ("len(x.shape) == len(y.shape) and "
                 "all((x.shape[i] == y.shape[i] or x.shape[i] == 1 or y.shape[i] == 1 for i in range(len(x.shape))))")
    result = _run(cases, [broadcast], ["x.shape == [2, 4]", "y.shape == [8, 9]"], outputs={"y"})
    assert result.static_exprs == ["x.shape == [2, 4]"]          # 量词展开式判得出违例，输出侧先丢
    assert _reasons(result) == {"y.shape == [8, 9]": sp.REASON_NON_SEED}


def test_list_length_and_bare_scalar_arithmetic():
    cases = {"lst": _case("lst", "scalars", "int64", value=5, length=5), "n": _case("n", "attr", "int64", value=20)}
    result = _run(cases, ["len(lst) == 4", "n % 16 == 0", "n.range_value > 0"],
                  ["len(lst) == 5", "n.range_value == 20"])
    assert result.static_exprs == []
    assert _reasons(result) == {"len(lst) == 5": sp.REASON_NON_SEED, "n.range_value == 20": sp.REASON_SEED_SELF}


def test_len_of_a_list_does_not_make_its_value_a_drop_candidate():
    """``len(x) == 2`` 只引用 x 的长度，不应把 x 的取值初值列为可丢候选。

    修复前 ``_channels`` 把 ``len(x)`` 里的裸名 x 也记成取值引用，长度初值冲突时取值初值被连带丢弃；
    取值失去锚点后求解器随意取值（aclnnExpand 的 size 被解到 65535）。
    """
    cases = {"size": _case("size", "attrs", "int64", value=128, length=1), "out": _case("out", shape=[128, 1])}
    statics = ["size.range_value[0] == 128", "len(size) == 1"]
    result = _run(cases, ["len(size) == 2"], statics, outputs={"out"})
    assert result.static_exprs == ["size.range_value[0] == 128"]       # 只有长度初值被丢
    assert _reasons(result) == {"len(size) == 1": sp.REASON_NON_SEED}


def test_a_name_used_as_a_value_stays_a_value_reference_next_to_len():
    """``len(n) == 0 and n > 3`` 里 n 既数长度又当数值用，取值引用必须保留。"""
    # 直接验证引用解析：n 同时出现在 len() 和数值比较里，两个通道都要在
    tree = ast.parse("len(n) == 4 and n > 3", mode="eval")
    assert sp._channels(tree.body, {"n"}) == {("n", sp.CHANNEL_LENGTH), ("n", sp.CHANNEL_VALUE)}
    # 只出现在 len() 里时，只剩长度通道
    tree = ast.parse("len(n) == 4", mode="eval")
    assert sp._channels(tree.body, {"n"}) == {("n", sp.CHANNEL_LENGTH)}
    # 属性主体不算取值：len(x.shape) 只引用 x 的形状与维度数
    tree = ast.parse("len(x.shape) == 3", mode="eval")
    assert sp._channels(tree.body, {"x"}) == {("x", sp.CHANNEL_SHAPE), ("x", sp.CHANNEL_RANK)}


def test_dtype_literals_are_normalized_and_dtype_statics_are_never_dropped():
    cases = {"x": _case("x", dtype="fp32", shape=[2, 4]), "y": _case("y", dtype="fp16", shape=[2, 4])}
    statics = ["x.dtype == 'fp32'", "y.dtype == 'fp16'", "y.shape == [2, 4]"]
    # 三条都判得出：前两条成立，第三条为假；dtype 冲突不归预检管
    result = _run(cases, ["x.dtype == 'FLOAT32'", "y.dtype in [FLOAT16, FLOAT32]", "x.dtype == y.dtype"],
                  statics)
    assert result.static_exprs == statics


def test_undecidable_constraints_are_left_alone():
    cases = {"cache": _case("cache", dtype="fp32", shape=[4096, 128]),
             "sections": _case("sections", "scalars", "int64", value=[11, 11, 10], length=3),
             "headSize": _case("headSize", "attr", "int64")}   # 没有种子：自由
    statics = ["cache.shape == [4096, 128]", "len(sections) == 3"]
    result = _run(cases, ["cosSinCache.shape[1] <= headSize.range_value" .replace("cosSinCache", "cache"),
                          "sum(sections.range_value) * 2 == cache.shape[1]"],
                  statics)
    assert result.static_exprs == statics                       # 列表元素、自由标量：判不了，不碰
    assert result.stats["dropped_seed_self"] == 0


# ---------------------------------------------------------------------------
# 摘除顺序
# ---------------------------------------------------------------------------


def test_output_side_dropped_before_input_and_seed_kept():
    cases = {"x": _case("x", shape=[16, 4]), "y": _case("y", shape=[8, 4]),
             "n": _case("n", "attr", "int64", value=16)}
    result = _run(cases, ["y.shape[0] == n.range_value"],
                  ["x.shape == [16, 4]", "y.shape == [8, 4]", "n.range_value == 16"], outputs={"y"})
    assert result.static_exprs == ["x.shape == [16, 4]", "n.range_value == 16"]
    assert _reasons(result) == {"y.shape == [8, 4]": sp.REASON_NON_SEED}


def test_derived_side_is_second_priority():
    cases = {"x": _case("x", shape=[16, 4]), "y": _case("y", shape=[8, 4])}
    result = _run(cases, ["y.shape == x.shape"], ["x.shape == [16, 4]", "y.shape == [8, 4]"], derived={"y"})
    assert result.static_exprs == ["x.shape == [16, 4]"]


def test_violation_without_droppable_candidate_is_left_to_z3():
    """硬约束之间自相矛盾、或只涉及 dtype：预检不摘任何东西。"""
    cases = {"x": _case("x", dtype="fp32", shape=[2, 4])}
    statics = ["x.shape == [2, 4]", "len(x.shape) == 2"]
    # 硬约束之间自相矛盾（… and False）：没有任何可摘的软静态，留给 Z3
    assert _run(cases, ["len(x.shape) == 2 and False"], statics).static_exprs == statics
    # 维度数硬约束是 3：采样的 shape（2 维）和维度数意图都只能丢，按登记顺序 shape 在前
    result = _run(cases, ["len(x.shape) == 3"], statics)
    assert result.static_exprs == []
    assert _reasons(result) == {"x.shape == [2, 4]": sp.REASON_NON_SEED, "len(x.shape) == 2": sp.REASON_NON_SEED}


# ---------------------------------------------------------------------------
# 整除可行性（用户反馈的那一类：种子被摘后，钉着的 shape 与自由的标量无解）
# ---------------------------------------------------------------------------


def _rope_cases(keyIn_dim=65534, queryIn_dim=65536, headSize=8):
    return {
        "queryIn": _case("queryIn", dtype="fp32", shape=[8, queryIn_dim]),
        "keyIn": _case("keyIn", dtype="fp32", shape=[2, keyIn_dim]),
        "headSize": _case("headSize", "attr", "int64", value=headSize),
    }


ROPE_STATICS = ["queryIn.shape == [8, 65536]", "keyIn.shape == [2, 65534]", "headSize.range_value == 8"]
ROPE_CONSTRAINTS = [DTYPE_GUARD, "headSize.range_value > 0",
                    "queryIn.shape[1] % headSize.range_value == 0", "keyIn.shape[1] % headSize.range_value == 0"]


def test_infeasible_shape_is_dropped_after_its_scalar_seed_is_gone():
    """headSize == 8 在 FP32 下自相矛盾先被摘；keyIn.shape[1] = 65534 不可能被 16 的倍数整除 → 摘；
    queryIn.shape[1] = 65536 可以（16）→ 留。"""
    result = _run(_rope_cases(), ROPE_CONSTRAINTS, ROPE_STATICS)
    assert result.static_exprs == ["queryIn.shape == [8, 65536]"]
    assert _reasons(result) == {"headSize.range_value == 8": sp.REASON_SEED_SELF,
                                "keyIn.shape == [2, 65534]": sp.REASON_DIVISIBILITY}
    assert result.stats["dropped_divisibility"] == 1


def test_feasible_shape_survives_divisibility_enumeration():
    result = _run(_rope_cases(keyIn_dim=48), ROPE_CONSTRAINTS,
                  ["queryIn.shape == [8, 65536]", "keyIn.shape == [2, 48]", "headSize.range_value == 8"])
    assert result.static_exprs == ["queryIn.shape == [8, 65536]", "keyIn.shape == [2, 48]"]


def test_divisibility_respects_other_constraints_on_the_scalar():
    """标量自身的约束也算数：上界 headSize <= 10 时，65536 的合法因子（16 的倍数）一个都不剩 → 摘。
    反过来，只约束别的 shape 的式子（keyIn 那一条）不算「合法取值」的门槛。"""
    constraints = ROPE_CONSTRAINTS + ["headSize.range_value <= 10"]
    result = _run(_rope_cases(), constraints, ROPE_STATICS)
    assert result.static_exprs == []
    assert _reasons(result)["queryIn.shape == [8, 65536]"] == sp.REASON_DIVISIBILITY


def test_point_visible_conflict_drops_shape_and_keeps_valid_seed():
    """种子本身合法（16）时，keyIn.shape[1] % 16 != 0 直接判得出：摘 shape、留种子。"""
    cases = _rope_cases(headSize=16)
    statics = ["queryIn.shape == [8, 65536]", "keyIn.shape == [2, 65534]", "headSize.range_value == 16"]
    result = _run(cases, ROPE_CONSTRAINTS, statics)
    assert result.static_exprs == ["queryIn.shape == [8, 65536]", "headSize.range_value == 16"]


def test_real_rope_constraints_bad_drop_order_no_longer_leaves_infeasible_shape():
    """aclnnRopeWithSinCosCacheV2 的真实约束（2026-10-28 run）：摘完之后，
    keyIn.shape 不会和自由的 headSize 一起留给 Z3。"""
    cases = {
        "positions": _case("positions", dtype="int64", shape=[1, 128]),
        "queryIn": _case("queryIn", dtype="fp32", shape=[8, 65536]),
        "keyIn": _case("keyIn", dtype="fp32", shape=[2, 65534]),
        "cosSinCache": _case("cosSinCache", dtype="fp32", shape=[4096, 128]),
        "mropeSection": _case("mropeSection", "scalars", "int64", value=[16, 24, 24], length=3),
        "headSize": _case("headSize", "attr", "int64", value=8),
        "isNeoxStyle": _case("isNeoxStyle", "attr", "bool", value=True),
        "cacheMode": _case("cacheMode", "attr", "int64", value=0),
        "queryOut": _case("queryOut", dtype="fp32", shape=[8, 65536]),
        "keyOut": _case("keyOut", dtype="fp32", shape=[16, 16]),
    }
    statics = ["queryOut.shape == [8, 65536]", "keyOut.shape == [16, 16]",
               "queryIn.shape == [8, 65536]", "keyIn.shape == [2, 65534]", "cosSinCache.shape == [4096, 128]",
               "headSize.range_value == 8", "isNeoxStyle.range_value == True", "cacheMode.range_value == 0",
               "len(mropeSection) == 3"]
    constraints = [
        DTYPE_GUARD,
        "headSize.range_value > 0",
        "cosSinCache.shape[1] <= headSize.range_value",
        '(cosSinCache.shape[1] % 32 == 0) if (queryIn.dtype in ["BFLOAT16", "FLOAT16"]) else (cosSinCache.shape[1] % 16 == 0)',
        "(sum(mropeSection.range_value) * 2 == cosSinCache.shape[1]) if (mropeSection is not None) else True",
        "queryIn.shape[1] % headSize.range_value == 0",
        "keyIn.shape[1] % headSize.range_value == 0",
        "queryOut.shape == queryIn.shape",
        "keyOut.shape == keyIn.shape",
    ]
    result = _run(cases, constraints, statics,
                  outputs={"queryOut", "keyOut"})
    kept = set(result.static_exprs)
    assert "keyIn.shape == [2, 65534]" not in kept          # 与自由的 headSize 无解，不能留给 Z3
    assert "keyOut.shape == [16, 16]" not in kept           # 输出侧：keyOut.shape == keyIn.shape 为假
    assert {"queryIn.shape == [8, 65536]", "queryOut.shape == [8, 65536]",
            "cosSinCache.shape == [4096, 128]", "len(mropeSection) == 3"} <= kept
    reasons = _reasons(result)
    assert reasons["headSize.range_value == 8"] == sp.REASON_SEED_SELF
    assert reasons["keyIn.shape == [2, 65534]"] == sp.REASON_DIVISIBILITY
    assert reasons["keyOut.shape == [16, 16]"] == sp.REASON_NON_SEED


# ---------------------------------------------------------------------------
# 开关与兜底
# ---------------------------------------------------------------------------


def test_enabled_switch(monkeypatch):
    monkeypatch.setattr(GlobalConfig, "STATIC_PREFILTER_ENABLED", True)
    monkeypatch.delenv("STATIC_PREFILTER", raising=False)
    assert static_prefilter_enabled() is True
    for off in ("0", "false", "OFF", " no "):
        monkeypatch.setenv("STATIC_PREFILTER", off)
        assert static_prefilter_enabled() is False
    monkeypatch.setenv("STATIC_PREFILTER", "1")
    monkeypatch.setattr(GlobalConfig, "STATIC_PREFILTER_ENABLED", False)
    assert static_prefilter_enabled() is True
    monkeypatch.delenv("STATIC_PREFILTER")
    assert static_prefilter_enabled() is False


def test_fail_open_returns_input_untouched(monkeypatch):
    def boom(*args, **kwargs):
        raise RuntimeError("internal bug")
    monkeypatch.setattr(sp, "_prefilter", boom)
    statics = ["x.shape == [2, 4]"]
    result = run_static_prefilter("aclnnPrefilterTest", {"x": _case("x", shape=[2, 4])},
                                  ["len(x.shape) == 3"], statics, set(), set())
    assert result.static_exprs == statics and result.stats == {"error": 1}


def test_dtype_written_the_old_way_is_normalized_like_the_constraint_literal():
    """采样值里还有 'double' / 'int' / 'float32' 的旧写法，约束字面量替换后是 'fp64' / 'int64' / 'fp32'。"""
    cases = {"x": _case("x", dtype="double", shape=[2, 4]), "y": _case("y", dtype="int", shape=[2, 4]),
             "z": _case("z", dtype="float32", shape=[2, 4])}
    result = _run(cases, ["(len(x.shape) == 3) if (x.dtype == 'DOUBLE') else True",
                          "(len(y.shape) == 3) if (y.dtype == 'INT') else True",
                          "(len(z.shape) == 3) if (z.dtype == 'FLOAT32') else True"],
                  ["x.shape == [2, 4]", "y.shape == [2, 4]", "z.shape == [2, 4]"])
    assert result.static_exprs == []                 # 三个守卫都成立，三条 shape 都因维度数为假被摘


def test_seed_involved_with_dtype_is_left_to_choice_core():
    """同一个子式里既有 dtype 又有种子、候选只有种子：不走「自相矛盾的种子」这一步，
    仍按「其余种子」摘（choice_core 本可以靠丢 dtype 解决，「种子最后扔」的优先级要保留）。"""
    cases = {"x": _case("x", dtype="fp16", shape=[2, 4]), "n": _case("n", "attr", "int64", value=20)}
    statics = ["x.shape == [2, 4]", "n.range_value == 20"]
    result = _run(cases, ["x.dtype != 'FLOAT16' or n.range_value % 16 == 0"], statics)
    assert result.static_exprs == ["x.shape == [2, 4]"]
    assert _reasons(result) == {"n.range_value == 20": sp.REASON_SEED}


def test_static_channel_mapping():
    assert static_channel("x.shape == [2, 4]") == ("x", sp.CHANNEL_SHAPE)
    assert static_channel("len(x.shape) == 3") == ("x", sp.CHANNEL_RANK)
    assert static_channel("n.range_value == 8") == ("n", sp.CHANNEL_VALUE)
    assert static_channel("lst.range_value == [1, 2]") == ("lst", sp.CHANNEL_VALUE)
    assert static_channel("t.range_value[0] == 128") == ("t", sp.CHANNEL_VALUE)
    assert static_channel("len(lst) == 3") == ("lst", sp.CHANNEL_LENGTH)
    for not_droppable in ("len(x.shape) in [2, 3]", "x.dtype == 'fp32'", "x.format == 'ND'",
                          "n.range_value == 'ND'", "n is None", "x.range_value[0] >= -1 and x.range_value[0] <= 1",
                          "all(d <= 65535 for d in x.shape)"):
        assert static_channel(not_droppable) is None, not_droppable


# ---------------------------------------------------------------------------
# 修复优先（P2-2）：能修就不摘
# ---------------------------------------------------------------------------


def test_repair_back_substitutes_output_shape_instead_of_dropping():
    cases = {"x": _case("x", shape=[16, 4]), "y": _case("y", shape=[8, 4])}
    result = _run(cases, ["y.shape == x.shape"], ["x.shape == [16, 4]", "y.shape == [8, 4]"],
                  outputs={"y"}, repair=True)
    assert result.dropped == [] and result.static_exprs == ["x.shape == [16, 4]", "y.shape == [16, 4]"]
    assert cases["y"].shape == [16, 4]                       # 采样值已写回
    assert result.stats["repaired"] == 1


def test_repair_per_dim_and_list_length():
    cases = {"a": _case("a", shape=[4, 8]), "b": _case("b", shape=[4, 9]),
             "lst": _case("lst", "scalars", "int64", value=5, length=5)}
    result = _run(cases, ["a.shape[1] == b.shape[1]", "len(lst) == 3"],
                  ["a.shape == [4, 8]", "b.shape == [4, 9]", "len(lst) == 5"], repair=True)
    assert result.dropped == []
    assert result.static_exprs == ["a.shape == [4, 9]", "b.shape == [4, 9]", "len(lst) == 3"]
    assert cases["a"].shape == [4, 9] and cases["lst"].length == 3


def test_repair_real_rope_bad_case_repairs_instead_of_dropping():
    """用户反馈的那组采样值：headSize=8 在 FP32 下不合法、keyIn.shape[1]=65534 不能被 16 整除、
    cosSinCache.shape[1]=128 大于 headSize。修复优先下三个值各就近改一点，一条都不摘。"""
    cases = {"queryIn": _case("queryIn", dtype="fp32", shape=[8, 65536]),
             "keyIn": _case("keyIn", dtype="fp32", shape=[2, 65534]),
             "cosSinCache": _case("cosSinCache", dtype="fp32", shape=[4096, 128]),
             "headSize": _case("headSize", "attr", "int64", value=8)}
    statics = ["queryIn.shape == [8, 65536]", "keyIn.shape == [2, 65534]", "cosSinCache.shape == [4096, 128]",
               "headSize.range_value == 8"]
    constraints = [DTYPE_GUARD, "headSize.range_value > 0", "cosSinCache.shape[1] <= headSize.range_value",
                   '(cosSinCache.shape[1] % 32 == 0) if (queryIn.dtype in ["BFLOAT16", "FLOAT16"]) else (cosSinCache.shape[1] % 16 == 0)',
                   "queryIn.shape[1] % headSize.range_value == 0", "keyIn.shape[1] % headSize.range_value == 0"]
    result = _run(cases, constraints, statics, repair=True)
    assert result.dropped == []
    assert result.static_exprs == ["queryIn.shape == [8, 65536]", "keyIn.shape == [2, 65520]",
                                   "cosSinCache.shape == [4096, 16]", "headSize.range_value == 16"]
    assert result.stats["repaired"] == 3
    # 开关关闭时退化为 P1：摘种子、摘 keyIn.shape（用修复前的原始采样值）
    plain_cases = {"queryIn": _case("queryIn", dtype="fp32", shape=[8, 65536]),
                   "keyIn": _case("keyIn", dtype="fp32", shape=[2, 65534]),
                   "cosSinCache": _case("cosSinCache", dtype="fp32", shape=[4096, 128]),
                   "headSize": _case("headSize", "attr", "int64", value=8)}
    plain = _run(plain_cases, constraints, statics, repair=False)
    assert _reasons(plain) == {"headSize.range_value == 8": sp.REASON_SEED_SELF,
                               "keyIn.shape == [2, 65534]": sp.REASON_DIVISIBILITY}


def test_repair_when_scalar_is_free_finds_nearest_dim_with_a_legal_divisor():
    """没有种子（headSize 自由）：65534 的因子里没有 16 的倍数 → 就近改成 65520（= 16 × 4095）。"""
    cases = {"queryIn": _case("queryIn", dtype="fp32", shape=[8, 65536]),
             "keyIn": _case("keyIn", dtype="fp32", shape=[2, 65534]),
             "headSize": _case("headSize", "attr", "int64")}
    result = _run(cases, ROPE_CONSTRAINTS, ["queryIn.shape == [8, 65536]", "keyIn.shape == [2, 65534]"], repair=True)
    assert result.dropped == [] and result.static_exprs[1] == "keyIn.shape == [2, 65520]"
    assert cases["keyIn"].shape == [2, 65520]


def test_repair_falls_back_to_next_candidate_when_first_is_rejected(monkeypatch):
    """排第一的候选修不了（会弄坏原先成立的约束，或元素总数超限）就换下一个；都修不了才摘。"""
    cases = {"x": _case("x", shape=[16, 4]), "y": _case("y", shape=[4, 4])}
    statics = ["x.shape == [16, 4]", "y.shape == [4, 4]"]
    # 输出 y 改成 x 的 shape 会弄坏 y.shape[0] == 4 → 改输入 x 去迁就 y
    result = _run(cases, ["y.shape == x.shape", "y.shape[0] == 4"], statics, outputs={"y"}, repair=True)
    assert result.dropped == [] and result.static_exprs == ["x.shape == [4, 4]", "y.shape == [4, 4]"]
    assert result.stats["repaired"] == 1

    monkeypatch.setattr(ParamModelConfig, "TENSOR_TENSOR_ELEMENT_LIMIT", 100)
    cases = {"x": _case("x", shape=[16, 16]), "y": _case("y", shape=[1, 1])}
    result = _run(cases, ["y.shape == x.shape"], ["x.shape == [16, 16]", "y.shape == [1, 1]"],
                  outputs={"y"}, repair=True)
    # y 改成 [16, 16] 是 256 个元素，超限 → 改成把 x 缩到 y
    assert result.dropped == [] and result.static_exprs == ["x.shape == [1, 1]", "y.shape == [1, 1]"]

    # 两侧都被别的约束钉死，谁都不能改 → 摘排第一的（输出 y）
    cases = {"x": _case("x", shape=[16, 16]), "y": _case("y", shape=[1, 1])}
    result = _run(cases, ["y.shape == x.shape", "y.shape[0] == 1", "x.shape[0] == 16"],
                  ["x.shape == [16, 16]", "y.shape == [1, 1]"], outputs={"y"}, repair=True)
    assert result.repaired == [] and result.static_exprs == ["x.shape == [16, 16]"]


def test_repair_check_is_per_conjunct():
    """``A and B`` 整条为假时 A 是成立的。按整条记的话，修 B 把 A 弄坏查不出来，
    同一个采样值会被来回改两次再被摘掉（真机运行里 positions.shape 65534→4096→2 就是这么来的）。"""
    cases = {"p": _case("p", shape=[65534]), "a": _case("a", shape=[4096, 1]), "b": _case("b", shape=[2, 16])}
    statics = ["p.shape == [65534]", "a.shape == [4096, 1]", "b.shape == [2, 16]"]
    result = _run(cases, ["p.shape[-1] == a.shape[0] and p.shape[-1] == b.shape[0]"], statics, repair=True)
    assert result.dropped == []
    # 先把 p 改成 4096 满足 A；再满足 B 时 p 改成 2，A 被弄坏 → 改另一侧 a 把 A 修回来。一条不摘
    assert result.static_exprs == ["p.shape == [2]", "a.shape == [2, 1]", "b.shape == [2, 16]"]
    assert result.stats["repaired"] == 3


def test_an_input_never_follows_an_output_and_the_element_limit_still_holds():
    """p 是输出：p 改了把 A 弄坏时，不能反过来改输入 a 去迁就它；改 b 又会超过元素总数上限 → 摘 p。

    b 取 [2, 65534, 16]：原始 2,097,088 个元素（合法），而把 b.shape[0] 改成 4096 后是
    4,294,836,224 个元素，超过 TENSOR_TENSOR_ELEMENT_LIMIT（现为 2,147,483,648），
    写回被撤销。这个数在旧上限（100,000,000）下同样超限，上限再在 int32 范围内调整也不用改用例。
    """
    b_shape = [2, 65534, 16]
    cases = {"p": _case("p", shape=[65534]), "a": _case("a", shape=[4096, 1]), "b": _case("b", shape=b_shape)}
    statics = ["p.shape == [65534]", "a.shape == [4096, 1]", f"b.shape == {b_shape}"]
    result = _run(cases, ["p.shape[-1] == a.shape[0] and p.shape[-1] == b.shape[0]"], statics,
                  outputs={"p"}, repair=True)
    assert result.static_exprs == ["a.shape == [4096, 1]", f"b.shape == {b_shape}"]
    assert cases["b"].shape == b_shape                             # 超限的写回被撤销
    assert cases["a"].shape == [4096, 1]


def test_repair_switch(monkeypatch):
    monkeypatch.delenv("STATIC_PREFILTER_REPAIR", raising=False)
    monkeypatch.setattr(GlobalConfig, "STATIC_PREFILTER_REPAIR", False)
    assert static_prefilter_repair_enabled() is False
    monkeypatch.setenv("STATIC_PREFILTER_REPAIR", "on")
    assert static_prefilter_repair_enabled() is True
    monkeypatch.setenv("STATIC_PREFILTER_REPAIR", "0")
    monkeypatch.setattr(GlobalConfig, "STATIC_PREFILTER_REPAIR", True)
    assert static_prefilter_repair_enabled() is False
    monkeypatch.delenv("STATIC_PREFILTER_REPAIR")
    assert static_prefilter_repair_enabled() is True
    cases = {"x": _case("x", shape=[16, 4]), "y": _case("y", shape=[8, 4])}
    statics = ["x.shape == [16, 4]", "y.shape == [8, 4]"]
    # repair=None 跟随开关；显式传参优先
    assert _run(cases, ["y.shape == x.shape"], statics, outputs={"y"}).static_exprs == ["x.shape == [16, 4]"]
    monkeypatch.setattr(GlobalConfig, "STATIC_PREFILTER_REPAIR", False)
    assert _run(cases, ["y.shape == x.shape"], statics, outputs={"y"}, repair=True).repaired


# ---------------------------------------------------------------------------
# 连带更新：照着 X 回代出来的采样值，X 变了要跟着变
# ---------------------------------------------------------------------------


def test_repair_cascades_to_a_shape_that_was_back_substituted():
    """输出 y 先照着输入 x 改好；之后 x 自己要改，y 要跟着变，而不是让 x 的修改被判成「弄坏了 y」。"""
    cases = {"x": _case("x", shape=[4096, 1]), "y": _case("y", shape=[4, 4])}
    statics = ["x.shape == [4096, 1]", "y.shape == [4, 4]"]
    result = _run(cases, ["y.shape == x.shape", "x.shape[1] % 16 == 0"], statics, outputs={"y"}, repair=True)
    assert result.dropped == []
    assert result.static_exprs == ["x.shape == [4096, 16]", "y.shape == [4096, 16]"]
    assert cases["y"].shape == [4096, 16]


def test_without_cascade_the_input_repair_is_rejected_and_both_get_dropped():
    """只摘不修（关掉修复优先）时同样这组采样值：x、y 都要摘。对照用，说明连带更新保住了什么。"""
    cases = {"x": _case("x", shape=[4096, 1]), "y": _case("y", shape=[4, 4])}
    statics = ["x.shape == [4096, 1]", "y.shape == [4, 4]"]
    result = _run(cases, ["y.shape == x.shape", "x.shape[1] % 16 == 0"], statics, outputs={"y"}, repair=False)
    assert result.static_exprs == []


def test_repair_cascade_follows_a_chain():
    cases = {"x": _case("x", shape=[4096, 1]), "y": _case("y", shape=[4, 4]), "z": _case("z", shape=[2, 2])}
    statics = ["x.shape == [4096, 1]", "y.shape == [4, 4]", "z.shape == [2, 2]"]
    result = _run(cases, ["y.shape == x.shape", "z.shape == y.shape", "x.shape[1] % 16 == 0"], statics,
                  outputs={"y", "z"}, repair=True)
    assert result.dropped == []
    assert result.static_exprs == ["x.shape == [4096, 16]", "y.shape == [4096, 16]", "z.shape == [4096, 16]"]


def test_cascade_is_rejected_if_the_dependent_would_exceed_the_element_limit(monkeypatch):
    """x 的第 0 维改大后，照它改过的 y 会超限 → 整次修复不采纳，两边都写回原值。"""
    cases = {"x": _case("x", shape=[2, 4]), "y": _case("y", shape=[2, 1000])}
    statics = ["x.shape == [2, 4]", "y.shape == [2, 1000]"]
    result = _run(cases, ["y.shape[0] == x.shape[0]", "x.shape[0] % 4 == 0"], statics, outputs={"y"}, repair=True)
    assert result.dropped == [] and result.static_exprs == ["x.shape == [4, 4]", "y.shape == [4, 1000]"]

    monkeypatch.setattr(ParamModelConfig, "TENSOR_TENSOR_ELEMENT_LIMIT", 3000)
    cases = {"x": _case("x", shape=[2, 4]), "y": _case("y", shape=[2, 1000])}
    result = _run(cases, ["y.shape[0] == x.shape[0]", "x.shape[0] % 4 == 0"], statics, outputs={"y"}, repair=True)
    assert result.static_exprs == ["y.shape == [2, 1000]"]          # x 修不了 → 摘 x；y 写回原值
    assert cases["y"].shape == [2, 1000] and cases["x"].shape == [2, 4]


def test_divisibility_repair_also_cascades():
    """整除式就近改 keyIn.shape[1] 时，照它回代过的 out.shape 要跟着变。"""
    cases = {"queryIn": _case("queryIn", dtype="fp32", shape=[8, 65536]),
             "keyIn": _case("keyIn", dtype="fp32", shape=[2, 65534]),
             "out": _case("out", dtype="fp32", shape=[4, 4]),
             "headSize": _case("headSize", "attr", "int64")}
    statics = ["queryIn.shape == [8, 65536]", "keyIn.shape == [2, 65534]", "out.shape == [4, 4]"]
    result = _run(cases, ROPE_CONSTRAINTS + ["out.shape == keyIn.shape"], statics, outputs={"out"}, repair=True)
    assert result.dropped == []
    assert result.static_exprs == ["queryIn.shape == [8, 65536]", "keyIn.shape == [2, 65520]",
                                  "out.shape == [2, 65520]"]


# ---------------------------------------------------------------------------
# 整 shape 修复改成不同维度数：原来的维度数意图一并摘掉
# ---------------------------------------------------------------------------


def test_whole_shape_repair_to_another_rank_drops_the_stale_rank_intent():
    """输出 y 照输入 x 回代成 2 维后，``len(y.shape) == 1`` 已经不对：不摘的话 Z3 会把修好的 shape 和它
    一起摘掉，修了等于白修（随机抽样 30 个算子：203 次整 shape 修复里 95 次如此，EluBackward 50 次）。"""
    cases = {"x": _case("x", shape=[2, 3]), "y": _case("y", shape=[4])}
    statics = ["x.shape == [2, 3]", "len(x.shape) == 2", "y.shape == [4]", "len(y.shape) == 1"]
    result = _run(cases, ["y.shape == x.shape"], statics, outputs={"y"}, repair=True)
    assert result.static_exprs == ["x.shape == [2, 3]", "len(x.shape) == 2", "y.shape == [2, 3]"]
    assert _reasons(result) == {"len(y.shape) == 1": sp.REASON_RANK_FOLLOW}
    assert result.stats["dropped_rank_follow"] == 1 and result.stats["kept"] == 3
    assert cases["y"].shape == [2, 3]
    # 维度数没变的整 shape 修复不碰维度数意图
    cases = {"x": _case("x", shape=[2, 3]), "y": _case("y", shape=[4, 5])}
    statics = ["x.shape == [2, 3]", "len(x.shape) == 2", "y.shape == [4, 5]", "len(y.shape) == 2"]
    result = _run(cases, ["y.shape == x.shape"], statics, outputs={"y"}, repair=True)
    assert result.dropped == []
    assert result.static_exprs == ["x.shape == [2, 3]", "len(x.shape) == 2", "y.shape == [2, 3]", "len(y.shape) == 2"]


def test_rank_intent_comes_back_when_the_shape_repair_is_rolled_back():
    """两侧都被别的约束钉死、只能摘 shape 时：撤销要把维度数意图恢复——维度数还钉着，shape 交给 Z3。"""
    cases = {"x": _case("x", shape=[2, 3]), "y": _case("y", shape=[4])}
    statics = ["x.shape == [2, 3]", "len(x.shape) == 2", "y.shape == [4]", "len(y.shape) == 1"]
    result = _run(cases, ["y.shape == x.shape", "y.shape[0] == 4", "x.shape[0] == 2"], statics,
                  outputs={"y"}, repair=True)
    assert result.repaired == []
    assert result.static_exprs == ["x.shape == [2, 3]", "len(x.shape) == 2", "len(y.shape) == 1"]
    assert _reasons(result) == {"y.shape == [4]": sp.REASON_NON_SEED}
    assert cases["y"].shape == [4] and cases["x"].shape == [2, 3] and result.stats["dropped_rank_follow"] == 0


def test_rank_intent_follows_a_cascaded_shape_too():
    """y 先照 x 回代（维度数不变）；x 之后照 w 改成 3 维，y 连带跟着改成 3 维，y 的维度数意图也要摘。"""
    cases = {"x": _case("x", shape=[2, 3]), "y": _case("y", shape=[4, 5]), "w": _case("w", shape=[5, 6, 7])}
    statics = ["x.shape == [2, 3]", "len(x.shape) == 2", "y.shape == [4, 5]", "len(y.shape) == 2",
               "w.shape == [5, 6, 7]", "len(w.shape) == 3"]
    result = _run(cases, ["y.shape == x.shape", "x.shape == w.shape"], statics, outputs={"y"}, repair=True)
    assert result.static_exprs == ["x.shape == [5, 6, 7]", "y.shape == [5, 6, 7]", "w.shape == [5, 6, 7]",
                                   "len(w.shape) == 3"]
    assert _reasons(result) == {"len(x.shape) == 2": sp.REASON_RANK_FOLLOW,
                                "len(y.shape) == 2": sp.REASON_RANK_FOLLOW}
    assert cases["y"].shape == [5, 6, 7] and result.stats["repaired"] == 3
