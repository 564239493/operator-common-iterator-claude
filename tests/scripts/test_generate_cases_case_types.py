"""``--atk-case-types`` / ``--atk-standard`` 解析契约（``generate_cases.py``）。

规范 §2「特殊值生成默认开启」；§3「商业标准默认开启异常值生成；生态标准默认关闭」。
解析是纯函数：显式给出整体替换、缺省按标准查表、非法输入 fail-closed。
"""

from __future__ import annotations

import pytest

from scripts.generate_cases import _resolve_atk_case_types


def _resolve(raw, standard="commercial", *, coverage=True, framework="atk"):
    return _resolve_atk_case_types(raw, standard, coverage_active=coverage,
                                   framework=framework)


def test_default_commercial_skips_unimplemented_invalid():
    types, source, skipped = _resolve(None, "commercial")
    assert types == ("normal", "special")
    assert source == "default"
    assert skipped == ("invalid",)          # 缺省命中未实现类型：跳过并记录，不报错


def test_default_ecosystem():
    types, source, skipped = _resolve(None, "ecosystem")
    assert types == ("normal", "special")
    assert source == "default"
    assert skipped == ()


def test_explicit_replaces_whole_list():
    assert _resolve("normal")[0] == ("normal",)
    assert _resolve("special,normal")[0] == ("special", "normal")
    types, source, skipped = _resolve(" normal , special ")
    assert types == ("normal", "special")
    assert source == "explicit"
    assert skipped == ()


@pytest.mark.parametrize("raw", [
    "normal,bogus",      # 未知类型
    "normal,normal",     # 重复
    "normal,,special",   # 空项
    ",",                 # 全空
    "invalid",           # 显式要求未实现类型
    "normal,invalid",
])
def test_illegal_inputs_fail_closed(raw):
    with pytest.raises(SystemExit):
        _resolve(raw)


def test_requires_atk_coverage():
    # 未开 coverage：缺省 = 旧链路只生成正常用例；显式传了报错
    assert _resolve(None, coverage=False) == (("normal",), "legacy", ())
    with pytest.raises(SystemExit):
        _resolve("normal,special", coverage=False)


def test_ttk_ignores_the_switch():
    assert _resolve("special", framework="ttk") == (("normal",), "ignored", ())
    assert _resolve(None, framework="ttk") == (("normal",), "ignored", ())
