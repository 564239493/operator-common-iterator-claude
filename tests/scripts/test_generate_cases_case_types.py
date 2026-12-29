"""``--atk-case-types`` / ``--atk-standard`` 解析契约（``generate_cases.py``）。

解析是纯函数：显式给出整体替换、缺省按标准查表、非法输入 fail-closed。
"""

from __future__ import annotations

import pytest

from scripts.generate_cases import _resolve_atk_case_types


def _resolve(raw, standard="commercial", *, coverage=True, framework="atk"):
    return _resolve_atk_case_types(raw, standard, coverage_active=coverage,
                                   framework=framework)


def test_default_commercial_includes_invalid():
    types, source = _resolve(None, "commercial")
    assert types == ("normal", "special", "invalid")
    assert source == "default"


def test_default_ecosystem():
    types, source = _resolve(None, "ecosystem")
    assert types == ("normal", "special")
    assert source == "default"


def test_explicit_replaces_whole_list():
    assert _resolve("normal")[0] == ("normal",)
    assert _resolve("special,normal")[0] == ("special", "normal")
    assert _resolve("invalid")[0] == ("invalid",)
    assert _resolve("normal,invalid")[0] == ("normal", "invalid")
    types, source = _resolve(" normal , special ")
    assert types == ("normal", "special")
    assert source == "explicit"


@pytest.mark.parametrize("raw", [
    "normal,bogus",      # 未知类型
    "normal,normal",     # 重复
    "normal,,special",   # 空项
    ",",                 # 全空
])
def test_illegal_inputs_fail_closed(raw):
    with pytest.raises(SystemExit):
        _resolve(raw)


def test_requires_atk_coverage():
    # 未开 coverage：缺省 = 旧链路只生成正常用例；显式传了报错
    assert _resolve(None, coverage=False) == (("normal",), "legacy")
    with pytest.raises(SystemExit):
        _resolve("normal,special", coverage=False)


def test_ttk_ignores_the_switch():
    assert _resolve("special", framework="ttk") == (("normal",), "ignored")
    assert _resolve(None, framework="ttk") == (("normal",), "ignored")
