"""
算子规则 JSON 的 Pydantic 数据模型定义（新版）
用于严格校验 JSON 数据结构和类型
"""
from enum import Enum
from typing import Any, Dict, List

from pydantic import BaseModel, Field


class InterConstraintsRuleType(str, Enum):
    """参数见约护士类型枚举"""
    SHAPE_BROADCAST = "shape_broadcast"
    SHAPE_CHOICE = "shape_choice"
    SHAPE_EQUALITY = "shape_equality"
    SHAPE_DEPENDENCY = "shape_dependency"
    SHAPE_VALUE_DEPENDENCY = "shape_value_dependency"
    TYPE_DEPENDENCY = "type_dependency"
    TYPE_EQUALITY = "type_equality"
    VALUE_DEPENDENCY = "value_dependency"
    FORMAT_EQUALITY = "format_equality"
    PRESENCE_DEPENDENCY = "presence_dependency"
    PARAMETER_REPRESENTATION = "parameter_representation"

# ==================== 通用值模型 ====================

class ValueWithSrcText(BaseModel):
    """带 src_text 来源信息的通用值字段"""
    value: bool | str | List[str] | List[List[int]] | List[Any] | int | float = Field(..., description="字段值")
    src_text: str = Field(default="", description="来源文本")
    type: str | None = Field(default=None, description="range_value的type说明，可取值：enum(表示枚举), range(表示范围)")

    model_config = {"extra": "forbid"}


class ParamAttributes(BaseModel):
    """参数信息模型（按平台区分，通用结构）"""
    description: str = Field(default="", description="参数描述")
    type: ValueWithSrcText | str = Field(..., description="参数类型")
    format: ValueWithSrcText | str = Field(..., description="参数格式")
    is_optional: ValueWithSrcText | str = Field(..., description="是否可选")
    is_support_discontinuous: ValueWithSrcText | str = Field(..., description="是否支持非连续")
    is_operator_param: ValueWithSrcText | str = Field(..., description="是否为算子参数")
    array_length: ValueWithSrcText | str = Field(default="N/A", description="数组长度（可能为字符串或对象）")
    array_length_expr: ValueWithSrcText | str = Field(
        default="N/A",
        description=(
            "数组长度的条件取值表达式（文档要求 (1)/(B)/(>B) 等符号/关系长度时使用）。"
            "value 为候选列表，元素可为整数、dim_axes 场景轴表达式（如 \"B\"、\">B\"、"
            "\"B + 1\"），也可为参数锚点形式（如 \"query.shape[0]\"、\">query.shape[0]\"）。"
            "生成时按用例轮转候选得到长度偏好，并与 shape 一同交给 Z3 求解。"
            "array_length 已给出静态长度时忽略本字段。"
        ),
    )
    dtype: ValueWithSrcText | str = Field(..., description="支持的数据类型")
    dimensions: ValueWithSrcText | str = Field(..., description="维度信息")
    shape_axes: ValueWithSrcText | str = Field(
        default_factory=lambda: ValueWithSrcText(value=[], src_text=""),
        description=(
            "张量轴序（List[Any]：字符串=dim_axes 场景轴名，整数=常量维）。当该张量未在"
            "dim_axes 场景 layouts 中声明时，生成器据此用场景轴值组装 shape（如 "
            "learnableSink=[\"N\"]、pseShift=[\"B\",\"N\",\"S\",\"S_k\"]）。[]/\"N/A\"=无轴绑定，"
            "回退文档/角色 shape"
        ),
    )
    allowed_range_value: ValueWithSrcText | str = Field(default_factory=lambda : ValueWithSrcText(value=[], src_text=""), description="允许的取值范围")
    transpose_id: ValueWithSrcText | str = Field(
        default_factory=lambda: ValueWithSrcText(value=[], src_text=""),
        description=(
            "转置 perm 候选集（List[List[int]]，full-form）：permute(物理shape S, perm)=="
            "逻辑视图 L（非转置规范布局）；约束表达式统一按 L 书写；[]或\"N/A\"=无转置语义"
        ),
    )
    storage_layout: ValueWithSrcText | str = Field(
        default_factory=lambda: ValueWithSrcText(value=[], src_text=""),
        description=(
            "分块存储（NZ 等）物理布局轴表达式清单（List[str] 或按转置态选择的分支 "
            "List[{transposed: bool, axes: List[str]}]，按物理轴顺序）；s0..sN 引用该"
            "张量逻辑视图 shape 轴，t 引用转置态（1/0）；生成阶段求值为用例 "
            "storage_shape（shape 字段承载逻辑 viewShape）；[]或N/A=无分块存储语义"
            "（storage==view，旧产物行为不变）"
        ),
    )
    value_expr: ValueWithSrcText | str = Field(
        default="N/A",
        description=(
            "标量参数通用取值表达式（引用命名轴/参数，如 \"1/sqrt(query.D)\"）。"
            "生成阶段在 shape/标量解析后按白名单求值写入该标量 range_values；"
            "N/A/空=不派生（保持原有角色/取值逻辑）。支持 + - * / ** 、sqrt()、"
            "tensor.axis、tensor.shape[i]、已解标量名。"
        ),
    )
    default_value: ValueWithSrcText | str = Field(
        default="N/A",
        description=(
            "可选标量（int/float/bool，必要时 string）的默认值：优先取文档『默认值X』；"
            "文档未给时取算子调用示例里该参数实参的值。生成阶段即使该可选标量选择『不传』"
            "也强制以该默认值写入用例（避免下游把缺席当 None）。N/A=未提供；张量可选参数"
            "默认省略(None)，不需要此字段。"
        ),
    )

    model_config = {"extra": "forbid"}


# ==================== 参数间约束 ====================

class InterParamConstraint(BaseModel):
    """参数约束条目"""
    id: str | None = Field(default=None, description="约束条目唯一标识（格式 C-<NNN>，全局唯一）")
    expr_type: str = Field(..., description="约束表达式类型")
    expr: str = Field(..., description="约束表达式")
    relation_params: List[str] = Field(..., description="涉及的参数列表")
    src_text: str = Field(default="", description="来源文本")
    src_txt_line: List[int] = Field(
        default_factory=list,
        description=(
            "约束来源在算子文档快照中的行号数组（1-based、升序，与 src_text 引用的"
            "条款一一对应；补充来源条目对应补充文档行号；旧产物允许空数组）"
        ),
    )
    origin: str = Field(default="doc", description="约束来源:doc(文档提取)")

    model_config = {"extra": "forbid"}


# ==================== 返回值信息 ====================

class ReturnInfoItem(BaseModel):
    """返回值信息"""
    return_value: str = Field(..., description="返回值标识")
    error_code: int = Field(..., description="错误码")
    description: List[str] = Field(default_factory=list, description="错误描述列表")

    model_config = {"extra": "forbid"}


# ==================== 顶层模型 ====================

class OperatorRule(BaseModel):
    """算子规则顶层模型（通用）"""
    operator_name: str = Field(..., description="算子名称")
    function_explanation: str = Field(..., description="功能说明")
    product_support: List[str] = Field(..., description="支持的产品列表")
    function_signature: str = Field(..., description="函数签名")
    deterministic_computing: Dict[str, ValueWithSrcText] | str | ValueWithSrcText = Field(
        default_factory=dict, description="确定性计算信息（按平台）"
    )
    inputs: Dict[str, Dict[str, ParamAttributes]] | Dict[str, ParamAttributes]= Field(
        default_factory=dict, description="输入参数信息（参数名 -> 平台 -> 参数详情）"
    )
    outputs: Dict[str, Dict[str, ParamAttributes]] | Dict[str, ParamAttributes] = Field(
        default_factory=dict, description="输出参数信息（参数名 -> 平台 -> 参数详情）"
    )
    constraints_in_parameters: Dict[str, List[InterParamConstraint]] | List[InterParamConstraint] = Field(
        default_factory=dict, description="参数内约束（按平台）"
    )
    return_info: List[ReturnInfoItem] = Field(
        default_factory=list, description="返回值信息"
    )
    dtype_support_description: Dict[str, List[Dict[str, str]]] | List[Dict[str, str]] = Field(
        default_factory=dict, description="数据类型支持描述(按平台区分)"
    )
    format_support_description: Dict[str, List[Dict[str, str]]] | List[Dict[str, str]] = Field(
        default_factory=dict, description="数据格式支持描述(按平台区分)"
    )

    model_config = {"extra": "forbid"}
