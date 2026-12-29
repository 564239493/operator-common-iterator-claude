import re

import os
import torch


class GlobalConfig:
    """全局配置"""
    # 默认配置文件路径
    CONFIG_FILES_BASE_PATH = ""
    # 默认用例json数据保存路径
    CASE_RESULT_SAVE_PATH = r"../data/output"
    # 默认rule.json数据保存路径
    RULE_DATA_SAVE_PATH = r"../data/input/rule"
    # 参数语义角色识别保存路径
    PARAM_ROLE_RESULT_SAVE_PATH = r"../data/input/param_semantic_role"
    # 解析参数语义角色定义文件中的模型类型标签，即global_role_definition.json
    ROLE_RULE_TYPE_KEY = "type"
    # 对于可选参数，以OPTIONAL_PARAM_PROBABILITY的概率选择是否为其赋值
    OPTIONAL_PARAM_PROBABILITY = 0.5
    # 每个用例使用Z3求解次数的上限，如果每个算子使用Z3求解次数的次数超出该上限，则终止求解过程，输出已有用例，并通知工作人员查看是否约束冲突导致无解
    Z3_SOLVE_TIME_LIMIT = 500
    # 确定性预检摘除是否开启
    STATIC_PREFILTER_ENABLED = True
    # 确定性预检修复优先是否开启
    STATIC_PREFILTER_REPAIR = True
    # 没有声明 array_length 的列表参数：组合阶段推导候选长度、求解阶段先按这个上限求解时共用。
    # 求解阶段只有“确实是被这个上限卡住才无解”时，才会去掉上限重新求解。
    LENGTH_CANDIDATE_MAX = 8
    # 组合行给出的长度比候选上限大时，求解上限最多放宽到这个值；再大仍按候选上限处理。
    # 放得太宽会让 all()/any() 按长列表展开，实测 128 行稳定超时（aclnnSparseLightningIndexerGradKLLossV2）。
    LENGTH_ROW_RAISE_MAX = 32
    # 组合阶段推导候选长度时，相关列取值的组合数超过这个值就不推导，长度留空交给求解阶段。
    LENGTH_WITNESS_COMBO_MAX = 2000
    # 组合阶段是否按约束推导未声明列表的长度候选；关闭后这类列表一律不建 length 列。
    LENGTH_DERIVE_ENABLED = True
    # 由 dim_axes.json 匹配到场景的算子，shape 乘积不再受上限限制；其它算子照常受限。
    DIM_AXES_ELEMENT_LIMIT_EXEMPT = False
    # 特殊值（SPECIAL_VALUE）生成：允许张量维度取 0 的参数名集合。
    # 默认空集 = 行为与改动前完全一致；只在特殊值求解期间由
    # atk_coverage.special_value.generate.special_value_solver_scope 临时设置，退出时无条件恢复。
    SPECIAL_VALUE_ALLOW_ZERO_DIM: frozenset = frozenset()
    # ATK 覆盖规则 v2 的新路径（atk_coverage）的单维上限：262145（39 个优选轴值里最大的）。
    # None = 旧路径，仍按 65535；新路径在 correct_case 里临时设值，用完恢复。
    ATK_COVERAGE_SHAPE_DIM_CAP = None
    # ATK 覆盖新路径：把约束转换失败（fail-closed 丢弃）的原因收集进生成报告（默认关闭，旧路径不变）
    ATK_COVERAGE_RECORD_CONVERSION_FAILURES = False
    # 不区分平台时，代码通用平台的关键字
    COMMON_PLATFORM = "common"


def length_candidate_max() -> int:
    """没有声明长度的列表，候选长度最大取多少：优先读环境变量 LENGTH_CANDIDATE_MAX，至少为 1。"""
    raw = os.environ.get("LENGTH_CANDIDATE_MAX")
    if raw is not None and raw.strip().isdigit():
        return max(1, int(raw.strip()))
    return max(1, int(GlobalConfig.LENGTH_CANDIDATE_MAX))


def length_derive_enabled() -> bool:
    """组合阶段是否按约束推导候选长度：优先读环境变量 LENGTH_DERIVE（0/false/off/no 表示关闭）。"""
    raw = os.environ.get("LENGTH_DERIVE")
    if raw is not None and raw.strip():
        return raw.strip().lower() not in ("0", "false", "off", "no")
    return bool(GlobalConfig.LENGTH_DERIVE_ENABLED)


class ParamModelConfig:
    """参数模型配置"""
    # shape模型配置文件路径 —— 相对于 ``agent.generators`` 包目录的绝对路径，
    # 避免上层进程的工作目录不同导致找不到 config。
    _GENERATORS_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    SHAPE_DEFINITIONS_FILE_PATH = os.path.join(
        _GENERATORS_DIR, "configs", "shape_definitions.json"
    )
    # tensor填充值模型配置文件路径
    GLOBAL_ROLE_DEFINITIONS_PATH = os.path.join(
        _GENERATORS_DIR, "configs", "global_role_definitions.json"
    )
    # tensor shape中的每一维可以取得最大值
    TENSOR_SHAPE_MAX_VALUE = 65535
    # tensor shape中的每一维可以取到的最小值
    TENSOR_SHAPE_MIN_VALUE = 1
    # tensor中所有元素个数上限，即shape中所有元素的乘积
    TENSOR_TENSOR_ELEMENT_LIMIT = 2_147_483_648
    # tensorList元素总数上限 = 单个tensor的shape乘积 × 张量个数
    TENSOR_LIST_TOTAL_ELEMENT_LIMIT = 2_500_000_000
    # 不被 TENSOR_SHAPE_MAX_VALUE 单维限制的 shape 候选池
    SHAPE_DIM_CAP_EXEMPT_POOLS = ["vocab_size"]
    # tensor shape数据模型中用于区分高维和低维的边界，小于此值为低维矩阵，对应shape建模配置文件中的small_integers，
    # 否则为高维矩阵，对应配置文件中的high_dimensional_shape
    TENSOR_HIGH_DIMENSION_BOUNDARY = 4
    # 这里为啥取5
    RANDOM_GENERATE_SHAPE_TIME_LIMIT = 5
    # 当shape_definitions.json中没有对Has_Large_Size的策略定义时，此策略下shape可以取的最大值，仅在Has_Large_Size策略中使用
    DEFAULT_LARGE_FIX_DIM = 4096
    # 默认的数据语义角色，仅在参数数据语义角色缺失时使用
    DEFAULT_PARAM_ROLE = "role_data_generic"
    # 默认的tensor填充值模型，仅在输入的填充值模型缺失时使用
    DEFAULT_PARAM_RANGE_RULE = [{"type": "Static", "value": 0.0, "weight": 1.0}]
    # 默认的参数类型，只有在规则数据中未解析到参数type相关规则时才会使用
    DEFAULT_ATK_TYPE = "attr"
    # 默认的参数数据类型，只有在规则数据中未解析到dtype相关规则时才会使用
    DEFAULT_PARAM_DTYPE = "fp16"
    # 默认的参数数据类型，原始文档中的名称
    DEFAULT_PARAM_DTYPE_DTYPE_IN_ORIGINAL_DOC = "FLOAT16"
    # 默认的参数数据类型集合，当文档中无法提取到数据类型的集合时，使用此变量
    DEFAULT_PARAM_DTYPE_SET = ["FLOAT16", "FLOAT32", "FLOAT64", "BFLOAT16", "INT16", "INT8", "INT32", "INT64", "UINT8",
                               "UINT16", "UINT32", "UINT64", "INT4"]
    # 默认的tensor维度值，只有在规则数据中未解析到dim相关的规则时才会使用
    DEFAULT_TENSOR_SHAPE_DIM = 1
    # 非tensor类的数据的range_value默认值
    SHAPE_DIM_VALUES = [1, 2, 4, 8, 32, 128, 1024]
    # 默认的tensor维度值最小值，只有在规则数据中未解析到dim相关的规则时才会使用
    DEFAULT_TENSOR_SHAPE_DIM_MIN = 1
    # 默认的tensor的维度值集合，在文档中如果提取不出来关于dimension的取值集合，那就按照默认的[1,2,3,4,5,6,7,8]设置
    DEFAULT_TENSOR_SHAPE_SET = [1, 2, 3, 4, 5, 6, 7, 8]
    # 默认的tensor维度值最大值，只有在规则数据中未解析到dim相关的规则时才会使用
    DEFAULT_TENSOR_SHAPE_DIM_MAX = 8
    # 默认数组类参数的长度
    DEFAULT_LIST_LENGTH = 1
    # 整型小区间枚举化阈值：跨度 ≤8 时物化为枚举值（0-2/0-5 等取值范围语义）
    _SMALL_RANGE_ENUM_MAX_SPAN = 8
    # tensor shape每一维取值模型全集
    DIM_VALUE_PROFILE_LIST = ["Has_Large_Size", "Has_Size_1", "Has_Odd_Size", "Typical"]
    # 定义属于float, int, bool等可枚举的数据类型
    FLOAT_DTYPE = ["fp16", "fp32", "fp64", "bf16", "fp", "double", "hifloat8", "float8_e5m2", "float8_e4m3fn",
                   "float8_e8m0", "float6_e3m2", "float8_e4m3fn", "float6_e2m3", "float4_e2m1", "float4_e1m2"]
    INT_DTYPE = ["int", "int16", "int8", "int32", "int64", "uint8", "uint16", "uint32", "uint64", "int4"]
    BOOL_DTYPE = ["bool"]
    STRING_DTYPE = ["string"]

    # 数值类参数以及bool类参数填充值模型全集
    FLOAT_TENSOR_DATA_PROFILE = ["Typical", "PosNormal", "NegNormal", "Zero", "One",
                                 "SubNormal"]
    FLOAT_POS_TENSOR_DATA_PROFILE = ["Typical", "PosNormal", "One", "SubNormal"]
    FLOAT_NEG_TENSOR_DATA_PROFILE = ["Typical", "NegNormal", "Zero"]
    INT_TENSOR_DATA_PROFILE = ["Pos", "Neg", "Zero", "One", "Max", "Min"]
    INT_POS_DATA_PROFILE = ["Pos", "One", "Max"]
    INT_NEG_DATA_PROFILE = ["Neg", "Zero", "Min"]

    BOOL_DATA_PROFILE = [True, False]
    # tensor类型参数数据type
    TENSOR_ATK_TYPE = ["tensor", "tensors"]
    # 数组类参数的数据类型
    LIST_ATK_TYPE = ["tensors", "scalars", "attrs"]
    # 标量参数的数据类型
    SCALAR_ATK_TYPE = ["scalar", "attr"]
    # 严格应用人工规则修正的参数间约束类型
    COMBINATION_USE_CONSTRAINT_TYPE = ["shape_equality", "type_equality", "format_equality"]
    # STRICT_CONSTRAINT_TYPE = ["shape_equality", "type_equality"]
    STRICT_CONSTRAINT_TYPE = []
    # 参数format可取值
    FORMAT_VALUE_LIST = ["nchw", "nhwc", "nc", "cn", "fractal_nz", "nchw16", "nchw8", "chwn8", "nhwc8", "nhwc16"]
    # 参数模型定义中不涉及的参数value值
    NOT_RELEVANT_PARAM_VALUE = "N/A"
    # 暂不支持的数据类型
    UNSUPPORT_DTYPE = ["COMPLEX64", "COMPLEX128"]


class DataMatchMap:
    """配置各类数据映射字典"""
    # 在生成实际数据的时候使用，用于设置tensor中数值的数据类型
    TENSOR_DTYPE_TRANSFER_TORCH_MAP = {"ACL_FLOAT": torch.float, "ACL_FLOAT16": torch.float16, "ACL_INT8": torch.int8,
                                       "ACL_INT32": torch.int32, "ACL_UINT8": torch.uint8, "ACL_INT16": torch.int16,
                                       "ACL_UINT16": torch.uint16, "ACL_UINT32": torch.uint32, "ACL_INT64": torch.int64,
                                       "ACL_UINT64": torch.uint64, "ACL_DOUBLE": torch.float64, "ACL_BOOL": torch.bool,
                                       "ACL_STRING": str, "ACL_COMPLEX64": torch.complex64,
                                       "ACL_COMPLEX128": torch.complex128,
                                       "ACL_BF16": torch.bfloat16, "ACL_INT4": torch.int, "ACL_UINT1": torch.uint8,
                                       "ACL_COMPLEX32": torch.complex32, "FLOAT": torch.float32,
                                       "FLOAT16": torch.float16,
                                       "FLOAT32": torch.float32, "FLOAT64": torch.float64, "BFLOAT16": torch.bfloat16,
                                       "float32": torch.float32, "float16": torch.float16, "float64": torch.float64,
                                       "bfloat16": torch.bfloat16, "INT4": torch.int, "INT8": torch.int8,
                                       "INT16": torch.int16, "INT32": torch.int32, "UINT8": torch.uint8,
                                       "UINT16": torch.uint16, "UINT32": torch.uint32, "UINT64": torch.uint64,
                                       "INT64": torch.int64, "COMPLEX64": torch.complex64,
                                       "COMPLEX128": torch.complex128,
                                       "DOUBLE": torch.float64}

    # 在case_config中只生成数据生成方法字段，不生成实际数据时使用，用于适配ATK框架
    ACL_DTYPE_TRANSFER_TENSOR_MAP = {"INT4": "int4", "int4": "int4", "INT8": "int8", "int8": "int8", "int8_t": "int8",
                                     "INT16": "int16", "INT32": "int32", "int32": "int32",
                                     "UINT8": "uint8", "uint8": "uint8", "INT": "int64", "uint64": "uint64", "uint64_t": "uint64",
                                     "UINT16": "uint16", "UINT32": "uint32", "UINT64": "uint64", "INT64": "int64",
                                     "BFLOAT16": "bf16", "bfloat16":"bf16", "BF16": "bf16","bf16":"bf16", "FLOAT16": "fp16", "FLOAT32": "fp32", "FLOAT64": "fp64",
                                     "float32": "fp32", "float16": "fp16", "float64": "fp64", "COMPLEX64": "complex64",
                                     "COMPLEX128": "complex128", "FLOAT": "fp32", "DOUBLE": "fp64", "char": "string",
                                     "ACL_FLOAT16": "fp16", "float": "fp32",
                                     "ACL_FLOAT32": "fp32", "ACL_FLOAT64": "fp64", "ACL_FLOAT": "fp32",
                                     "ACL_BF16": "bf16", "BOOL": "bool", "STRING": "string", "CHAR": "string", "str": "string",
                                     "string": "string", "bool": "bool", "double": "fp64", "int64_t": "int64",
                                     "int64": "int64", "int": "int64", "HIFLOAT8": "hifloat8","HFLOAT8":'hifloat8',
                                     "ACL_HIFLOAT8": "hifloat8", "FLOAT8_E5M2": "float8_e5m2",
                                     "ACL_FLOAT8_E5M2": "float8_e5m2", "FLOAT8_E4M3FN": "float8_e4m3fn",
                                     "ACL_FLOAT8_E4M3FN": "float8_e4m3fn", "FLOAT8_E8M0": "float8_e8m0",
                                     "ACL_FLOAT8_E8M0": "float8_e8m0", "FLOAT6_E3M2": "float6_e3m2",
                                     "ACL_FLOAT6_E3M2": "float6_e3m2", "FLOAT6_E2M3": "float6_e2m3",
                                     "ACL_FLOAT6_E2M3": "float6_e2m3", "FLOAT4_E2M1": "float4_e2m1",
                                     "ACL_FLOAT4_E2M1": "float4_e2m1", "FLOAT4_E1M2": "float4_e1m2",
                                     "ACL_FLOAT4_E1M2": "float4_e1m2",
                                     "float8_e4m3fn": "float8_e4m3fn", "float8_e5m2": "float8_e5m2",
                                     "float8_e8m0": "float8_e8m0", "hifloat8": "hifloat8",
                                     "float6_e3m2": "float6_e3m2", "float6_e2m3": "float6_e2m3",
                                     "float4_e2m1": "float4_e2m1", "float4_e1m2": "float4_e1m2"}

    # 在case_config中只生成数据生成方法字段，不生成实际数据时使用，用于适配ATK框架
    ACL_DTYPE_TRANSFER_SCALAR_MAP = {"INT4": "int4", "int4": "int4", "INT8": "int8", "int8": "int8", "int8_t": "int8",
                                     "INT16": "int16", "INT32": "int32", "int32": "int32",
                                     "UINT8": "uint8", "uint8": "uint8", "INT": "int32", "uint64": "uint64",
                                     "uint64_t": "uint64",
                                     "UINT16": "uint16", "UINT32": "uint32", "UINT64": "uint64", "INT64": "int64",
                                     "BFLOAT16": "bf16", "bfloat16": "bf16", "BF16": "bf16", "bf16": "bf16",
                                     "FLOAT16": "fp16", "FLOAT32": "fp32", "FLOAT64": "fp64",
                                     "float32": "fp32", "float16": "fp16", "float64": "fp64", "COMPLEX64": "complex64",
                                     "COMPLEX128": "complex128", "FLOAT": "fp32", "DOUBLE": "double", "char": "string",
                                     "ACL_FLOAT16": "fp16", "float": "fp32",
                                     "ACL_FLOAT32": "fp32", "ACL_FLOAT64": "fp64", "ACL_FLOAT": "fp32",
                                     "ACL_BF16": "bf16", "BOOL": "bool", "STRING": "string", "CHAR": "string",
                                     "str": "string",
                                     "string": "string", "bool": "bool", "double": "double", "int64_t": "int64",
                                     "int64": "int64", "int": "int32", "HIFLOAT8": "hifloat8", "HFLOAT8": 'hifloat8',
                                     "ACL_HIFLOAT8": "hifloat8", "FLOAT8_E5M2": "float8_e5m2",
                                     "ACL_FLOAT8_E5M2": "float8_e5m2", "FLOAT8_E4M3FN": "float8_e4m3fn",
                                     "ACL_FLOAT8_E4M3FN": "float8_e4m3fn", "FLOAT8_E8M0": "float8_e8m0",
                                     "ACL_FLOAT8_E8M0": "float8_e8m0", "FLOAT6_E3M2": "float6_e3m2",
                                     "ACL_FLOAT6_E3M2": "float6_e3m2", "FLOAT6_E2M3": "float6_e2m3",
                                     "ACL_FLOAT6_E2M3": "float6_e2m3", "FLOAT4_E2M1": "float4_e2m1",
                                     "ACL_FLOAT4_E2M1": "float4_e2m1", "FLOAT4_E1M2": "float4_e1m2",
                                     "ACL_FLOAT4_E1M2": "float4_e1m2",
                                     "float8_e4m3fn": "float8_e4m3fn", "float8_e5m2": "float8_e5m2",
                                     "float8_e8m0": "float8_e8m0", "hifloat8": "hifloat8",
                                     "float6_e3m2": "float6_e3m2", "float6_e2m3": "float6_e2m3",
                                     "float4_e2m1": "float4_e2m1", "float4_e1m2": "float4_e1m2"}



    # 如果type字段在ACL_TYPE_TRANSFER_ATK_MAP中，则转换为MAP中的值，否则默认为attr
    ACL_TYPE_TRANSFER_ATK_MAP = {"aclTensor": "tensor", "aclScalar": "scalar", "aclIntArray": "attrs",
                                 "aclFloatArray": "attrs", "aclBoolArray": "attrs", "aclTensorList": "tensors",
                                 "aclScalarList": "scalars"}

    PLATFORM_MAP = {"Atlas A3 训练系列产品/Atlas A3 推理系列产品": "A3_train_series_or_A3_infer_series",
                    "Atlas A2 训练系列产品/Atlas A2 推理系列产品": "A2_train_series_or_A2_infer_series",
                    "Atlas 200I/500 A2 推理产品": "Atlas_200_or_A2_infer_product",
                    "Atlas 推理系列产品": "Atlas_infer_series", "Atlas 训练系列产品": "Atlas_train_series"}
    # 构建参数具体值到模型名称的映射，如果不在此映射表中，则根据role识别名称确定
    PARAM_VALUE_TO_ROLE_MODEL = {0: "Zero", 1: "One"}
    # 表达式中的关键词替换
    EXPR_KEYWORD_REPLACE = {"'nullptr'": None, 'TRUE': True,
                            'FALSE': False, }
    # 约束类型映射关系表
    CONSTRAINT_TYPE_MAP = {"shape": ["shape_equality", "shape_broadcast", "shape_choice", "shape_dependency"],
                           "dtype": ["type_equality", "type_dependency"],
                           "range_values": ["presence_dependency", "value_dependency"]}
    # 构建Z3变量的时候，初始化时，需要根据不同的变量类型以及数据类型，将ACL_TYPE_TRANSFER_ATK_MAP中的value值映射到Z3中定义的var_type,
    # 当前Z3的变量类型只支持tensor、scalar、list，对于scalar, list,.数据类型只支持：int、float、bool
    Z3_VAR_TYPE_MAP = {"tensor": "tensor", "tensors": "tensor_list", "scalar": "scalar", "scalars": "list",
                       "attr": "scalar",
                       "attrs": "list"}
    # 根据参数数据类型设置可取值范围，防止未提供取值范围约束时，求解结果中的取值范围超出可表示上限
    DTYPE_SPECS = {
        "int4": (-8, 7, True), "uint4": (0, 15, True), "int": (-32768, 32767, True),
        "int8": (-128, 127, True), "uint8": (0, 255, True),
        "int16": (-32768, 32767, True), "int32": (-2 ** 31, 2 ** 31 - 1, True),
        "uint32": (0, 2 ** 32 - 1, True), "uint64": (0, 2 ** 64 - 1, True),
        "uint16": (0, 65535, True), "int64": (-2 ** 63, 2 ** 63 - 1, True),
        "bf16": (-3.389e38, 3.389e38, False),
        "fp16": (-65504, 65504, False), "float": (-3.4e38, 3.4e38, False),
        "fp32": (-3.4e38, 3.4e38, False), "fp64": (-1.797e308, 1.797e308, False),
        "double": (-1.797e308, 1.797e308, False), "hifloat8": (-32768, 32768, False),
        "float8_e5m2": (-57344, 57344, False), "float8_e4m3fn": (-448, 448, False),
        "float8_e8m0": (-1.70e38, 1.70e38, False), "float6_e3m2": (-28, 28, False), "float6_e2m3": (-7.5, 7.5, False),
        "float4_e2m1": (-6, 6, False), "float4_e1m2": (-3.5, 3.5, False),
        "bool": (None, None, None), "string": (None, None, None)
    }

    # 异常类的参数range_value转换为对应的模型名字
    ABNORMAL_RANGE_VALUE_MAP = {"nan": "NaN", "inf": "PosInf", "-inf": "NegInf"}
