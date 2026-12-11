---
module: non_tensor_fallback_range
scope: reference
description: 非张量参数（aclScalar / aclIntArray / 整型 / 浮点）在文档没给取值范围（或只给单边不等式）时的兜底取值范围——按参数实际含义给出建议值域；文档优先、描述优先，仅作参考
default_load: false
triggers:
  - kind: doc_contains
    value: "<td[^>]*>[^<]*(?:aclIntArray|aclScalar|aclFloatArray|aclBoolArray)[^<]*</td>|<td[^>]*>(?:INT64|INT32|INT16|INT8|INT|BOOL|DOUBLE|STRING)</td>|<td[^>]*>[^<]*[（(](?:int64_t|int32_t|uint64_t|uint32_t|double|float|bool)[）)][^<]*</td>"
depends_on: [allowed_range]
---

# 非张量参数的兜底取值范围（仅在文档没给取值范围时参考）

> 背景：文档对某个非张量参数没给有上下限的取值范围、离散的候选值或固定值时，生成器只能用 dtype 的表示范围兜底（int64 即 ±2^63），求解时大量用例出现极值。
> 本模块按参数的**实际含义**给出建议的取值范围。它只是建议：**文档优先、描述优先、拿不准就放宽或不写**。
> 本文说“文档给了取值范围”指文档写明上下限（如 `[0, 1]`、`1~256`）或离散的候选值；只写“大于0”这类单边不等式的，按“没给”处理。

## §何时用、怎么判断

1. **对象**：非张量参数——`aclScalar`、`aclIntArray`、`aclFloatArray`、`aclScalarList`，
   以及「数据类型」列为 `INT64`/`INT32`/`DOUBLE`/`FLOAT`/`BOOL` 或参数名括号里带 C 类型 （`seed（int64_t）`）的参数。
   张量的数据取值范围（`range_values`）不走本模块。
2. **条件**：文档对该参数**没有**给出上下限、离散的候选值或固定值——「取值范围」列为空或 `-`， 或只写了单边不等式（“大于0”“不超过…”）。
   文档给了 → 按文档，不用本表。
3. **判断属于哪一类，看三处**：参数名、「描述」列、「使用说明」列。名字相同而含义不同时以描述为准。
   例：`k` 在 MoeGating 系是 topk 个数，在 aclnnTopk 是“计算维度上输出的极值个数”、上界是 `self.size(dim)`；
   `scale` 在注意力里是 D^-0.5，在量化里是 `(Rmax-Rmin)/(Qmax-Qmin)`，可远大于 1；
   `stride` 在卷积/池化里是窗口步长，在 StridedSlice 里是可负的切片步长。
4. **文档优先的三种情形**：
   (a) 文档有示例值 / 建议值 / 默认值且不在本表范围内 → 以文档为准，放宽到包含它或不写；
   (b) 上界依赖别的参数（“小于 self 对应维度”“`[0, self.size(dim)]`”“`[-self.dim(), self.dim()-1]”）→ 写 `constraints_in_parameters` 表达式，**不**写固定的数值范围；
   (c) 文档写明“只支持传入 X”“当前仅支持 X” → 固定值 / 枚举，不用本表。
5. **不套用**（保持文档原样，不写取值范围）：
   - 文档建议传入某个很大的固定值来表示“不限制”的参数：如 `preTokens`/`nextTokens` 的使用说明写“不特意指定时建议传入2147483647”“建议值2^63-1”，这个值合法且常用，任何上限都会误拦；
   - 由多个值拼接组成的参数：如 `groupSize` 的使用说明写“由groupSizeM、groupSizeN、groupSizeK三个值拼接组成，每个值占16位，共占用int64_t类型groupSize的低48位”，合法值到 2^48；
   - 使用说明写明由框架传入的参数：“由框架根据state_cache的实际stride传入”的 `stateCacheStrideDim0`，
     “用于算子预估M/E的大小，走不同的算子模板”的 `tuningConfigOptional`，“通信时间，单位为us”的`performanceInfoOptional`，以及 `*TokenInfoTableShape` 这类列表长度；
   - NaN/Inf 替换值 `nan`/`posinf`/`neginf`（“替换tensor元素中NaN的值”）：合法值是 dtype 的最大有限数（fp16 65504、fp32 3.4e38），不设上限。
6. **拿不准就放宽或不写**（兜底 dtype 表示范围）。整型参数的范围端点必须是整数；范围要覆盖该类参数的常见真实取值，宁可宽。
7. **写法**：`allowed_range_value = {"value": [[lo, hi]], "type": "range", "src_text": "fallback_range:<类id> <类名>"}`。
   文档的单边不等式照旧写进 `constraints_in_parameters`，两者并存。端点不得为 `null`。
8. **模式 / 类型参数**（名字以 Mode / Type / Flag / Precise 结尾，取值是离散的数字）的正确写法是**枚举**（取值与含义的对应关系多在“约束说明”段）；
   只有文档完全没给对应关系时才用本表的 `[-1, 8]` 兜底。用数字表示数据类型的参数（dstType 等）同理，兜底 `[0, 64]`。
9. 下表“常见取值”一列是该类参数的常见真实取值：建议范围必须覆盖它们（也用来核对文档示例值是否落在范围内）。
   组合层的候选值由生成器另定，不在此表达。

## §建议取值范围表（整型）

| 类id | 类别（用文档原话） | 怎么认出来（参数名 / 描述·使用说明里的词） | 建议取值范围 | 常见取值 |
|---|---|---|---|---|
| I01 | head 个数 | headNum、numHeads、numKeyValueHeads、numHeadsQ/K/V；“head 个数 / query 的 N 轴长度” | [0, 256] | 1 2 4 8 16 32 64 128 |
| I02 | 注意力头维度大小 | headDim、headSize、ropeHeadDim；“每个注意力头维度大小 / head dimension” | [1, 768] | 64 128 192 256 512 |
| I03 | 专家数量 | moeExpertNum、numExperts、shared/zero/copy/constExpertNum、sharedExpertRankNum；“专家数量 / 专家卡数量” | [0, 1024] | 0 1 2 4 8 16 32 64 128 256 |
| I04 | topk 的 k 值 / 被选中的个数 | topk、numTopk、kGroup、groupCount、select(ed)BlockCount、topKGuess、ksMax；`k`（仅 MoeGating 系）；“topk 的 k 值 / 被选中的专家个数 / 筛选出的关键稀疏 token 的个数” | [0, 64] | 1 2 4 5 6 8 16 32 |
| I05 | block 大小 / 分组大小 | blockSize(s)、blockShape、pageBlockSize、compress/select/sparse/selected/stemBlockSize、quantGroupSize、antiquantGroupSize、kGroupSize、tileSize、poolSize；“每个 block 的大小 / group 的大小 / 每个 block 中最大的 token 个数” | [0, 1024] | 0 16 32 64 128 256 512 |
| I06 | 滑窗间隔大小 | compressStride、stemStride、compressBlockStride；“两次压缩滑窗间隔大小 / Stride 大小” | [0, 1024] | 1 2 4 8 16 32 64 |
| I07 | 层数 / 切分块的数量 | numLayers、layerNum、numChunks；“层数 / 需要切分块的数量” | [1, 128] | 1 2 4 8 12 24 |
| I08 | 卷积核大小 / 池化窗口大小 | kernelSize、kernelShape；“卷积核大小 / 池化窗口大小” | [1, 64] | 1 3 5 7 9 11 13 15 |
| I09 | 步长 / 膨胀系数 | stride(s)、dilation(s)、Unfold 系的 step；“滑动窗口步长 / 膨胀系数 / 扩张因子”（StridedSlice 族的 strides 归 I18） | [1, 64] | 1 2 4 8 16 |
| I10 | 填充大小 | padding、paddings、pad、pads、outputPadding；“填充的像素数 / padding 补 0 的层数 / 填充大小” | [-64, 64]；文档写明 ≥0 时取 [0, 64] | 0 1 2 3 4 7 |
| I11 | 池化输出图像的高 / 宽、采样频率、取平均的除数 | outputHeight、outputWidth、pooledHeight/Width/H/W、samplingRatio、divisorOverride、width、height；“池化后输出图像的高度 / 宽度、采样频率、取平均的除数” | [0, 4096] | 0 1 2 3 4 7 14 28 |
| I12 | 维度上的空间大小 / 维度大小 / 乘数 | outputSize、inputSize(s)、size、m、n、N、C、hiddenSize、oriHeight、oriWeight；“在 H/W（或 L）维度上的空间大小 / 空间尺寸 / 维度大小 / 乘数” | [0, 65535] | 1 2 4 7 8 16 32 64 128 256 |
| I13 | 序列长度 / batch 数量 | actual*SeqLen*、max*SeqLen*、inputLengths、targetLengths；“有效序列长度 / 最大序列长度 / 实际长度”。文档写明“-1表示不限制 / 任意可能长度”的（maxSeqlenQ、maxQueryLen、activeNum、batchSize）下界取 -1 | [0, 65535] / [-1, 65535] | 0 1 8 16 32 64 128 256 512 1024 |
| I14 | 全局 batch size | globalBS；“EP 域全局的 batch size 大小” | [0, 2097152] | 0 8 16 32 64 128 256 1024 |
| I15 | 元素个数 / 样本数 / 最小长度 / 框数 | steps、count、minlength、blank、maxOutputBoxesPerClass、growthInterval、bins、numSeqs、numQueries；“生成元素的个数 / 抽取的样本数 / 输出 tensor 最小长度 / 选择的最大框数”；numClasses 单独取 [0, 2097152] | [0, 65535] | 1 2 4 8 16 32 64 128 |
| I17 | 对角线位置 / 偏移量 | diagonal；“对角线的位置 / 对角线偏移量” | [-16, 16] | 0 1 -1 2 -2 |
| I18 | 切片索引 / 切片步长 / 切分大小 / 重复次数 | start、end、begin、step、splitSize、splitSections、sizeSplits、repeats、numsamples、starts、ends、layerIdx、yOffset、ySliceSize；“切片位置的起始 / 终止索引 / 切片步长 / 需要 split 的各块大小 / 重复的次数”；StridedSlice 族的 begin/end/strides 允许负数 | [0, 65535]；StridedSlice 族 [-65535, 65535] | 0 1 2 3 4 8 16 64 |
| I19 | 位掩码 | beginMask、endMask、ellipsisMask、newAxisMask、shrinkAxisMask；“bit位为1对应的索引维度…”。ellipsisMask 文档写“只能有一个bit位为1”，写成单值枚举 | [0, 255] | 0 1 2 4 8 16 |
| I20 | 用 0/1 表示“是否”的参数 | transA、transB、returnValue、inverseOut、countsOut、needSchedule、renorm、approximate；“非零表示转置，零表示不需要转置 / 0 代表不返回，1 代表返回值” | [0, 1] | 0 1 |
| I21 | 模式 / 类型 | *Mode、*Type、innerPrecise、splitItem、concatOrder、*Layout、*ShardType、*MaskMode；“…的模式 / …的类型 / 计算方式” | 先按文档写成枚举；文档没给对应关系时 [-1, 8]（-1 如 groupType“不分组”） | 0 1 2 3 |
| I22 | 用数字表示数据类型的参数（dstType 等） | dstType、outDtype、dequantDtype、yDtype、tokenDtype；“表示输出…的数据类型，值为 0 表示 FLOAT、1 表示 FLOAT16、27 表示 BFLOAT16” | 先按文档写成枚举；文档没给对应关系时 [0, 64] | 0 1 27 |
| I23 | 通信域大小 | worldSize、epWorldSize、tpWorldSize；“通信域大小” | [1, 1024] | 8 16 32 64 128 144 256 |
| I24 | 本卡 ID（rank id） | epRankId、tpRankId、localRankId；“EP 域本卡 ID”，取值范围 [0, epWorldSize) | [0, 1023]（文档写明时按规则 4(b) 写成表达式） | 0 1 2 3 7 15 |
| I25 | 发送 / 接收的 token 数、各专家的 token 数、分组分布（数组） | sendCounts、recvCounts、expertTokens、expertTokenNums、groupList(Optional)、activeExpertRange(Optional)、sharedInputOffset、mropeSection、shifts、zero/copy/constantExpertRange；“发送给其他卡的 token 数 / 各专家的 token 数 / M 方向的 matmul 大小分布” | 逐元素 [0, 2097152] | 0 1 8 16 64 128 256 1024 |
| I26 | 分组数 / 分组连接数 | groups、group、numGroups、deformableGroups；“分组连接数 / 分为 group 组 / 分成多少组” | [1, 1024] | 1 2 4 8 16 32 64 |
| I27 | 表示 shape / 形状的数组 | shape、normalizedShape、restoreShapeOptional、tensorShape；“reshape 后的 shape 大小 / 原始输入张量的形状 / 需要进行 norm 计算的维度” | 逐元素 [0, 65535] | 1 2 4 8 16 64 128 256 1024 |
| I28 | 左移操作数的标量（shiftBits） | shiftBits；“左移操作数的标量” | [0, 31]（文档写“小于self数据类型位宽”时按规则 4(b) 写成表达式） | 0 1 2 3 7 15 |
| I29 | 被忽略的标签值 | ignoreIndex；“指定被忽略的标签值” | [-100, 65535] | -100 -1 0 255 |
| I30 | 随机数生成器的种子 / 偏移量 | seed、offset（仅随机数类算子：Normal/Uniform/Random/Bernoulli/Multinomial/Dropout…）；“设置随机数生成器的种子值 / 随机数的偏移量” | [0, 2147483647] | 0 1 42 1234 |
| I31 | 离散均匀分布取值的左 / 右边界（整型） | from、to（仅 Random/Uniform 系的整型）；“进行离散均匀分布取值的左边界 / 右边界” | [-32768, 32767]（文档写“在 self 数据类型取值范围内”时按规则 4(b) 写成表达式） | -10 -1 0 1 10 |
| I32 | vocab 分片起始 / 结束索引 | vocabStartIndex、vocabEndIndex；“当前 rank vocab 分片起始索引（全局）/ 结束索引” | [0, 2097152] | 0 32000 152064 |
| I33 | 用于跳过 batch 的值 | nullBlockId；“用于跳过不需要参与计算的 batch，当 cacheIndices[i]==nullBlockId 时跳过该 batch”（文档建议设为不会出现在 cacheIndices 中的值，如 -1） | [-1, 65535] | -1 0 |
| I34 | 伪量化后的最大值 / 最小值 | quantMin、quantMax；“表示输入数据伪量化后的最大值 / 最小值” | [-65536, 65535] | -128 127 0 255 |
| I35 | 与 self 一起运算的整型标量 | other、scalar、value（aclScalar，整型）；“输入标量，与 self 进行按位或运算 / 公式中的 other” | [-10, 10] | -1 0 1 2 3 |

指定维度或轴的参数 `dim`/`axis`/`dims`/`axes`/`batchDims` **不写固定的数值范围**：文档写的范围是
`[-x的维度数, x的维度数-1]`（“范围[-self.dim(), self.dim()-1]”），按规则 4(b) 写表达式。

## §建议取值范围表（浮点）

| 类id | 类别（用文档原话） | 怎么认出来（参数名 / 描述·使用说明里的词） | 建议取值范围 | 常见取值 |
|---|---|---|---|---|
| F01 | 概率 / 比例 | prob、keepProb、dropout、pScalar；“元素置零的概率 / dropout 比例 / dropMask 中 1 的比例” | [0, 1] | 1.0 0.9 0.5 0.1 |
| F02 | 添加到分母中防止除 0 的值（eps / epsilon） | eps、epsilon、normEps、hcEps；“为数值稳定性添加到分母中的值 / 防止除 0 错误” | [1e-12, 1] | 1e-3 1e-5 1e-6 1e-8 |
| F03 | 学习率 / 动量 / 权重衰减系数 | lr、beta1、beta2、momentum、dampening、weightDecay、emaDecay；“学习率 / β1、β2 参数 / 动量值 / 权重衰减系数” | [0, 1] | 0.9 0.999 0.1 0.01 1e-3 |
| F04 | 缩放系数（scale） | scaleValue、softmaxScale、kcScale、qcQrScale、spatialScale；“公式中的 scale，代表缩放系数 / 一般设置为 D^-0.5 / d 开根号的倒数” | [0.03, 1]（下界 = 1/√768，即文档 D 上限 768 对应的 D^-0.5；scale=0 会把输出清零，不作端点） | 1.0 0.5 0.1 0.088 0.25 |
| F11 | 乘数 / 缩放因子 | scale、scales/scalesH/W/D/L、scaleL、growthFactor、backoffFactor、lambdaMag、swishScale、xScale、wLowScale；“height 维度乘数 / 缩放因子 / scale 增长因子 / scale 回退因子” | [1e-6, 1000] | 1.0 0.5 0.1 0.01 2.0 10.0 |
| F05 | 公式中的系数 / 标量 / 门限值 / 容忍度 | alpha、beta、value、other、scalar、bias、weight、routedScalingFactor、sharedInputWeight、min、max、threshold、lambd、negativeSlope、clampLimit、limit、rtol、atol、maxNorm、minScale、deqScale、antiquantScale、antiquantOffset、inputScale、outputScale、zeroPoint、linearBeta、gluAlpha、gluBias；“公式中的输入 α / β / 输入标量 / 门限值 / 偏差参数 / 阈值 / 斜率 / 相对、绝对容忍度” | [-10, 10] | -1 0 0.5 1 2 |
| F06 | 随机数的均值 / 标准差 / 上下界 | mean、std、from、to、lower、upper、lambda（浮点）；“表示随机均值 / 随机数的标准差 / 均匀分布 U 中的 lower、upper / 指数分布的 λ” | [-10, 10] | 0 1 2 5 |
| F07 | 取值范围的起始 / 结束位置（Arange / Range） | start、end、step（Arange/Range 的浮点）；“获取值的范围的起始位置 / 结束位置” | [-65535, 65535] | 0 1 10 -1 2 |
| F13 | 对数空间的底数 | base；“对数空间的底数” | [2, 100] | 10 2 2.718 |
| F08 | 范数的类型 / 系数（p） | p、pScalar、ord；“表示范数的类型 / 范数的系数” | [0, 4] | 1 2 0.5 |
| F09 | n 次方运算的指数 | exponent、scalar（Pow 系）；“进行 n 次方运算的指数” | [-32, 32] | 2 0.5 1 -1 |
| F10 | 表示“是否”的参数（FLOAT32） | fakeQuantEnabled；“表示是否进行伪量化计算”（用 FLOAT32 表示） | [0, 1] | 0 1 |

`aclScalar` 且「数据类型」列混有整型与浮点的操作数（`alpha`/`beta`/`other`/`value` 等）同 F05：整型取 [-10, 10]。

## §写法示例

- **aclnnDeformableConv2d `padding`**（aclIntArray，使用说明只写“size为4”）：
  `"allowed_range_value": {"value": [[-64, 64]], "type": "range", "src_text": "fallback_range:I10 填充"}`。
  `stride`（“各元素均大于零”）的单边不等式照旧写 `all(v > 0 for v in stride)`，另加
  `{"value": [[1, 64]], "type": "range", "src_text": "fallback_range:I09 步长/膨胀"}`，两者并存。
- **aclnnNsaCompressAttention `scaleValue`**（double，“一般设置为D^-0.5”）：
  `{"value": [[0.03, 1.0]], "type": "range", "src_text": "fallback_range:F04 注意力缩放系数"}`。
- **aclnnTopk `k`**：文档“取值范围[0, self.size(dim)]” → 不写取值范围，写表达式（规则 4(b)）。
- **aclnnFlashAttentionScore `preTokens`/`nextTokens`**：使用说明“不特意指定时建议传入2147483647” → 不写（规则 5）。
- **aclnnGroupedMatmulV2 `groupType`**：“-1：不分组，0：m轴分组，2：k轴分组” → 这是枚举，写
  `enum [-1, 0, 2]`，不用本表。
