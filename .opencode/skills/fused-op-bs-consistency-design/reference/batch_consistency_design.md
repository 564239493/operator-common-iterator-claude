# 主要任务
验证算子的batch/seq轴数据一致性，通过给算子的aclnnfuzz测试用例增加输入输出的seed值方案，来固定算子的某个轴的输入信息，最后来验证输出信息是否满足要求。针对新生成的用例需要做一下覆盖度评估。

# 算子batch/seq 一致性说明
算子的batch/seq轴数据一致性说明，只要轴的相关输入数据一样，输出的对应数据也保持不变，输出不会因为batch/seq轴的大小而变化，包含下面两点内容：
1. 同一条用例的shape，batch/seq间数据位置不一样，如果对应的batch/seq轴的数据输入一样，则输出对应轴的数据也一样，比如[100,128]，batch/seq是第一个轴，如果使轴id是10,20,30的值数据保持一致，那输出的tensor对应轴id是10,20,30的数据也是一样的。
2. 不同的用例输出shape，batch/seq长度不一样，如果对应的batch/seq轴的数据输入一样，则输出对应的轴的数据也一样，比如两个case shape分别是[100,128]，[30,128]，batch/seq是第一个轴，如果保持第一个shape的id是80位置的输入和第二个shape的位置是10的输入数据一样，则这两个case输出tensor对应的值也会一样。

# 一致性验证方法

## tensor输入数据保持一致的方案
用例增加attr_name是`tensor_input_seed_info`属性，attr_type设置为`list_array`，attr_dtype设置为`list`，数据是一个list，里面值格式如下：

```
[[tensor_index, batch_axis, batch_index_slice, [range_min, range_max], seed, pre_axis_index_slice], ...]
```

各字段说明：
- **tensor_index**：aclnn接口有多个tensor输入，当前参数是修改第几个输入tensor（从0开始）
- **batch_axis**：当前输入tensor的shape中，哪个轴是batch/seq轴（从0开始）
- **batch_index_slices**：batch/seq轴里面的值索引选取方法（slice方式每个内部slice格式是[起始id，终止id，step值]例如[1,10,2]选取的是1,3,5,7,9）可以多个切片例如[slice1,slice2,...]，但是切片区间不能有覆盖。
- **[range_min, range_max]**：对应数据的range区间，**必须使用当前用例`input_tensor_range`中对应tensor的实际range值**。比如用例input_tensor_range是`[[2, 10], [0.01, 1]]`，则第1个tensor的seed range取`[2, 10]`，第2个tensor取`[0.01, 1]`
- **seeds**：numpy固定的随机种子值，为了保持在数据range区间内数据一致使用。只有range输入一样且切片后的batch/seq shape一样，输入的tensor dtype也一样的时候才能设置相同的seed，列表格式长度与batch_index_slices 里面slice的个数对应
- **pre_axis_index_slices**：shape中batch/seq轴前面的轴索引选取方法（slice方式每个内部slice格式是[起始id，终止id，step值]例如[1,10,2]选取的是1,3,5,7,9）可以多个切片例如[slice1,slice2,...]，但是切片区间不能有覆盖。如果batch/seq轴前面有2个前轴则必须写2个索引前轴选取的列表，每个索引前轴列表里面的slice个数要和batch_index_slices的个数对应，slice中可以用`":"`代替全选。batch/seq轴为0时前面无前轴，写`[]`，

### input seed_info 示例

**示例1**：`[0, 1, [[0,2,1]], [2, 10], [100], [[[0,0,1]]]]`
- aclnn接口第1个输入tensor(shape假设为[2,3,4,5])的第2根轴(axis=1)是batch/seq轴
- 设置batch/seq索引取一个 starid=0,endid=2,step=1的切片，数据range区间是[2,10]，随机seed是100
- batch/seq轴前面的轴索引是[0,0,1]，即第1根轴取索引0
- 最终设置slice `input_i_data[[0],[0,1,2],:,:]` 的随机种子是100

**示例2**：`[1, 2, [[1,10,1],[11,20,1], [-10, 10], [10,10], [[[1,1,1],[2,2,1]],[[1,1,1],[2,2,1]]]`
- 含义：aclnn接口第2个输入tensor(shape假设为[100,200,300,4,5])的第3根轴(axis=2)是batch/seq轴
- 设置batch/seq轴的切片是[1,10,1]和[11,20,1]的两个切片，数据range区间都是[-10,10]，随机seed是[10，10]
- batch/seq轴前2个轴的索引,第一个是 [[1,1,1],[2,2,1]],第二个是[[1,1,1],[2,2,1]]
- 最终分别设置slice `[[1],[1],[1,2,3,...10],:,:]` 的数据区间是[-10,10]，随机种子是10 和 slice `[[2],[2],[11,12,13,...20],:,:]` 的数据区间是[-10,10]，随机种子是10

## tensor输出数据一致性标识方案
输出标识用于后期验证，用例增加attr_name是`tensor_output_seed_info`属性，attr_type设置为`list_array`，attr_dtype设置为`list`，数据是一个list，里面值格式如下：

```
[[tensor_index, batch_axis, batch_index_slices, output_seeds, pre_axis_index_slices], ...]
```

各字段说明：
- **tensor_index**：aclnn接口第几个输出tensor（从0开始）
- **batch_axis**：当前输出tensor的shape中，哪个轴是batch/seq轴
- **batch_index_slices**：batch/seq轴里面的值索引选取方式[起始id，终止id，step值]，例如[1,10,2]选取的是1,3,5,7,9。多个slice区间不能有重复数值
- **output_seeds**：输出标识的seed值，一般是输入场景对应batch/seq的输入的slice的多个tensor输入的seed之和（或唯一定义的标识值）。同一个case中相同的输入seed对应的batch/seq的slice需要设置相同的输出标识seed
- **pre_axis_index_slices**：shape中batch/seq轴前面的轴索引选取方法（slice方式每个内部slice格式是[起始id，终止id，step值]例如[1,10,2]选取的是1,3,5,7,9）可以多个切片例如[slice1,slice2,...]，但是切片区间不能有覆盖。如果batch/seq轴前面有2个前轴则必须写2个索引前轴选取的列表，每个索引前轴列表里面的slice个数要和batch_index_slices的个数对应，slice中可以用`":"`代替全选。batch/seq轴为0时前面无前轴，写`[]`，多个slice区间不能有重复数值

### output seed_info 示例

**示例**：`[0, 1, [[0,10,2]], [102], [[[0,2,1]]]`
- aclnn接口第1个输出tensor(shape假设为[2,30,4,5])的第2根轴(axis=1)是batch/seq轴
- 设置batch/seq的一个切片为[0,10,2],startid=0,endid=10,step=2,选取了0,2,4,6,8,10 六个索引
- batch/seq轴前面的轴索引是[0,2,1],startid=0,endid=2,step=1,选取了0,1,2 三个索引
- 最终标识slice `[[0,1,2],[0,2,4,6,8,10],:,:]` 的输出数据标识为102
**示例**：`[1, 2, [[0,10,2],[20,30,2]], [102,102], [[[4,6,1],[0,2,1]],[[0,2,1],[4,6,1]]] ]`
- aclnn接口第2个输出tensor(shape假设为[20,30,40,50])的第三根轴(axis=2)是batch/seq轴
- 设置batch/seq的2个切片[0,10,2]（选取位置是[0,2,4,6,8,10]）和[20,30,2]（选取位置是[20,22,24,26,28,30]）seed都是102
- 两个batch/seq切片的前轴slice分别是 [[4,6,1]，[0,2,1]] 和 [[0,2,1],[4,6,1]] 表示第一个slice的前轴索引是[4,5,6],[0,1,2] 低二个是[0,1,2],[4,5,6]
- 最终标识slice `[[4,5,6],[0,1,2],[0,2,4,6,8,10],:,:]` 的输出数据标识为102 ,slice `[[0,1,2],[4,5,6],[0,2,4,6,8,10],:,:]` 的输出数据标识为102

## 输入/输出标识一致说明
**1. 单个tensor输入可以是多个batch/seq的slice使用一个seed或者不同的seed，多个tensor输入需要设置多个tensor输入对应的batch/seq节点的数据输入的seed，tensor之间的seed可以不一样，slice切片后的shape不一样，或者dtype不应，或者range不应的是偶不能设置一样的seed.**
**2. 输出的tensor，对应的batch/seq的slice正常和输入的batch/seq是slice是对应的，输出指定的标识一般是输入tensor对应的batch/seq slice的seed和（或唯一定义值）**
**3. 如果输入的原始数据经过指定batch/seq切片后的shape不一样，输出和输入不能使用同样的seed**
**4. 不同case间比较时，对输出的batch/seq切片后的shape如果一样，则可以设置对应输入的切片seed一样，然后设置输出的seed也一样，用来验证不同用例间的输出batch/seq一致**
**5. slice可以取一定长度的值或者不连续取，不要都是一个值。建议slice长度覆盖多种（如1/2/4/6个元素），步长覆盖多种（如step=1连续取、step=2等间隔跳取、step=3大步长跳取）**
**6. 输出的batch_axis需要根据输入的batch_axis和算子的缩轴规则（如keepdims=False时reduce轴消失）重新映射。如果缩轴后batch_axis变为0，则输出pre_axis_index_slices写`[]`**

## seed和range绑定规则
- 相同的seed**必须**设置相同的range区间
- range值**必须**来自当前用例`input_tensor_range`中对应tensor的实际range，不能自定义随意值
- 举例：用例`input_tensor_range`=`[[2, 10], [0.01, 1]]`，tensor_index=0时range取`[2, 10]`，tensor_index=1时range取`[0.01, 1]`

## seed全局唯一规则
- 不同sheet（level0/level1/level2）之间、同一sheet内不同签名组之间的seed值**必须全局唯一不重叠**
- 每个签名组的seed区间应为 `[seed_base, seed_base + num_slices - 1]`，组间至少预留10的间隔
- 生成脚本需维护全局递增的seed计数器，避免多次调用导致seed区间重叠

# aclnnfuzz 测试用例表格格式说明

## sheet说明
excel表格有多个sheet页签，每个页签对应一种测试场景：
- **level0**：不同用例间的batch/seq比较（**必须包含**），验证跨case输出一致性
- **level1**：同一用例内的batch/seq比较，验证同一case内不同batch/seq位置输出标识正确性
- **level2**：边界场景，高维度、非标准axis等

## sheet字段说明

### 基础字段
| 字段名 | 说明 |
|--------|------|
| aclnn_name | 测试的aclnn接口名称 |
| case_name | 测试的case名称，实际测试框架输出的结果casename是aclnn_name和case_name字段的拼接：`{aclnn_name}_{case_name}` |
| bin_dir | 测试用例输入bin文件地址 |
| genetic | 用例网络标签，标识该用例属于哪些网络 |
| precision_mode | 精度模式 |
| precision_tolerance | 精度详细设置 |
| red_range | range缩减设置 |

### tensor输入输出参数
| 字段名 | 说明 |
|--------|------|
| input_tensor_shape | 算子多个输入tensor的shape信息，内容是list转的字符串，如`[[67, 145, 51], [9, 42, 3]]`，多个shape按顺序排列 |
| input_tensor_range | 算子多个输入tensor的值域区间，如`[[0, 0.001], [-51, 50]]`，多个range按顺序排列，**tensor_input_seed_info中的range字段值必须从此处对应tensor的range中取** |
| input_tensor_dtype | 算子多个输入tensor的dtype信息，如`['fp16', 'int64']` |
| input_tensor_format | 算子多个输入tensor的format信息，如`['ND', 'ND']` |
| input_tensor_type | 算子多个输入tensor的类型，一般为tensor，tensor_list时写tensor_list |
| input_tensor_index | 输入索引，表示shape/range/dtype/format对应顺序的参数在aclnn接口中的实际位置，如`[0, 1]` |
| output_tensor_shape | aclnn接口输出tensor的shape |
| output_tensor_range | aclnn接口输出tensor的range，一般为`[None]` |
| output_tensor_dtype | aclnn接口输出tensor的dtype |
| output_tensor_format | aclnn接口输出tensor的format |
| output_tensor_type | aclnn接口输出tensor的类型 |

### 属性参数（每组4列，可有多组）
| 字段名 | 说明 |
|--------|------|
| attr_name | 属性名称 |
| attr_type | 属性类型 |
| attr_dtype | 属性的数据类型 |
| attr_value | 属性值 |

每对tensor_input_seed_info / tensor_output_seed_info各占一组attr属性列（4列），依次排列在表格末尾。

### 特殊属性参数
attr_name是`tensor_data_{idx}`的是指实际接口输入的第idx的值是attr_value，用来给第idx输入的tensor填充值。

## batch/seq验证用例属性列结构

表格中batch/seq验证相关的属性列固定为2组（共8列），结构如下：

| 列序号 | attr_name | attr_type | attr_dtype | attr_value |
|--------|-----------|-----------|------------|------------|
| 第1组 | tensor_input_seed_info | list_array | list | `[[tensor_index, batch_axis, batch_indices_slice, [range], seed, pre_axis_index_slice], ...]` |
| 第2组 | tensor_output_seed_info | list_array | list | `[[tensor_index, batch_axis, batch_indices_slice, output_seed, pre_axis_index_slice], ...]` |

### input seed_info格式（6元素）
```
[tensor_index, batch_axis, batch_indices_slice, [range_min, range_max], seed, pre_axis_index_slice]
```

### output seed_info格式（5元素）
```
[tensor_index, batch_axis, batch_indices_slice, output_seed, pre_axis_index_slice]
```

### 数据类型映射关系
```python
DTYPE_MAPPING = {
    'float32': 'fp32',
    'float16': 'fp16',
    'float64': 'fp64',
    'bfloat16': 'bf16',
    'int32': 'int32',
    'int64': 'int64',
    'int16': 'int16',
    'int8': 'int8',
    'uint8': 'uint8',
    'uint16': 'uint16',
    'uint32': 'uint32',
    'uint64': 'uint64',
    'bool': 'bool',
    'complex64': 'complex64',
    'complex128': 'complex128',
}
```

### 属性类型映射关系
```python
ATTR_TYPE_MAPPING = {
    'float': 'scalar',
    'float16': 'scalar',
    'bfloat16': 'scalar',
    'float32': 'scalar',
    'float64': 'scalar',
    'double': 'scalar',
    'int': 'buildins',
    'int8': 'buildins',
    'int16': 'buildins',
    'int32': 'buildins',
    'int64': 'buildins',
    'int8_t': 'buildins',
    'int16_t': 'buildins',
    'int32_t': 'buildins',
    'int64_t': 'buildins',
    'uint8': 'buildins',
    'uint16': 'buildins',
    'uint32': 'buildins',
    'uint64': 'buildins',
    'bool': 'buildins',
    'string': 'buildins',
    'list_array': 'list',
}
```

# 用例场景优先级
- **level0**：不同用例间的比较（必须包含）—— 不同shape的case对，相同seed设置，验证跨case输出batch/seq一致性
- **level1**：同一用例内的比较 —— 同一case内多组batch/seq位置各自不同seed，验证组间输出标识正确
- **level2**：边界场景 —— 高维度shape、非标准batch/seq轴(axis>2)等

# batch/seq选取的位置要求
- 单挑case内/多case间，至少需要覆盖最小/中值/最大 batch/seq位置的值
- slice长度需要多样化，覆盖1/2/4/6等多种长度
- slice步长需要多样化，覆盖step=1连续取、step=2等间隔跳取、step=3大步长跳取

# 用例占比要求
- **level0**：占比 50%
- **level1**：占比 30%
- **level2**：占比 20%

# level0 跨case配对规则
- 配对签名 = `(dtype, range, 输入slice后shape, 输出slice后shape)`，四者完全一致才能共享seed
- **输出slice后shape** 包含 batch轴slice长度 + 前轴slice长度 + 后轴完整size，三者都必须一致
- level0 使用固定标准化slice（如 `[0,3,1]` 长度4），最大化跨case配对率
- 生成时应贪心选轴：对每个case尝试所有可用非reduce轴，选取使配对组最大的轴
- 配对组优先输出（按组大小降序），避免大组case被截断
- 孤立case（无配对组）排在最后补充覆盖度
- 相同的输入shape可以通过修改不同的slice来生产不同batch/seq 的验证用例。

# 通用batch/seq轴选择规则

## 逐元素算子（如aclnnRelu, aclnnAdd）
1. 输入输出shape/dtype完全一致
2. 所有轴都可作为batch/seq轴（默认0~7轴）
3. broadcast轴（维度=1）不可作为batch/seq轴

## Reduce类算子（如aclnnReduceSum）
1. 只有非reduce轴可作为batch/seq轴，dims不能为空
2. `keepdims=True`时输出batch_axis与输入一致；`keepdims=False`时输出batch_axis = 输入batch_axis之前的非reduce轴个数
3. batch/seq轴前面的reduce轴需要全选
4. 排除inf/nan range和单点range（如`[0,0]`）

## MatMul类算子（如aclnnMatmul）
1. K轴不能作为batch/seq轴，只能选择M轴或N轴
2. 跨用例比较需K轴shape一致

## Softmax类算子（如aclnnSoftmax）
1. softmax轴及之后的轴不能作为batch/seq轴
2. batch/seq轴在softmax轴后面时，softmax轴需全选

# range有效性过滤
- 排除包含inf、nan的range（如`['inf','inf']`、`['-inf','inf']`、`['nan','nan']`），这些无法用于seed固定数据
- 排除range上下限相等的单点range（如`[0,0]`），无随机性
- 只保留数值型且min<=max的有效range
