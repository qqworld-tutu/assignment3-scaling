项目地址： https://github.com/stanford-cs336/assignment3-scaling/tree/main

这次作业相对比较简单，就是模拟一下 scaling law 的计算。

## Scaling Laws Review

这部分就是个开胃小菜，给了若干 flops_budget 下训练模型的实验结果，需要找出每个 budget 下最优的参数选取（模型大小和训练数据量）。原始数据中只给了训练数据量，模型大小用著名公式 $C=6ND$ 计算即可。

整体实现没什么难度，记得要用 log-log。

```python
def fit_power_law(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:

    """Fit y = a * x^b in log-log space."""

    log_x = np.log10(x)

    log_y = np.log10(y)

    b, log_a = np.polyfit(log_x, log_y, deg=1)

    a = 10**log_a

    return a, b
```

最后得到结果如下：
```shell
Predicted optimal model size: N*(1e23 FLOPs) = 7.005423e+10, N*(1e24 FLOPs) = 2.061185e+11 parameters.

Predicted optimal dataset size: D*(1e23 FLOPs) = 2.379109e+11, D*(1e24 FLOPs) = 8.085962e+11 tokens.
```
![[chinchilla_isoflops_model_size.png|800]]
![[chinchilla_isoflops_dataset_size.png|800]]
## Constructing Scaling Laws
## 实验设计

### 1. 可行性探测

一开始的主要问题不是优化效果，而是某些较大模型配置无法稳定运行。因此我先在 `1e13` FLOPs 的极小预算上做了可行性探测，筛选出一组稳定可运行的模型区域。最终确认下列模型在 `batch_size=128` 下能够稳定运行：

- `d_model=384, num_layers=12, num_heads=6`
- `d_model=512, num_layers=10, num_heads=8`
- `d_model=640, num_layers=10, num_heads=10`
- `d_model=768, num_layers=8, num_heads=12`

这四个模型对应的非 embedding 参数量分别约为 `21.2M`、`31.5M`、`49.2M` 和 `56.6M`。

### 2. 学习率 pilot

接下来我固定一个中等规模且可稳定运行的模型，在较小预算上做学习率扫描。使用的 pilot 模型为：

- `d_model=768`
- `num_layers=10`
- `num_heads=12`
- `batch_size=128`
- `train_flops=1e16`

得到的结果如下：

| learning rate | final loss |
| --- | --- |
| `1e-4` | `7.0828` |
| `2e-4` | `6.9060` |
| `4e-4` | `6.6333` |
| `8e-4` | `6.3398` |
| `1e-3` | `6.4609` |

从 pilot 的结果看，`8e-4` 在这一个模型和预算上最好。但在后续更长训练的实验中，`8e-4` 的部分大预算配置不够稳定。因此在主实验中，我最终使用 `4e-4`，因为它是在整组主实验范围内表现稳定的最大学习率。

### 3. 主实验 IsoFLOPs 网格

最终用于拟合 scaling law 的主实验共 16 个点，具体设置如下：

- 预算：`1e16`、`3e16`、`1e17`、`3e17`
- 模型：
  - `(384, 12, 6)`，`N = 21,233,664`
  - `(512, 10, 8)`，`N = 31,457,280`
  - `(640, 10, 10)`，`N = 49,152,000`
  - `(768, 8, 12)`，`N = 56,623,104`
- 固定超参数：
  - `batch_size=128`
  - `learning_rate=4e-4`

这组主实验总共使用的计算量为：

`4 * (1e16 + 3e16 + 1e17 + 3e17) = 1.76e18 FLOPs`

因此，真正用于拟合 scaling law 的主实验本身仍然满足题目给定的预算限制。前面额外做的 pilot runs 只用于指导实验设计，不纳入最终拟合。

## 实验结果

完整的 16 个主实验数据保存在 [data/isoflops_curves_main_exp.json](/mnt/d/CS/CS336/assignment3-scaling/data/isoflops_curves_main_exp.json)。

对于每个 compute budget，我将 final loss 最小的点定义为该 budget 上的 IsoFLOPs optimum。由此得到的 frontier points 如下：

| compute budget | 最优模型 | 参数量 | final loss |
| --- | --- | --- | --- |
| `1e16` | `(384, 12, 6)` | `21.23M` | `6.2217` |
| `3e16` | `(512, 10, 8)` | `31.46M` | `5.4605` |
| `1e17` | `(384, 12, 6)` | `21.23M` | `4.4218` |
| `3e17` | `(384, 12, 6)` | `21.23M` | `3.9690` |

这组结果有两个明显特征：

- frontier loss 随着 compute 增长而平滑下降。
- frontier 上的最优模型规模没有随预算单调增大；尤其在最大的两个 budget 上，最优点都落在当前网格中最小的模型上。

这也是本实验的核心局限。它说明两种可能性至少有一种成立：

- 真正的最优模型规模位于 `21.2M` 以下，但我没有继续向更小模型扩展搜索网格。
- 或者固定单一学习率后，大模型在当前实验设定下没有得到公平比较。

因此，本实验中 loss-vs-compute 的拟合明显强于 model-size-vs-compute 的拟合。

## 拟合方法

### 1. 模型规模 scaling law

我先对最优参数量拟合一个 log-log 线性模型：

`N*(C) = a_N * C^b_N`

具体做法是在 `log10(C)` 和 `log10(N*)` 上做 ordinary least squares。

由四个 frontier points 得到的拟合结果为：

`N*(C) = 9.51e7 * C^(-0.0364)`

这个拟合非常弱，其在四个 frontier points 上的 `R^2` 约为 `0.062`。这与图像直观现象一致：最优模型规模并没有形成清晰、单调的幂律趋势。

### 2. 数据规模 scaling law

使用 Chinchilla 的近似关系 `C = 6ND`，可得到最优 token 数：

`D*(C) = C / (6N*(C))`

同样在 log-log 空间拟合后，可得：

`D*(C) = 1.75e-9 * C^(1.0364)`

### 3. frontier loss scaling law

为了预测最优 loss 随计算预算的变化，我在 frontier 上拟合了：

`L*(C) = A + B * C^b`

这里的 `A` 可以理解为一个不可约的 loss floor。具体拟合方法是：

- 先在 `min(loss)` 以下的区间内对 `A` 进行网格搜索；
- 对每个候选 `A`，在 `log10(L - A)` 与 `log10(C)` 上做线性拟合，得到 `B` 和 `b`；
- 选择均方误差最小的那组参数。

最终得到的 loss scaling law 为：

`L*(C) = 2.4690 + 1.1218e5 * C^(-0.2790)`

这一拟合明显更好，其 `R^2 ≈ 0.987`。

## 对 `1e19` FLOPs 的预测

将 `C = 1e19` 代入上述拟合公式，可以得到：

- 预测最优模型规模：`N*(1e19) = 1.9386e7` parameters
- 预测最优数据规模：`D*(1e19) = 8.5972e10` tokens
- 预测最优 final loss：`L*(1e19) = 3.0291`

由于 API 接受的是结构超参数，而不是直接输入参数量，因此我再把预测得到的 `N*` 映射回一个合法的模型结构。使用题目给出的公式：

`N = 12 * n_layer * d_model^2`

在合法搜索空间内，与目标参数量最接近的稳定结构为：

- `d_model=384`
- `num_layers=11`
- `num_heads=6`
- `batch_size=128`
- `learning_rate=4e-4`
- `train_flops=1e19`

该结构对应的非 embedding 参数量为：

`N = 12 * 11 * 384^2 = 19,464,192`

它与拟合目标 `1.9386e7` 的差距只有约 `7.8e4` 参数。

## 提交结果

- Predicted optimal model size: `19,464,192`
- Hyperparameters:
  - `d_model=384`
  - `num_layers=11`
  - `num_heads=6`
  - `batch_size=128`
  - `learning_rate=4e-4`
  - `train_flops=1e19`
- Predicted training loss: `3.0291`

## 拟合质量与局限性

本实验的主要优点是 frontier loss 曲线比较平滑，且拟合效果较好。主要问题则在于模型规模 frontier 明显不够充分。

具体来说：

- 最大的两个预算都选择了当前网格里最小的模型。
- 这意味着真实 optimum 很可能在 `21.2M` 以下，当前网格截断了 IsoFLOPs 曲线左侧。
- 因此，`N*(C)` 的外推可信度显著低于 `L*(C)` 的外推可信度。