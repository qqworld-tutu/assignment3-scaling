# Scaling Laws 提交摘要

- 预测最优模型规模：`19,464,192` 个 non-embedding parameters
- 预测在 `1e19` FLOPs 下的最终 loss：`3.0291`
- 建议提交的训练超参数：
  - `d_model=384`
  - `num_layers=11`
  - `num_heads=6`
  - `batch_size=128`
  - `learning_rate=4e-4`
  - `train_flops=1e19`

相关文件：

- 数据：[data/isoflops_curves_main_exp.json](/mnt/d/CS/CS336/assignment3-scaling/data/isoflops_curves_main_exp.json)
- 拟合脚本：[scripts/chinchilla_main_exp.py](/mnt/d/CS/CS336/assignment3-scaling/scripts/chinchilla_main_exp.py)
