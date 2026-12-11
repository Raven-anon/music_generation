# 待同步事项

- A 的冻结词表、真实 `clips.jsonl` 与 `split_v1.json` 未随本次材料提供。候选音域矩阵标注 `provisional=true`，合成试跑全部标注 `synthetic=true`。正式验证集选档、测试集曲线及 G2 最终冻结等待 A 的输入。
- 本机构建、统计和示例在 CPU/NumPy 完成。PyTorch 测试因本机环境无 PyTorch 而跳过；尝试在隔离目录从 CPU 轮子索引及 PyPI 安装，两个索引均未返回可用发行包。C 可在团队 PyTorch 环境跑同一测试并核对设备、dtype、Tensor 批次接口。
- 文档规定了 split 的逻辑字段，未提供 A 的正式 JSON 样本。当前支持 `splits` 与顶层两种容器、`val` 和 `validation` 两种验证键。交接时核对 A 的冻结文件字段。
- 跨机制时间映射输出残差，匹配是否足够接近由 D 在实验协议中预先约定。输出的前向曲线用于描述损坏，重建能力和生成偏好需要后续实验。
