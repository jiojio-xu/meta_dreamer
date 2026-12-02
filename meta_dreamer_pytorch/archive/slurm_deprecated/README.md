# 已归档 Slurm 脚本

这里包含旧 P2/P3/P4、BC、DAPO、奖励补丁和 online 原型。它们对应的主要结论是：训练
loss、phase 精度或 survival 不能证明 true merge；多条历史路线最终为 0% true merge。

这些脚本存在以下至少一个问题：

- 使用旧数据字段、旧 checkpoint 或已失效参数；
- 动作到物理控制的映射尚未修复；
- success 实际统计为驶离路网后的 survival；
- 通过 continue head 或手写 reward 替代真实候选后果；
- 被当前 `jobs/` 下的规范作业替代。

所有硬编码 WandB 密钥已移除。新实验入口见仓库根目录 `README_SCRIPTS.md` 和 `jobs/`。
归档脚本只读参考，不保证可运行，禁止直接重新提交。
