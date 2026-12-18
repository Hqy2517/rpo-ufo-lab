# 来源、修改和使用条件

本项目是 [huangqianyi2517/rpo-ufo-lab](https://github.com/huangqianyi2517/rpo-ufo-lab) 的个人 RPO 实验记录。版本 v1.0.0。请引用 RoboParty Lab Team 和本项目，保留原作者声明及许可。

- 训练框架来自 RoboParty Lab Team 的 [UFO](https://github.com/Roboparty/UFO/tree/f88ada15fcb39df3ea6b68f4a23c1a265a6570d9)。来源为下载归档的 Git 注释所标版本，SHA-256 为 `f3a858152c9f0f0a34825e6f1c068c1ce279e446bc2572c351e402248aa0eab1`。上游名称为 *UFO: An Unsupervised Reinforcement Learning Framework for Humanoid Control* (2026)。部分源码含 Meta Platforms, Inc. and affiliates 等作者的声明，保留在对应文件中。
- 框架沿用 [CC BY-NC 4.0](LICENSE)。本项目新增的实验代码、说明、自训权重和仿真数据同样按 [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) 提供，用于非商业研究。分发时请署名、标明改动并附许可。公开发布不授予商业使用权。
- 机器人 XML 和 24 个 STL 延用 [CERN-OHL-W-2.0](ufo/data/robots/rpo/LICENSE)。[对应源文件](https://github.com/huangqianyi2517/rpo-ufo-lab/tree/v1.0.0/ufo/data/robots/rpo) 随仓库提供。回放中的网格来自这些文件，构建脚本会对顶点取整、去重并建立索引。
- [UFO-MotionData](https://huggingface.co/datasets/xuewang/UFO-MotionData) 的 RPO LaFAN 数据按数据页面的 CC BY-NC-ND 4.0 条件单独获取。这里只提供下载和本地筛选方法，原始及筛选后的 PKL 均不随仓库分发。
- 混合实验用到了 [roboparty_deploy](https://github.com/Roboparty/roboparty_deploy) 的 RPO 步态。官方权重及驱动请从原项目获取并查看其 [许可清单](https://github.com/Roboparty/roboparty_deploy/blob/main/LICENSES.md)。本仓库中的摇杆和复位模块为独立实验代码。厂商步态权重未包含在发布包中。
- 离线回放嵌入 Three.js r160，版权归 Three.js Authors，遵循 [MIT](experiments/hybrid/THREE-LICENSE.txt)。

## 变更说明

从 UFO 源码中选取 Python 框架、环境依赖、RPO 配置与模型资源。添加倒地姿态抽样与辅助奖励、训练保存与恢复逻辑、分阶段配置、评估脚本、对称站姿导出、双策略仿真和板端控制参考。发布整理时统一了相对路径，评估程序改为从训练状态读取步数，补充了结果复算工具。上游其他机型的资产、示例和完整测试集可在原项目中获取。
