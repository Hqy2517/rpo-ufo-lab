# RPO × UFO · 从抗推训练到真机站姿校正

**23 自由度 Roboto Origin · 128,683,264 环境步 · 单张 L40 · RDK X5**

我想让一台 RPO 在被人碰撞后还能保持平衡，倒地后能自己起来，也能用手柄正常走路。这个仓库记录我如何从 RoboParty 的 UFO 框架开始训练、在 MuJoCo 中验证，再把策略移到 RDK X5 上，以及每次试验暴露的问题。

[下载两份自训 ONNX](https://github.com/huangqianyi2517/rpo-ufo-lab/releases/download/v1.0.0/rpo-ufo-128m.zip) · [观看离线三维回放](https://github.com/huangqianyi2517/rpo-ufo-lab/releases/download/v1.0.0/rpo-stance-replay.zip) · [训练方法](docs/training.md) · [结果与失败样本](docs/results.md) · [真机部署复盘](docs/deployment.md) · [模型卡](models/README.md)

![RPO 双脚中线和站姿校正回放](docs/images/stance-preview.png)

## 做到了什么

| 问题 | 实验观察 | 验证范围 |
|---|---|---|
| 倒在地上能否站起来 | 固定倒地 12 例均出现连续半秒站稳，中位耗时 1.53 秒，其中 10 例在 20 秒末仍站稳 | 128M 原策略仿真，未施加板端附加限幅 |
| 被强推后能否恢复 | 12 例中 4 例未触地，8 例触地后有 7 例重新站稳 | 质心水平速度瞬时增加 3 m/s，仿真 |
| 能否直接靠自训模型遥控走直线 | 前进目标下出现明显侧偏，方向微调没有解决全部问题 | 新旧模型各 8 个独立任务 |
| 站姿居中能否改善 | 静止骨盆相对双踝中点的横向绝对偏移均值由 77.41 mm 降至 0.25 mm | 包含对称校正和官方零速度步态的组合仿真 |
| 真机验证走到哪一步 | 完成受保护站立、手柄和融合步态试验，做了姿态采集与板端推理 | 最新速度配置只做过离线检查，真机自主起身仍待验证 |

一次关键的失败是机器人站得住却走不动。最初部署的模型只接收固定的站立目标。接入方向目标后，真机仍出现步幅小、左偏和打滑。后来我把站立、行走和恢复拆开验证，行走阶段引入了厂家的步态模型。这部分效果需要结合两套模型来看。

## 五分钟内查看实验

1. 从 [Releases](https://github.com/huangqianyi2517/rpo-ufo-lab/releases/tag/v1.0.0) 下载 `rpo-stance-replay.zip`，解压后用浏览器打开 `RPO-Stance.html`。拖动进度条，切换原地站姿、直行后停车、行走受推、地面起身和校正前后对照。
2. 只看模型输出时，单独解压 `rpo-ufo-128m.zip`，在解压目录执行下面两行。无须机器人、CUDA 或训练数据。

```bash
python -m pip install numpy onnxruntime
python models/check.py
```

3. 复核实验数据时，克隆仓库并执行下面的命令。第一项会核对 48 条起身轨迹和 168 条抗推记录。第二项从 [86 条轨迹](https://github.com/huangqianyi2517/rpo-ufo-lab/releases/download/v1.0.0/stance.npz) 重算站姿指标。

```bash
git clone https://github.com/huangqianyi2517/rpo-ufo-lab.git
cd rpo-ufo-lab
python -m pip install numpy
python scripts/check_results.py
python experiments/hybrid/measure.py /path/to/stance.npz
```

下载包的校验值见 [SHA256SUMS](SHA256SUMS)。仓库中也有 [模型内部文件校验值](models/SHA256SUMS)。

## 我改了什么

- **数据与重置**　从 1,168 段动作中筛出 212 段平衡和恢复动作、295 段行走动作，按训练阶段调整抽样比例。用仿真摔倒时采集的 12 个姿态初始化部分环境，提高右侧倒地的采样权重。
- **奖励与训练**　在 UFO FB 的辅助奖励中增加姿态稳定和倒地恢复项。调整动作变化惩罚和扰动范围，用单卡分阶段续训，保留最近一份完整快照。
- **模型和控制**　导出 631 维输入、23 维输出的 ONNX，加入镜像平均。板端实验通过关节映射和动作混合连接自训站姿与官方步态。
- **评估与诊断**　记录强推、起身、末段站稳和手柄回中结果。排查过 USB-CAN 枚举变化、共用集线器掉线、右臂初始角差和仅凭倾角判断起身的误差。

## 代码入口

| 目录 | 内容 |
|---|---|
| [configs/robots](configs/robots) · [ufo/envs/core.py](ufo/envs/core.py) | 本体、执行器、随机化、恢复训练与奖励 |
| [scripts](scripts) | 数据筛选、训练、进度页、导出和评估 |
| [deployment](deployment) | 后续部署中提取的 C++ 摇杆、混合和复位检查模块，含离线测试 |
| [experiments/hybrid](experiments/hybrid) | 三状态控制器仿真、对照实验与回放构建 |
| [results](results) | 逐次结果、轨迹和用于复核的统计 |

## 使用条件与范围

个人研究项目，基于 [RoboParty UFO](https://github.com/Roboparty/UFO)。框架、项目实验代码和自训模型按 [CC BY-NC 4.0](LICENSE) 公开供非商业研究。机器人模型与网格、动作数据、官方步态和回放引擎各自的来源与许可见 [NOTICE](NOTICE.md)。本次发布包含两份推理模型和站立目标。完整训练检查点、优化器、经验池、官方步态模型与板端 ROS 工作区未打包。

![行走受推的仿真轨迹播放器](docs/images/preview.png)
