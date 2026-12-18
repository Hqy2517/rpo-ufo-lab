# 如何训练这台 RPO

[首页](../README.md) · [指标和局限](results.md) · [部署复盘](deployment.md)

## 算法和模型

采用 [UFO 的 FB 实现](../ufo/agents/fb_cpr_aux)，训练配置中的类名是 `FBcprAuxAgent`。这轮没有使用 PPO。FB 学习前向和后向表示，结合动作样本、判别器和辅助奖励训练一个以任务向量 z 为条件的 actor。训练结束后，可以对保存的经验重新计算某项奖励，利用后向表示推断相应的 z。改变这个向量就能测试另一项目标，效果仍需独立评估。

actor 使用本体状态、上一动作、四帧历史和 256 维 z。训练中的其他网络还能看到特权状态。导出的 actor 只保留部署侧所需的输入，详见 [模型卡](../models/README.md)。策略频率 50 Hz，训练物理仿真 200 Hz，每 4 步更新一次。早期板端控制频率 250 Hz，每 5 个控制周期更新一次策略。

## 训练时间线

步数为所有并行环境采样的累计值。三个权重依次对应完整动作库、行走子集、平衡子集。子集与完整库有重叠，权重代表先选择哪个数据来源。

| 阶段 | 环境数 | 经验池容量参数 | 抽样比例 | 主要改动 |
|---|---:|---:|---|---|
| 16.384M → 100M | 256 | 1,000,000 | 70 / 0 / 30 | 先验证保存、续训和抗推测试 |
| 约 102M 试跑 | 256 | 500,000 | 50 / 0 / 50 | 载入 100M 网络与优化器，更换辅助奖励，重新填充经验池 |
| 119,999,744 | 512 | 500,000 | 50 / 0 / 50 | 加大扰动，30% 倒地初始化，操作目标约 120M |
| 124,095,744 | 512 | 250,000 | 50 / 35 / 15 | 倒地初始化降到 10%，增加行走片段 |
| 128,683,264 | 512 | 250,000 | 25 / 60 / 15 | 提高行走来源权重，限时约一小时，新增 4,587,520 步 |

最后一次续训保留了 124M 的独立快照，加载了匹配的 rank 0 经验池。程序到时退出，最后完整模型记录 2,010,000 次优化更新，经验池快照在 128,290,048 步，二者相差 393,216 步。重新计算目标时使用了可用的经验池。发布脚本用最后保存的步数作终点，避免机器速度差异导致实际步数不一致。训练快照和优化器未包含在下载包中。以下步骤可以重建训练流程，随机采样、驱动及运行时差异会影响结果。

## 奖励和随机化

基线文件为 [rpo.yaml](../configs/robots/rpo.yaml)。恢复配置为 [rpo_recovery.yaml](../configs/robots/rpo_recovery.yaml)，行走配置 [rpo_walk_finetune.yaml](../configs/robots/rpo_walk_finetune.yaml) 由恢复配置将重置概率改为 0.10 得到。可对照 [环境实现](../ufo/envs/core.py) 查看奖励的计算位置。

设 `h = clip((基座高度 − 0.15) / 0.60, 0, 1)`，`u = clip(−机体系重力投影 z, 0, 1)`，`v` 为水平速度模长。下面两项加入 RoboParty 辅助奖励，权重分别为 0.75 和 2.0。

```text
balance_stability = h × u² × exp(−v² / 0.25)
recovery_progress = 是否为恢复回合 × (0.5 × h + 0.5 × u)
```

第二项使用当前高度和直立程度，名称中的 progress 没有引入帧间差分。第一项偏好低水平速度，可能与持续行走目标冲突。此次没有单独消融这两项，不能据此归因。

- 动作变化惩罚从 −0.20 调至 −0.12。保留滑移 −2、位置越限 −10、动作急动度 −0.02 及额定速度和负载等项。两处辅助奖励列表和权重需一致，续训时还需核查实际载入的 agent 配置。
- 单次水平扰动范围由每轴 ±0.5 增至 ±1.0 m/s，间隔由 1–3 秒改为 4–6 秒。保留质量、重心、地面摩擦和 PD 增益随机化。水平速度变化量不代表拳击力。
- 四个方向各取初始偏航 −5°、0°、+5°。基座低于 0.25 m 时截取姿态，重置时清零速度。方向权重前、后、左、右为 1、1、1、2。相同数量姿态下，右倒占恢复抽样的 40%。关节初始化噪声参数为 0.01 rad。此前这 12 个姿态也用于训练，固定姿态结果不能代表未见过的摔倒。

## 准备环境和数据

在 Linux NVIDIA CUDA 环境中从仓库根目录执行。上游 `uv.lock` 针对 Python 3.10，原实验使用 Ubuntu 22.04、L40 48 GB、Python 3.11、PyTorch 2.7.1+cu128、warp-lang 1.14.0。以下命令采用上游锁定环境。本次发布核验运行在 CPU 上，没有在全新 GPU 环境从零重跑全量训练。

```bash
uv sync --locked
source .venv/bin/activate
bash scripts/download_data.sh rpo_lafan
data=ufo/data/rpo_23dof_lafan_grounded_10s-clipped.pkl
python scripts/build_rpo_balance_subset.py --source "$data" --output ufo/data/rpo_balance_subset_unique.pkl
python scripts/build_walk_subset.py
bash run_train.sh --robot rpo --agent fb --gpu-ids single --smoke --work-dir runs/rpo_smoke
```

动作数据从 [UFO-MotionData](https://huggingface.co/datasets/xuewang/UFO-MotionData) 单独取得。下载脚本会检查哈希，子集工具添加唯一前缀以避免跟踪评估重名。仅加载来源可信的 PKL。冒烟检查覆盖环境初始化和采样，2,048 步未进入优化更新。

## 训练、保存和评估

```bash
bash scripts/train_rpo_balance_cloud.sh 16384000 rpo_fb_balance_16m_v2
UFO_RESUME=1 bash scripts/train_rpo_balance_cloud.sh 100000000 rpo_fb_balance_16m_v2
base=runs/rpo_fb_balance_16m_v2
python -m ufo.inference reward --model-folder "$base" --tasks move-ego-0-0 --skip-rollouts
z="$base/reward_inference/reward_locomotion.pkl"
python scripts/eval_push_recovery.py --model-folder "$base" --data-path "$data" --standing-z "$z" --output "$base/push.json"
python scripts/eval_getup_from_fall.py --model-folder "$base" --data-path "$data" --standing-z "$z" --output "$base/ground.json" --pose-output ufo/data/rpo_recovery_ground_poses.npz
```

脚本要求 12 个方向与偏航组合全部捕获地面姿态才写入 NPZ。缺少姿态时须检查本次的逐例结果。之后逐段执行，确认每阶段保存成功再开始下一段。

```bash
bash scripts/train_stage.sh pilot
bash scripts/train_stage.sh recovery
bash scripts/train_stage.sh walk
bash scripts/train_stage.sh direction
```

`scripts/fork_stage.py` 创建独立目录，切换环境数或奖励时重新填充经验池。阶段内中断可使用 `UFO_RESUME=1` 重新运行对应脚本。原有例程支持在运行目录创建 `SAVE_AND_STOP`，于下一次保存边界保存后退出。`UFO_KEEP_PREVIOUS_CHECKPOINT=0` 会在新快照写入完成后清理同一阶段的上一份，独立阶段目录各自占用空间。

```bash
run=runs/rpo_walk_direction_1h_20261211
python -m ufo.inference reward --model-folder "$run" --num-samples 150000 --max-workers 14 --skip-rollouts \
  --tasks move-ego-0-0 move-ego-0-0.3 move-ego-0-0.7 move-ego-90-0.3 move-ego-180-0.3 move-ego--90-0.3 rotate-z-5-0.5 rotate-z--5-0.5
python scripts/eval_getup_matrix.py --model-folder "$run" --output-dir "$run/getup_eval"
python scripts/eval_directions.py "$run"
uv pip install onnxruntime
python scripts/export_actor.py "$run" "$run/export128"
```

奖励推断会重写该运行目录下的 `reward_locomotion.pkl`，上面的命令一次生成八组目标。导出脚本对照 PyTorch 和 ONNX 的输出。生成站姿图时，将 `models/export_stance.py` 放在新导出的 `walk128.onnx` 和 `stand.npz` 旁执行。模型检查脚本默认比对本次发布的哈希，新的训练结果需单独记录哈希。

## 资源和踩坑记录

- 初始 1,024 环境、512 万条经验的配置在单张 L40 上显存不足。256 环境、100 万条经验的短跑在记录区间约 1,321 步/秒。后续增加到 512 环境时还要考虑网络更新时间，不能按机器人数量直接推算吞吐量。
- 一次容器中 PyTorch 能用 CUDA，Warp 却只看到 CPU。镜像在搜索路径前面放了驱动占位库，将真实驱动目录放在前面后恢复。无渲染评估使用过 `MUJOCO_GL=glfw` 和 `PYOPENGL_PLATFORM=glx`。这些设置与镜像有关。
- 可用 `UFO_DASHBOARD_RUN=runs/rpo_fb_balance_16m_v2 UFO_DASHBOARD_TARGET=100000000 python scripts/train_dashboard.py` 查看训练进度，默认监听本机 8765 端口。
