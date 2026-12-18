# 三状态仿真回放

下载 [rpo-stance-replay.zip](https://github.com/huangqianyi2517/rpo-ufo-lab/releases/download/v1.0.0/rpo-stance-replay.zip)，解压后在支持 WebGL 的浏览器打开 `RPO-Stance.html`。场景切换、校正前后对照、进度条和慢放均可离线使用。这是保存的仿真轨迹，不代表实际机器人的传感器录像。

[stance.npz](https://github.com/huangqianyi2517/rpo-ufo-lab/releases/download/v1.0.0/stance.npz) 保存 86 条、每条 1,100 帧的仿真序列，时间步 0.02 秒。把它放进仓库的 `experiments/hybrid/`，从仓库根目录执行 `python experiments/hybrid/measure.py` 即可复算 [汇总](https://github.com/huangqianyi2517/rpo-ufo-lab/blob/v1.0.0/results/stance_summary.json)。回放构建脚本另需把 Three.js r160 的 `three.min.js` 放进同一目录，再执行 `python experiments/hybrid/build_stance.py`。保留 Three.js 的 MIT 许可。

| 索引，从 0 开始 | 内容 |
|---|---|
| 0–11、12–23、24–35 | 固定地面起身、站立受推、行走受推 |
| 36–47、48–59 | 直行后停车，基线与校正 |
| 60–71、72–83 | 静止站立，基线与校正 |
| 84、85 | 混合指令演示、自训 actor 固定目标演示 |

`frames` 的最后一维为 xyz 加 xyzw 四元数。`metrics` 记录基座高度、直立余弦和水平速度。`modes` 为站立、行走、恢复，`failed` 表示是否提前结束。最终状态取末 25 帧。静止原地测量从第 100 帧起，停车后测量从第 475 帧起。12 个仿真环境含重复设置，不能当成 12 个独立场地。

## 历史脚本

`demo.py`、`corrected.py`、`settled.py`、`stance.py` 是依次迭代的独立仿真方案。各版混合比例、姿态校正、停车时机和限幅不同。汇总采用 `stance.py` 的数据。该脚本中的基线和校正组同时改变了控制逻辑及额外限幅，指标不可归因于单一改动。

重跑这些脚本需有完整的本地训练目录、复位姿态、奖励目标及单独取得的兼容官方步态模型 `official.onnx`。实验中使用的官方文件 SHA-256 为 `d364d51a9d2acd1a723b8268dd0abce3ac61f1217e0370413d183dd2ca37d6a4`。在仓库根目录运行 `python experiments/hybrid/stance.py` 会写入同名轨迹，请分开保存已有回放。控制器使用仿真提供的真实高度和水平速度，实际板端的起身过渡尚未打通。
