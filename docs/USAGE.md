# 第八批控制程序使用手册

## 安装环境

在 Windows 10 或 11 上，推荐使用 WSL2 Ubuntu。首次设置参考[微软 WSL 图形应用指南](https://learn.microsoft.com/en-us/windows/wsl/tutorials/gui-apps)。仓库和场地包解压到 WSL 的 Linux 主目录下，可避免跨 Windows 文件系统频繁读取网格。以下以 Ubuntu 22.04 和 Python 3.10 为例。

完整 v10 场地在本机 Linux 启动检查中约用 3 分钟完成初始化，仿真进程的内存峰值约为 15.6 GiB。WSL2 默认分配 Windows 总内存的一半。主机内存充足时，建议在 WSL 设置中为虚拟机预留约 20 GiB，并重启 WSL 使设置生效。详见[微软 WSL 内存配置](https://learn.microsoft.com/en-us/windows/wsl/wsl-config#main-wsl-settings)。

```bash
sudo apt update
sudo apt install -y git curl zstd python3-venv g++ libgl1 libglfw3 libegl1 \
  python3-gi gir1.2-gtk-3.0
cd ~
git clone https://github.com/w1731331226-code/wheel_leg_robot_work.git
cd wheel_leg_robot_work
python3 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.14.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
export PYTHONPATH=.:wheelleg_ppo/tools
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
```

CPU 雷达是启动示例的默认路径，无需 NVIDIA 显卡。若用 Warp CUDA 雷达，确认 WSL 能通过 `nvidia-smi` 看到显卡，安装 `warp-lang==1.17.0` 后加 `--cuda`。MuJoCo 物理仍在 CPU 上。原批末使用 CUDA 雷达和 EGL，在支持 EGL 的环境可设 `MUJOCO_GL=egl`。WSLg 桌面示例使用默认 GLFW。

## 下载运行场地

从[第八批 Release](https://github.com/w1731331226-code/wheel_leg_robot_work/releases/tag/batch8-v1)下载场地包及校验文件，在仓库根目录执行：

```bash
assets=https://github.com/w1731331226-code/wheel_leg_robot_work/releases/download/batch8-v1
curl -fL --retry 3 -O "$assets/rmuc2026-field-batch8.tar.zst"
curl -fL --retry 3 -O "$assets/rmuc2026-field-batch8.sha256"
sha256sum -c rmuc2026-field-batch8.sha256 && tar --zstd -xf rmuc2026-field-batch8.tar.zst
```

压缩包内有官方 v10 场地的运行网格、碰撞场景和地形先验，也附带训练缓存 compact_v2。解压目录为 `wheelleg_warp/research/robomaster_2026_official/`，XML 资源使用相对路径。若你已有本地生成场地，也可以使用 `python tools/import_field.py /path/to/original/wheel_leg_robot_work`。原场地由 [RoboMaster 官方发布](https://bbs.robomaster.com/article/814728)，运行包内的 `FIELD-ASSETS.txt` 记录来源。

## 规划和控制

先检查第3组飞坡路线规划，再用冻结的第八批最终策略执行。起终点参数用 CAD 平面坐标，单位为米。

```bash
python tools/run_batch8.py plan --case 3
python tools/run_batch8.py navigate --case 3 --output runs/fly
# 也可发布自己的可达起终点
python tools/run_batch8.py navigate \
  --start -2.425 -5.375 --goal 9.025 -3.775 --output runs/custom
```

`--case` 可选 1–5，默认 3。入口会检查权重指纹，使用记录的动作种子 1703。机器人当前位置由仿真初始化，路线技能决策用雷达、IMU、编码器和 CAD 先验。底层每 0.5 ms 仿真时间执行一次，电机限幅、真实接触与物理稳定约束仍生效。路径长度是在当前候选图上比较得到。

实时窗口可从第二个终端打开。进入仓库根目录后运行：

```bash
/usr/bin/python3 -m wheelleg_warp.research.robomaster_2026_official.view_training runs/fly
```

运行输出目录必须是新目录。程序会保存 `status.json` 和 `navigation/report.json`、`goal_plan.json`、`trajectory.npz` 与诊断信息。使用 `Ctrl+C` 或在输出根目录创建 `STOP` 文件可停止运行。

## 复现批末对照

```bash
python tools/run_batch8.py compare --output runs/batch8-compare
/usr/bin/python3 -m wheelleg_warp.research.robomaster_2026_official.view_training runs/batch8-compare
```

第二条命令在另一个终端执行。对照用同一版最终控制器在官方 v10 跑五组目标，每组规则、批前 PPO 和批后 PPO 各一次，共 15 次。数据写入 `runs/batch8-compare/final_comparison/`。比较效率时，用双方都成功的相同目标计算物理时间和正机械功的均值。成功还要求实际技能完成、终点稳住并满足物理和碰撞评分。正机械功由关节力矩与角速度积分得到。

## 参数与代码位置

第八批用 compact_v2 训练 24 回合，共 24 次 PPO 更新。学习率 0.0003，PPO 每回合最多 6 个 epoch，minibatch 128，概率比裁剪 0.2，关键决策权重 16。速度分布缩放为 3，任务巡航标称 0.6 m/s，普通平地巡航上限 1.35 m/s，转向上限 1.2 rad/s。训练奖励时间成本为 0.9/s、正机械功成本为 0.0025/J，成功 +30、失败 −45。完整参数与训练起终点见 [protocol.json](../config/batch8/protocol.json)。

- 场地、规划、技能切换与评估入口在 `wheelleg_warp/research/robomaster_2026_official/`。
- 雷达定位、轮胎支撑、技能执行和高层模型在 `wheelleg_warp/autonomy/`。
- MuJoCo 机器人模型和底层控制在 `wheelleg_ppo/`，标定在 `wheelleg_warp/calibration/`。
- `models/batch8_trained.pt` 和 `models/batch8_initial.pt` 是 CPU 可加载的冻结策略。包含 actor/critic 参数、采样种子与运行配置。若需恢复 Adam、回合游标或从中断处继续训练，应使用原工作区里的完整训练断点。
