# 第八批控制程序使用手册

## 安装环境

建议使用 Ubuntu、Python 3.10 和 GCC/G++（运行时编译轮胎支撑查询）。有 NVIDIA 显卡时可以启用 Warp CUDA 雷达，MuJoCo 物理求解仍在 CPU 上。Windows 可用 WSL2 运行以下 Linux 命令，图形窗口需要 WSLg。原生 Windows 涉及入口文件锁、编译器和窗口后端的适配。

```bash
git clone --branch batch8-final https://github.com/w1731331226-code/wheel_leg_robot_work.git
cd wheel_leg_robot_work
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
export PYTHONPATH=.:wheelleg_ppo/tools
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
```

在 GPU 路径中另外安装 `warp-lang==1.17.0`，并确认当前环境的 NVIDIA 驱动可用。可通过 `nvidia-smi` 检查驱动。批末对照使用 CUDA 雷达和 EGL；无 CUDA 时可省去 `--cuda` 使用 CPU 雷达，运行速度和结果可能有差异。在支持 EGL 的 Linux 环境可设 `MUJOCO_GL=egl` 运行离屏相机；桌面默认可使用 GLFW。

## 导入官方场地

需要已有论文项目中的生成场地资源。若在另一台电脑上运行，先把原工作区中的 `wheelleg_warp/research/robomaster_2026_official/` 场地目录复制过来。它应包含精简预览的 XML/MJB、基础网格、v8/v9/v10 碰撞缓存、compact_v2 配置、按层地形先验及路面三角网格。官方 [CAD 发布帖](https://bbs.robomaster.com/article/814728) 提供 STEP 原件，现有运行缓存需通过原工作区取得。核心发布不分发官方 CAD 或研究场地缓存。

```bash
python tools/import_field.py /path/to/original/wheel_leg_robot_work
```

导入会复制运行需要的资源并把 XML 路径指向本目录。移动目录后重新导入。场地和输出都位于 Git 忽略路径中。

## 规划和控制

先检查第3组飞坡路线规划，再用冻结的第八批最终策略执行。起终点参数用 CAD 平面坐标，单位为米。

```bash
python tools/run_batch8.py plan --case 3
MUJOCO_GL=egl python tools/run_batch8.py navigate --case 3 --output runs/fly --cuda
# 也可发布自己的可达起终点
MUJOCO_GL=egl python tools/run_batch8.py navigate \
  --start -2.425 -5.375 --goal 9.025 -3.775 --output runs/custom --cuda
```

`--case` 可选 1–5，默认 3。入口会检查权重指纹，使用记录的动作种子 1703。机器人当前位置由仿真初始化，路线技能决策用雷达、IMU、编码器和 CAD 先验。底层每 0.5 ms 仿真时间执行一次，电机限幅、真实接触与物理稳定约束仍生效。路径长度是在当前候选图上比较得到。

实时窗口可从第二个终端打开。在 Ubuntu 安装 `python3-gi` 和 `gir1.2-gtk-3.0` 后运行：

```bash
/usr/bin/python3 -m wheelleg_warp.research.robomaster_2026_official.view_training runs/fly
```

运行输出目录必须是新目录。程序会保存 `status.json` 和 `navigation/report.json`、`goal_plan.json`、`trajectory.npz` 与诊断信息。使用 `Ctrl+C` 或在输出根目录创建 `STOP` 文件可停止运行。

## 复现批末对照

```bash
MUJOCO_GL=egl python tools/run_batch8.py compare --output runs/batch8-compare --cuda
/usr/bin/python3 -m wheelleg_warp.research.robomaster_2026_official.view_training runs/batch8-compare
```

第二条命令在另一个终端执行。对照用同一版最终控制器在官方 v10 跑五组目标，每组规则、批前 PPO 和批后 PPO 各一次，共 15 次。数据写入 `runs/batch8-compare/final_comparison/`。比较效率时，用双方都成功的相同目标计算物理时间和正机械功的均值。成功还要求实际技能完成、终点稳住并满足物理和碰撞评分。正机械功由关节力矩与角速度积分得到。

## 参数与代码位置

第八批用 compact_v2 训练 24 回合，共 24 次 PPO 更新。学习率 0.0003，PPO 每回合最多 6 个 epoch，minibatch 128，概率比裁剪 0.2，关键决策权重 16。速度分布缩放为 3，任务巡航标称 0.6 m/s，普通平地巡航上限 1.35 m/s，转向上限 1.2 rad/s。训练奖励时间成本为 0.9/s、正机械功成本为 0.0025/J，成功 +30、失败 −45。完整参数与训练起终点见 [protocol.json](../config/batch8/protocol.json)。

- 场地、规划、技能切换与评估入口在 `wheelleg_warp/research/robomaster_2026_official/`。
- 雷达定位、轮胎支撑、技能执行和高层模型在 `wheelleg_warp/autonomy/`。
- MuJoCo 机器人模型和底层控制在 `wheelleg_ppo/`，标定在 `wheelleg_warp/calibration/`。
- `models/batch8_trained.pt` 和 `models/batch8_initial.pt` 是 CPU 可加载的冻结策略。包含 actor/critic 参数、采样种子与运行配置。若需恢复 Adam、回合游标或从中断处继续训练，应使用原工作区里的完整训练断点。
