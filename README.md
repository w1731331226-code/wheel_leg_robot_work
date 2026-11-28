# 五连杆轮腿机器人多地形自主导航

本项目在 MuJoCo 中用五连杆轮腿机器人完成 RoboMaster 2026 超级对抗赛风格场地的连续导航。输入场地上的起点和终点后，规划器在 CAD 候选图上按路径长度比较轮行和跳越通道。高层 PPO 决定提早准备、接近速度、技能切换和部分起跳参数。底层用经典控制维持平衡、控制腿长和轮矩，按接触状态完成起跳、空中纠姿、落地和续行。

当前版本对应第八批最终对照，提供控制与感知源码、机器人模型、标定、批次配置、冻结权重和使用手册。支持点目标导航、飞坡、低净空隧道、低门槛、平台跳、起伏路面及其组合。导航依赖预先配准的 CAD 与在线雷达、IMU 和编码器。运行时通过 MuJoCo 仿真循环调度，无需 ROS。

- [WSL2 安装与使用手册](docs/USAGE.md)
- [下载运行场地资源](https://github.com/w1731331226-code/wheel_leg_robot_work/releases/tag/batch8-v1)
- [第八批配置及五组起终点](config/batch8/protocol.json)
- [批末15次对照数据](config/batch8/comparison_metrics.json)
- [批末运行记录对应的源码哈希](config/batch8/final_controller_sources.json)

## WSL2 快速开始

在 WSL2 的 Ubuntu 中进入 Linux 主目录，按[手册](docs/USAGE.md)安装依赖，下载并解压场地包。之后从仓库根目录运行以下命令：

```bash
source .venv/bin/activate
export PYTHONPATH=.:wheelleg_ppo/tools
python tools/run_batch8.py plan --case 3
python tools/run_batch8.py navigate --case 3 --output runs/fly
```

第 3 组演示飞坡跳跃、落地与续行。实时窗口和 15 次批末对照的命令见手册。

## 第八批成果

官方 v10 场地上，每组目标各运行一次规则、训练前 PPO 和训练后 PPO。三者共用最终控制器和规划入口。规则通过 4/5，训练前 PPO 通过 3/5，训练后 PPO 通过 5/5。训练后 PPO 与规则共同成功的 4 组中，平均物理耗时为 33.27 对 31.47 秒，平均正机械功为 303.43 对 312.77 J。训练后 PPO 多通过一组、正机械功少约 3.0%，耗时多 5.7%。这些数字来自本批5个开发目标和一个动作采样种子。

24次正式训练原始成绩是 20/24。另用冻结权重补测部分任务后，24项训练路线均有各自的最新通过记录。两组证据对应不同控制版本和运行条件。

## 运行范围

在 Linux 或 Windows 的 WSL2 中，下载源码和 Release 的场地包即可按手册运行。机器人模型子项目的原有 MIT 许可见 [wheelleg_ppo/LICENSE](wheelleg_ppo/LICENSE)。官方场地资料见 [RoboMaster 官方发布帖](https://bbs.robomaster.com/article/814728)。
