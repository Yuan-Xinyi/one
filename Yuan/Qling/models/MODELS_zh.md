# 模型清单（地形拖拽线）

命名规则：`任务_观测_环境数_步数`。所有成绩为 32 个留出地形（bank_eval.npz，
训练中从未见过）上 512 任务、真起点、离线审计的成功率；容差 12mm/6°。

## 观测变体的含义

| 观测名 | 观测内容 | 对应 legged_gym 谱系 |
|---|---|---|
| fieldpreview | 35 维基础 + 22 维**场系数预览**（前后 ±8cm 的静置高度/俯仰/导数 + 目标场值） | 特权感知 |
| heightscan | 35 维基础 + 9 维**原始地形高度采样**（±12cm 共 7 点 + 目标区 2 点，深度相机可直接测） | 感知策略 scandots |
| historymem | 35 维基础 + 24 维**走过剖面历史**（过去 1.2s 的 8 个 (Δy,Δz,φ) 采样） | 盲策略+本体历史 |
| blindreactive | 35 维基础（纯本体+任务，无任何地形信息，靠物体姿态感知脚下） | 纯盲下限 |
| flatconstraint | 观测同 fieldpreview，但**约束行冻结为平地形式**（消融基线，物理非法） | — |

## 各模型

| 文件 | 留出成绩 | 角色 |
|---|---|---|
| terrain_fieldpreview_512env_120M | **95.7%** | **总旗舰**（512 环境两个退火周期，原名 v2） |
| terrain_heightscan_4096env_60M | **94.7%** | **传感器可部署代表**（4096 环境组最强） |
| terrain_heightscan_4096env_120M | 94.3% | 第二周期饱和验证（不如 60M 版） |
| terrain_fieldpreview_4096env_60M | 92.4% | 4096 组同预算参照（欠训：更新数仅 512 组的 1/8） |
| terrain_historymem_4096env_60M | 92.2% | 记忆消融（比纯盲 +0.8，3+ 折线 +4.2） |
| terrain_blindreactive_4096env_60M | 91.4% | 纯反应下限（4096 组） |
| terrain_blindreactive_512env_60M | 91.2% | 纯反应下限（512 组，与 94.1% 的 512/60M 场预览版同预算对照） |
| terrain_flatconstraint_512env_20M | 88.5%* | 消融：*平面成功率虚高，穿透 p99 100mm / 悬空 p99 71mm，物理非法 |

注：512 环境 60M 的场预览版（原名 v1，留出 94.1%）未单独归档——它是
terrain_fieldpreview_512env_120M 的第一个周期，runs/terrain_v1_60M 有完整日志。

## 旧 run 目录名对照（runs/ 下保持原名以保 provenance）

| runs/ 目录 | 即 |
|---|---|
| terrain_v1_60M | fieldpreview 512env 60M（第一周期） |
| terrain_v2_120M | fieldpreview 512env 120M（总旗舰） |
| terrain_v3_180M | fieldpreview 512env 180M（第三周期，饱和 95.5%） |
| terrain_blind_60M | blindreactive 512env 60M |
| terrain_fixeda_20M | flatconstraint 512env 20M |
| terrain_{v1,scan,mem,blind}_4k_60M | 对应四变体 4096env 60M |
| terrain_scan_4k_120M | heightscan 4096env 120M |
