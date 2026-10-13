# Qling 已验证可完成任务的策略存档（2026-08-31）

| 文件 | 任务 | 验证成绩（真起点/修正口径） | 环境 kind / obs / act |
|---|---|---|---|
| v0_30M_agent.pt | 点物体桌面拖拽（10k 任务分布） | 92.2% placed / 89.1% success（可行性天花板 ~94.5%） | drag / 27 / 7 |
| cont_v2_10M_agent.pt | 30×20 容器 180° 调头（0 换抓） | **100%**（256/256，13 抓取全绿） | container / 35 / 7 |
| rg50_ctd_agent.pt | 50×40 原始尺寸调头（1 换抓，slot_y=0.40） | **100%**（512/512，全部经计划换抓） | regrasp / 37 / 8 |
| rg45_8k_v2_agent.pt | 45×35 调头（剧本换抓版） | 63.3%（成功全经换抓；残余失败=出工作区） | regrasp / 37 / 8 |
| bottle_v3_10M_agent.pt | compare_exp 躺瓶 SE(2) 全位姿（20 抓取候选） | **100%**（critic 选抓取 6/8；~4M 步中期快照，训练仍在续） | bottle / 35 / 7 |
| task1_flip_v4_final.pt | 榻榻米翻面（Nakatsuru 图 8 任务 1，夹短边绕长边翻 180°，2.5 kg，固定底座+台）| **critic 一次选中 0.996/0.993**（留出 2048 任务 ×2），随机候选 0.36，oracle 0.999；中位 1.5 s | slab_manifold / 47 / 8 |
| task1_flip_v4_6M.pt | 同上，6M 步早期快照 | 0.958/0.953（留出 2048 ×2） | slab_manifold / 47 / 8 |
| task1_flip3d_s4r_final.pt | 榻榻米翻面**三维版**（同布置；SE(3) 刚性板，打滑受限夹持：绕板长轴 4 N·m / 绕法向 1.5 N·m 的力矩盒约束，夹持线自由；2.2–2.8 kg，固定底座）| **critic 一次选中 0.970/0.972**（留出 2048 任务 ×2），随机候选 0.50，oracle 1.000（1024 任务）；中位 1.5 s；死亡（n=512）：静力学无解 14、失去接触 5 | plate3d / 63 / 8 |
| task1_flip3d_s5_final.pt | 同上三维版，**加真机约束**：J2 −117～116°、板—连杆胶囊体碰撞判死、掉落判死（板转角超腕转角 8°/步或 >15°/步）| **critic 一次选中 0.966/0.977**（留出 2048 ×2），随机 0.41，oracle 1.000（1024）；中位 1.9 s；核对（n=512）：J2 越界 0、连杆-板最小间隙 1.7 cm、掉落 0、峰值关节速度 ≤ 89°/s | plate3d / 63 / 8 |
| task1_flip3d_s6b_final.pt | 同上真机约束版，**再加夹持基本不动**：绕夹持线力矩容量 2.8 N·m（不再是自由铰链）、夹持处每步相对转动 > 3° 判死 | **critic 一次选中 0.719/0.741**（留出 2048 ×2），随机 0.14，oracle 0.869（1024）；中位 6.7 s；核对（n=512）：J2 越界 0、连杆-板最小间隙 1.0 cm、掉落 0、峰值关节速度 ≤ 37°/s、夹持每步相对转动最大 2.9°、每回合总转动中位 铰链 63° / 滚转 14° / 偏航 44° | plate3d / 63 / 8 |

- task1_flip3d_s5_config.yaml（真机约束版，**推荐**）与 task1_flip3d_s4r_config.yaml 为三维版的完整解析配置；核对：`python -m drag.runs.audit3d --config drag/config_task1_flip3d_s5.yaml --ckpt models/task1_flip3d_s5_final.pt`；留出评测：`python -m drag.eval_plate3d --config drag/config_task1_flip3d_s4r.yaml --ckpt models/task1_flip3d_s4r_final.pt --n 2048`；解剖：`python -m drag.runs.autopsy3d ...`。
- task1_flip_v4_config.yaml 为任务 1 的完整解析配置；留出评测：`python -m drag.eval_manifold --config drag/config_task1_flip.yaml --ckpt models/task1_flip_v4_final.pt --n 2048`。
- 配套 `*_config.yaml` 为各自训练时的完整解析配置（复现入口：`python -m drag.train_drag --config <yaml>`）。
- 加载评测：见 drag/eval_container.py、drag/autopsy_regrasp.py、drag/eval_final.py 的 Agent 构造方式（hidden 512，squashed_entropy）。
- 注意：bottle/regrasp_free 类环境评测须用 2026-08-31 修复后的代码（倾角-方位保持、候选主序选择器、start_mode 生效）。
- 待补：rg45f（自由 regrasp）训练中，收官后追加。

| compose_gen_train4.pt | 几何约束组合通才（xArm7，compose 环境：工具点落在面/线/球/柱 + 工具轴锥，策略只看投影矩阵/投影进度梯度/裕度）；训练族 笔/面、笔/线、笔/线+锥、面贴面 | 8 个基础族平均成功 0.743（零样本族与专家持平），5 个未见组合族 0.642（锥专家 0.642，裕度律 0.583，纯进度 0.066）；2048 任务/族 | compose / 68 / 8 |
| compose_gen_all8.pt | 同上，8 族全训 | 与 gen_train4 相同水平 | compose / 68 / 8 |
| compose_gen_obs8.pt | 同上 + 静态球障碍/地面碰撞通道（4 核 × 无/静态障碍） | 9 个 _obs 族 0.44–0.83（5 族零样本），均值 0.665；纯进度 + 裁剪 0.681 | compose / 70 / 8 |
| compose_gen_dyn12.pt | 同上 + 运动球（4 核 × 无/静/动，观测裕度漂移） | 9 个 _dyn 族均值 0.548（纯进度 + 裁剪 0.637，裕度律 0.484） | compose / 72 / 8 |
| compose_ineq_clip2_s.pt | **不等式组合推荐**：9 槽通用不等式通道（锥/滚转锥/球/地面/墙/平板/球内），按裕度排序取 4 个的观测 + 环境侧活动集裁剪 clip2（关节限位入裁剪、二阶检查、停住兜底）；训练 5 核 × {无, 锥, 障碍, 墙, 平板} 25 族 | 组均值 训练族 0.711 / 未见两两组合 0.636 / 三四通道 0.521 / 未见种类 0.658（纯进度 + clip2 0.712/0.646/0.547/0.674 同噪声；换种子差 ≤1 点） | compose / 88 / 8 |
| compose_ineq_fb_b.pt | clip2 之上加停住察觉观测（上一步实际速度比、实际进度比），训练覆盖全部两两/三三/四四组合 80 族，80M | 0.716 / 0.657 / 0.571 / 0.677（纯进度 + clip2 0.712/0.646/0.547/0.674；三四通道组高 2.4 点，笔/面四通道族高 5–6 点）；预览观测版 pv_b 同成绩、3 倍训练代价 | compose / 90 / 8 |
| compose_lp_clip.pt | 长路径设定（论文关节游走基准，compose/longpath.py）：接口策略，训练与部署都裁剪，100M 步，宽 1024 | jw100 xarm7 真值起点：S 90.0 / R 95.7 / p10 99.4（论文旗舰记录 87.0 / 95.7 / 88.9；裕度律 + 裁剪 97.0 / 99.1）；零样本加障碍 61、墙 79 | longpath / 147 / 8 |
| compose_lp_nclip.pt | 同上，不裁剪训练 | S 77.0 / R 90.9；部署时加裁剪 94.0 / 97.9 | longpath / 147 / 8 |
| compose_ineq_soft_s.pt | 同训练族，策略侧软最小值表示、不裁剪（策略侧表示里最稳） | 0.675 / 0.565 / 0.410 / 0.547（按种类分槽版未见种类只有 0.318） | compose / 61 / 8 |
- compose 评测：`python -m compose.eval --ckpt models/compose_gen_train4.pt --config compose/configs/gen_train4.yaml`；解析基线 `--baseline margin|progress [--clip]`；不等式组合矩阵 `compose/eval_ineq.sh <names>`（配置 `compose/configs/<name>.yaml` 决定观测布局与裁剪）。
