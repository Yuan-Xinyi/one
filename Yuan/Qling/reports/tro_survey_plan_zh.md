# 约束组合研究线：新颖性调查与可行的研究计划

> **调查报告｜2026 年 10 月 15 日**
> **对象：** "几何约束的可组合性"这条研究线（等式约束投影、不等式约束的活动约束修正、裕度上升律、死胡同判据、零样本组合、四台机械臂的长路径结果）。
> **方法：** 六个方向并行检索（经典任务优先级与不等式约束；强化学习的安全过滤；约束条件化与约束无关的策略；退化、死锁与可行性判据；学习式冗余解算与解析裕度律；长路径应用与约束形式语言），共读取约 110 篇一手来源的摘要或全文；最关键的十余篇由我亲自复核。检索预算用尽处与未能取得全文处在文末列出。
> **结论先行：** 机制层面几乎全部有先例，不能再作为贡献；留下来的是五件实证与判据性质的东西，其中两件与已发表结果相反、值得单独写。按此给出三个方案，推荐"低风险方案 + RA-L 修订"立即执行，T-RO 级方案以两个试验的结果为开关。

## 1. 原来的主张与调查结果对照

把这条线此前的主张拆成五条，逐条写明谁先做过、还剩什么。

| 编号 | 原主张 | 最接近的先例 | 调查结论 | 剩余的新内容 |
|---|---|---|---|---|
| C1 | 同一任务的不同写法只要行空间相同就给出同一投影矩阵，因此只看投影矩阵的控制器对写法不变 | Liégeois 1977；Siciliano 与 Slotine 1991（增广与逐级投影在相容时一致）；iTaSC（De Schutter 2007）以"几何地写约束、控制器不变"为卖点；Howard、Towell、Lin、Armesto（2009–2018）的"一个零空间策略在不同约束下复用" | 数学上是推论；作为控制器设计原则有先例 | 把投影矩阵本身作为学习策略的观测，并验证策略对约束写法逐位不变（2e-6）；没有人陈述或检验过"学习策略对约束描述不变" |
| C2 | 不等式组合的退化是梯度正线性相关而非秩亏；上升宽度 $w=0$ 判定局部死胡同 | Fliege 与 Svaiter 2000、Désidéri 2012（同一量：梯度凸包到原点的距离）；Tan 与 Dimarogonas 2022、Mousavi 等 2026（同一线性规划作为障碍函数相容性裕度，离线验证）；Dai 等 2024、Cohen–Lavretsky–Ames 2025、Molnar 与 Ames 2023（Farkas 型相容条件）；Grover 等 2020/2022（死锁 = 标称控制落在活动约束法向锥内）；Park–Chang–Kim 1999 的"算法障碍" | 量、条件、死锁的力平衡解释都有先例 | 与控制器无关的死胡同形式（$0\in\mathrm{conv}\{Pg_i\}$，对任何无记忆律包括安全过滤都成立）；作为逐状态统计沿轨迹测量并与失败重合；"等式秩亏对不等式正相关"的对比表述；Wendel 参考曲线（领域内无人用过） |
| C3 机制 | 环境一侧修正层：零空间里的二次规划 + 漂移项 + 一步校核，任意控制律可用 | Kanoun 2011、Escande 2014、Flacco SNS 2015、Kazemipour 2022（在线增删关节与笛卡尔硬约束）、Notomista 2020/2023；Faverjon 与 Tournassoud 1987（我们的半空间条件就是他们的速度阻尼器）；Dalal 2018、OptLayer 2018、Cheng 2019（强化学习动作投影）；ATACOM 2021/2024（切空间动作 + 漂移补偿）；Yang 等 2021（Franka 上策略在不等式任务零空间里学习）；OSCBF 2025（机械臂上数百条障碍函数约束） | 完全有先例 | 只剩"姿态锥作为半空间之一 + 零空间内 Hildreth + 一步减半"这个工程组合，不能作为贡献 |
| C3 测量 | 有修正层时，任何控制律对没见过的约束种类与组合零样本可用，与专门训练持平；学习只多不到 2 个点 | Emam 2022（模块化，新障碍布局零样本但未持平）；iKinQP-RL 2024、Acc-CBF-QP 2026（过滤让无约束训练的策略应付运行时障碍）；Armesto 2018（示教策略重投影到未见约束）；Oh 等 2026（定理：足够宽松的过滤保持最优回报） | 持平表没有先例 | 对没见过的约束**种类**（而不只是实例）的零样本持平表；"平凡的进度律 + 修正层"这一行没人测过 |
| C4 | 解析裕度律加修正层在四臂基准上 97–100%，不低于学习策略；学习策略剩下平滑与对修正层不依赖；训练带过滤的策略离开过滤崩溃 | 软最小值障碍（Rabiee 与 Hoagg 2023、Molnar 与 Ames 2023）；"训练带过滤则依赖过滤"已被六个组复现（Hamilton 2022：0.92→0.34；CBF-RL 2026：98.8→38.7；Pizarro 2025；PS2-RL 2026）；**反向证据**：Pizarro 2025 与 CoFiT 2026 报告"无过滤训练的策略加过滤后回报下降、更抖"，Gros 与 Zanon 2020 理论上说投影次优 | 依赖现象是复现；软最小值算子是标准 | 把软最小值裕度的零空间梯度当控制律并在同一基准上与学习策略比（没人做过）；"无过滤训练的策略加过滤后变好且不抖"与三篇已发表结果相反，需要可比指标与解释；反向次数这类平滑指标比较学习与解析律（没人做过） |
| C5 | 应用：多米长路径、锥、横向容差、限位、自碰撞，四台机械臂，严格上界 | Gleicher 组的图规划器（Stampede 2019、IKLink 2024、Anytime RA-L 2025：1.3–2.3 米焊接路径，接受"重构"）；Yin 等 2024（动态规划 + 断点）；Shen 等 2026（增材制造：投影 + 姿态容差 + 碰撞，离线）；RangedIK 2023（容差作为障碍代价）；约束语言：TSR 2011、OMPL 约束交集 2019、eTaSL 2014、SecMPC 2022、Giskard 2026 | "可组合约束"的措辞被占用三次；容差语法有先例 | 领域内没有"数千条多米路径、多台机械臂、严格上界"的完成率基准；在线组合未见约束集的控制器没人评测过路径完成 |

## 2. 分方向摘要

每个方向只列对判断有影响的工作；完整清单见各方向的检索记录。

### 2.1 经典任务优先级与不等式约束

| 工作 | 内容 | 对我们的意义 |
|---|---|---|
| Faverjon 与 Tournassoud 1987（ICRA） | 速度阻尼器 $\dot d\ge-\xi(d-d_s)/(d_i-d_s)$ 作为局部二次规划的不等式 | 我们的裕度半空间条件就是它，必须引用 |
| Kanoun、Lamiraux、Wieber 2011（T-RO、RSS） | 任意优先级的不等式任务，级联二次规划，松弛变量 | 机制先例；不可行只被"检测"，无判据 |
| Escande、Mansard、Wieber 2014（IJRR） | 层级二次规划，一个活动集求解整个等式/不等式层级 | 机制先例 |
| Flacco、De Luca、Khatib 2015（T-RO）SNS；Kazemipour 等 2022（IROS） | 零空间饱和；2022 版把关节与笛卡尔硬约束统一、在线增删 | "在线增删约束、任务律不动"就是零样本组合的机制先例 |
| Moe 等 2016（Frontiers） | 集合任务，2^j 模式切换，Lyapunov 稳定；假设任务相容 | 退化只按秩处理，支持我们"秩不是正确的检验"的表述 |
| Di Lillo 等 2018/2019；Di Lillo、Di Vito、Antonelli（T-ASE） | 多种集合任务同时；承认"作为局部规划器易陷局部极小"，加采样规划 | 死胡同被经验性承认，未刻画 |
| Rubrecht 等 2012（Autonomous Robots） | "约束相容性"，一步可行性检验与回退 | 全文未取得；投稿前必读 |
| Notomista 等 2020/2023；Basso 与 Pettersen 2020 | 集合任务改写成障碍函数二次规划，时变优先级 | 集合任务→障碍函数的演化本身说明切换式律的抖动是公认问题 |
| Decré 等 2009（iTaSC）；Aertbeliën 与 De Schutter 2014（eTaSL） | 任务写成几何特征之间的约束，表达式图，"部分约束的可组合性" | "几何地写约束、控制器不变"的最早卖点 |

### 2.2 强化学习的安全过滤

| 工作 | 内容 | 对我们的意义 |
|---|---|---|
| Dalal 等 2018 | 一步线性化约束的闭式投影，训练在环 | 一步前瞻的先例 |
| Pham 等 2018 OptLayer（ICRA） | UR5 关节空间二次规划层，56 条约束，训练在环 | 机械臂上的二次规划动作层先例 |
| Yang、Stork、Stoyanov 2021（ECMR） | Franka 上策略作为最低优先级任务在不等式任务零空间里学习 | "策略在不等式约束零空间里学习"已发表 |
| Liu 等 ATACOM（CoRL 2021；T-RO 2024） | 松弛变量、切空间基、漂移补偿与漂移裁剪；策略只看状态 | 最接近的架构；缺活动集二次规划、速度重限幅、一步校核；没有换约束不重训的实验 |
| Morton 与 Pavone 2025 OSCBF | 7 自由度 1 kHz 障碍函数二次规划，上千条约束含自碰撞 | 约束种类是我们的超集；无学习、无 2×2 |
| Muraccioli 等 2026；Spalter 等 2024 | 无约束训练的策略 + 事后过滤 | "无过滤训练 + 部署过滤"的设定有先例，但只报安全不报增益与平滑 |
| Hamilton 等 2022；Pizarro 等 2025（RA-L）；CBF-RL 2026；PS2-RL 2026；S2C 2026 | 训练带过滤→依赖过滤，数字与我们同量级 | 我们的 90→20 是复现，不是发现 |
| Pizarro 2025、CoFiT 2026、Gros 与 Zanon 2020 | 无过滤训练的策略加过滤后回报下降、更抖；理论上投影次优 | **与我们的结果相反**；我们的解释应是"过滤只动零空间，不碰行空间的进度分量"，需要可比指标（命令总变差、修正量均方） |
| Oh 等 2026 | 定理：足够宽松的过滤保持渐近最优回报 | 支持"过滤可以承担成绩"的读法 |
| Hsu、Hu、Fisac 2023；Krasowski 等 2023；Brunke 等 2022 | 安全过滤的统一视角与分类；"过滤感知学习"列为开放方向 | 采用这套词汇；不要把修正层叫障碍函数除非证明前向不变 |

### 2.3 约束条件化与约束无关的策略

| 工作 | 内容 | 对我们的意义 |
|---|---|---|
| Howard 2009；Towell 2010；Lin 2015；Armesto 2017/2018（RSS、IJRR） | 示教学习：学一个无约束策略，用投影矩阵在未见约束下复用（平面学、曲面用） | "一个零空间策略跨约束复用"的思想归他们；投影在控制器里，策略看不见 |
| Shen 等 2022（Entropy） | 每连杆最近障碍距离作为定长观测，障碍数可变 | "槽位"思想在障碍上有先例 |
| Sharma 等 2020（CoRL） | 策略选择控制器层级，观测含约束类型与轴 | 约束感知而非约束无关 |
| "Constraint-aware Policy for Compliant Manipulation" 2023/2024 | 六维约束无关观测，一个环境训练，零样本到抽屉、门 | 叙事最接近；基于力、一自由度、无组合 |
| Lee 等 2026 | 任务空间策略 + 关节二次规划，"裕度与障碍运行时可改" | 零样本改约束的说法有先例 |
| Foland 等 2025 | 约束盲的扩散策略只能粗略学到约束流形 | 给策略显式投影矩阵的动机 |
| ReKep 2024、GeoManip 2025、Diffusion-CCSP 2023 | 几何约束作为接口（视觉语言模型）；"新约束组合的零样本泛化"措辞在放置任务里 | 措辞被占用，要换词并引用 |

结论：没有人把投影矩阵、投影后的进度梯度、裕度与漂移通道一起作为策略观测；也没有人检验策略对约束描述的不变性。这是 C1 真正剩下的部分。

### 2.4 退化、死锁与可行性判据

| 工作 | 内容 | 对我们的意义 |
|---|---|---|
| Fliege 与 Svaiter 2000；Désidéri 2012 | 多目标最速下降方向；梯度凸包最小范数元；为零即 Pareto 临界 | 上升宽度就是这个量，按此命名并引用 |
| Davis 1954；Kolda–Lewis–Torczon 2003 | 正基、正张成、余弦测度 | 用标准术语"正线性无关" |
| Tan 与 Dimarogonas 2022（CDC） | $c(x)=\max t$ s.t. $A u+b\ge t\mathbf 1$ 作为障碍函数相容性裕度，离线网格验证 | 同一线性规划已用作相容性裕度；差别是我们逐状态沿轨迹、在等式零空间内 |
| Dai 等 2024；Cohen、Lavretsky、Ames 2025；Molnar 与 Ames 2023 | Farkas 型相容条件 $\sum\lambda_i d_i=0,\lambda\ge0\Rightarrow\sum\lambda_i c_i\ge0$ | 我们的齐次形式是特例 |
| Grover、Liu、Sycara 2020/2022（WAFR、IJRR） | 死锁 = 标称控制落在活动约束法向的锥包内（KKT 力平衡） | 最接近的"正组合条件刻画驻停"；他们依赖标称控制器，我们的 $w=0$ 与控制器无关 |
| Koren 与 Borenstein 1991 | 势场法固有局限：陷阱、窄道振荡 | 死胡同的经典形式 |
| Park、Chang、Kim 1999（IROS） | 不等式约束下冗余解算的"算法障碍"临界点 | 机械臂文献里最近的概念；全文未取得，投稿前必读 |
| van den Berg 等 2011 ORCA | 半平面交为空时取"最安全速度"的线性规划 | 同一线性规划自 2009 年起作为回退控制器 |
| Cui 等 2026（IJRR 稿） | 位形空间异质约束的可行性距离场，按最小值合成 | 合成裕度有，无正相关检验 |
| Morton 等 2026 ElastiQP | 所有不等式精确 ℓ1 松弛，永不报不可行 | 机械臂实践把冲突当求解器麻烦；是我们的反衬 |
| Wendel 1962；Cover 1965 | 随机向量共半空间概率 | 机器人与控制文献无人用过；需注明对称独立同分布假设在真实梯度上不成立，只作参考曲线 |

一处表述风险：$w=0$ 本身不强制停止；只有当正相关子集的公共切子空间与任务要求的交为零时才停。论文里要么按此陈述，要么把 $w$ 定义在"严格改善"的意义上。

### 2.5 学习式冗余解算与解析裕度律

| 工作 | 内容 | 对我们的意义 |
|---|---|---|
| Shen 等 2022；Mo 等 2026（Actuators）；Kumar 等 2021 | 零空间强化学习，基线是弱的梯度投影法；记载硬最小值切换时振荡 | 领域叙事是"学习替代解析"；无人用强基线 |
| Chan 与 Dubey 1995；Marey 与 Chaumette 2010 | 加权最小范数；只在离开内安全带时激活的门限律，带 S 形平滑 | "只在需要时激活"是有意设计；论文里要说"与最大化行程的目标不匹配"而不是"经典律错了" |
| Mansard 2009；Lee 2012；Jarquín 2013；Dietrich 2012/2015 | 单边约束的连续激活、平滑任务切换、连续投影 | 激活不连续与补救都有记载；审稿人会点名 |
| Rabiee 与 Hoagg 2023；Molnar 与 Ames 2023 | 软最小值障碍函数 | 算子是标准的；我们的贡献只能是发现 |
| Hauser 与 Emmons 2018；Zhong 等 2024；Yin 等 2024 | 全局冗余解算、动态规划 | 审稿人会要全局解作为上界 |

### 2.6 长路径应用与约束形式语言

| 工作 | 内容 | 对我们的意义 |
|---|---|---|
| Stampede 2019；IKLink 2024；Wang 与 Gleicher 2025（RA-L） | 多米焊接与 Bézier 路径，iiwa/Panda/Sawyer，允许重构的图规划 | 最近的应用对手；规模可比，必须跑在我们的任务上或说明为何不跑 |
| Yin 等 2024 两篇 | 动态规划 + 断点；沿法向可调整带 | 与我们的"横向容差"同形；单约束类 |
| Shen 等 2026（增材制造） | 投影到自运动流形 + 姿态容差 + 可微碰撞 | 结构孪生，离线单平台 |
| RangedIK 2023 | 容差作为障碍代价的反应式逆运动学 | 控制器侧的容差语法先例 |
| Berenson 2011 TSR；Kingston、Moll、Kavraki 2019；Englert 2021 | 位姿区间盒、约束交集、序列流形 | 等式侧就是 OMPL 的约束交集；锥、管道、球面不在 TSR 盒里 |
| eTaSL 2014；Toussaint 2022；Stelter 等 2026（Giskard，八台机器人） | "任意并行/串行的运动约束排列" | "可组合约束"措辞被占用三次；不要作标题 |
| Yuan、Wan、Harada 2026（arXiv） | 我们自己的直线混合零空间控制 | 新稿必须开头列出相对它的增量 |

## 3. 还能主张什么

按分量排序，每条附"必须补的证据"。

1. **多约束长路径完成率基准**（四台机械臂、每台 2000 条任务、严格上界、逐任务记录、统一格式发布）。领域内没有同类基准；现有工作在 OMPL 玩具流形、十来个 Panda 问题或十条随机 Bézier 上评。补：跑 IKLink 或 Stampede 类离线规划器作对照；给出全局解或动态规划上界的子集。
2. **机械臂上的 2×2 矩阵与约束种类迁移**：训练带/不带修正层 × 部署带/不带，四台机械臂，加新种类约束（墙、球、地面）。其中"无过滤训练的策略加过滤后变好且不抖"与 Pizarro 2025、CoFiT 2026 相反，是可单独成文的发现。补：与他们可比的指标（命令总变差、修正量均方）；机制实验（修正分量在行空间的投影为零，证明过滤只动零空间）。
3. **解析裕度律作为强基线与经典律失败的诊断**：软最小值裕度的零空间梯度 + 修正层在四臂 97–100%。补：审稿人会要的基线（Marey–Chaumette 门限律、加权最小范数、NEO 式速度阻尼二次规划、SNS、连续障碍函数二次规划、ATACOM 式松弛）；平滑指标下的反向次数对比；"平滑后差距是否消失"的实验（已有：压幅值低通后仍是旗舰的 4–17 倍）。
4. **与控制器无关的死胡同判据及其统计**：$0\in\mathrm{conv}\{Pg_i\}$ 作为逐状态量，沿轨迹与失败重合；等式秩亏对不等式正相关的对比；Wendel 参考曲线。补：按 Fliege–Svaiter、Tan–Dimarogonas、Grover 的谱系命名；陈述精度（见 2.4）；Park–Chang–Kim 1999 全文核对。
5. **策略观测的描述不变性**：行空间论证 + 一个网络跑平面、直线、点、球面、圆柱面、两平面合成直线。补：与 Armesto 2018（投影在控制器里）和 ATACOM（策略只看状态）逐点对比。

**不能再说的**：组合机制、二次规划过滤、零空间里学习、"可组合约束"、"零样本约束组合"这些词；"瞬时准则失败"这句话。

## 4. 研究计划

### 4.1 三个方案

**方案甲（低风险，3–4 个月，RA-L 或 T-ASE）：《约束无关的零空间控制结构：过滤承担什么、学习补充什么》。** 以第 3 节的第 1、2、3、5 条为内容，第 4 条作分析小节。工作包：

| 工作包 | 内容 | 产出与验收 | 时间 |
|---|---|---|---|
| 甲-1 基线补齐 | 在论文仓库的四臂关节游走集与直线集上实现并跑：Marey–Chaumette 门限律（S 形平滑）、加权最小范数、速度阻尼二次规划（NEO 式）、SNS、连续障碍函数二次规划（OSCBF 形式）、ATACOM 式松弛过滤；IKLink 或 Stampede 离线规划器在 100 条任务子集上 | 每条基线一行 S / R / p10 / 反向次数；离线规划器的完成率与时间 | 4 周 |
| 甲-2 2×2 矩阵与迁移 | 训练带/不带修正层 × 部署带/不带，四台机械臂（需各训一版"带修正层训练"的旗舰，每台约 2.4 亿步）；部署时加墙、球、地面三类新约束 | 四臂 2×2 表；新约束零样本表；命令总变差与修正量均方 | 5 周（训练可并行） |
| 甲-3 机制实验 | 证明修正只动零空间：测修正分量在位置雅可比行空间的投影；给出"为何加过滤后不抖"的解释实验 | 一张图 + 一段 | 1 周 |
| 甲-4 死胡同统计 | 四臂基准上逐状态 $w$，失败前的 $w$ 轨迹，与失败重合率；Wendel 曲线 | 一节 + 一张图 | 2 周 |
| 甲-5 基准发布 | 四臂 × 2000 任务 × 严格上界 × 逐任务记录，统一格式与运行脚本 | 公开仓库 | 2 周 |
| 甲-6 真机 | xArm7（已有部署工具）跑修正层 + 旗舰与裕度律各 10 条任务 | 完成率、跟踪误差、周期耗时 | 2 周 |

**方案乙（中风险，6–9 个月，T-RO）：在甲之上加"死胡同的预见与规避"。** 这是唯一结构性的开放问题：所有瞬时律（含障碍函数过滤、ATACOM）在 $w\to0$ 处停住，机械臂文献把它当求解器麻烦（ElastiQP）或交给离线规划（Di Lillo）。主张：死胡同在发生前有预警窗口，带约束预览的学习策略能在窗口内改变零空间姿态避免进入；对照可行空间障碍（FS-CBF 2023，保持可行输入体积不为零，在机械臂上移植）、短视野模型预测控制、全局冗余解算上界。两个开关试验见 4.2。

**方案丙（并行，RA-L 修订）：** 修正层 + 裕度律基线接入 RA-L 论文（任务卡片已存在），四臂表补三行一列，论证按《约束组合的结果如何作用于原论文》改写。

### 4.2 两个开关试验（决定是否做乙）

- **试验一：预警窗口。** 沿修正后的进度律轨迹记录 $w_\Phi$（含进度方向的上升宽度），统计停住的失败里从健康到跌破阈值的过渡时间。若中位数不足 1 秒（20 步），死胡同几乎没有预兆，瞬时信息救不了，乙的主张站不住；若明显大于 1 秒，预见是可能的。**已做，结果见第 5 节：窗口存在但短（0.6–2.25 秒）。**
- **试验二：预见能否兑现。** 在组合环境最难的一组（三、四个约束同时）上，给现有策略加约束预览观测（沿前方路径的障碍、墙、带的几何量，参照 RA-L 的路径预览），同预算重训；成功率提高不到 10 个点则不做乙。

### 4.3 推荐

立即执行甲与丙，并行；乙以试验二的结果决定（试验一、三已做：窗口短，瞬时补救无效，预见需要更早的决策，这支持乙的主张但尚未证明学习能兑现）。理由：甲的全部材料已有七成，剩余的是基线与指标；甲的第 2 条是与已发表结果相反的发现，单凭它就有 RA-L 的分量；乙的主张若成立才有 T-RO 的分量，但它依赖两个尚未验证的假设。

### 4.4 措辞

- 用"安全过滤""动作投影""过滤感知学习""对过滤的过度依赖"这些已有词汇。
- 修正层不叫障碍函数，叫"活动约束修正"或"一步前瞻的动作投影"，除非证明前向不变。
- 上升宽度写成"投影到任务零空间的 Fliege–Svaiter 公共上升值"。
- 不用"可组合约束""零样本约束组合"做标题；可用"未见约束集下的持续路径跟踪"。
- 经典律的失败写成"目标不匹配"，不写"经典控制失败"。

## 5. 附：预警窗口试验（试验一）的结果

设置：组合环境里四个最难的约束族，每族 512 条任务，控制律是进度梯度 + 修正层（与第 2.3 节组合研究的"进度律 + 修正"同一设定）；每步记录含进度方向的上升宽度 $w_\Phi$（$w_\Phi<0.05$ 视为死胡同）和进度；失败分为"停住"（最后 10 步没有进度）和"死亡"（出锥、碰撞、超容差）。脚本 `compose/study_deadend.py`，日志 `compose/runs/study_deadend.log`。

| 约束族（零空间维数） | 成功率 | 失败数 | 停住 / 死亡 | 停住者终止于 $w_\Phi<0.05$ | 死胡同开始的时刻（中位数） | 从健康（$w_\Phi\ge0.2$）到死胡同的过渡时间：中位数（四分位） | 成功者曾低于 0.05 |
|---|---|---|---|---|---|---|---|
| 笔–平面 + 锥 + 障碍球（6） | 59% | 209 | 35% / 65% | 99% | 2.9 秒 | 2.25 秒（0.9–3.4） | 3% |
| 笔–平面 + 锥 + 障碍球 + 墙 + 带（6） | 37% | 323 | 16% / 84% | 100% | 2.1 秒 | 1.75 秒（0.8–2.6） | 23% |
| 刷–直线 + 锥 + 障碍球 + 墙（3） | 50% | 256 | 70% / 30% | 87% | 1.9 秒 | 0.75 秒（0.35–1.25） | 7% |
| 刷–直线 + 锥 + 障碍球 + 墙 + 带（3） | 50% | 256 | 69% / 31% | 89% | 1.7 秒 | 0.60 秒（0.2–1.1） | 24% |

<div class="fig"><img src="fig_ral/fig12_deadend.png"><p class="cap">图 1　死胡同前的上升宽度。(a) 以终端死胡同开始的时刻为零点，之前 2 秒内 $w_\Phi$ 的中位数与四分位带：刷–直线族从 0.35 单调降到 0.05 用时约 1.2 秒；笔–平面族长期停在 0.13 附近缓慢滑落。(b) 从健康到死胡同的过渡时间分布。</p></div>

读法：

1. **停住的失败几乎都是死胡同**（87–100% 终止于 $w_\Phi<0.05$），而且一旦进入就停到截断，瞬时律自己出不来；这证实了判据与失败的重合。
2. **死胡同有预兆，但窗口短。** 零空间三维的刷族，$w_\Phi$ 在停住前约 1.2 秒内单调下降，过渡时间中位数 0.6–0.75 秒；零空间六维的笔族过渡更慢（1.75–2.25 秒），但它们的 $w_\Phi$ 长期徘徊在 0.13，"健康"与"将死"的差别本来就小。按 4.2 节的门槛（中位数 1 秒），结果是一半过线一半不过。
3. **死胡同不是失败的全部。** 笔族 65–84% 的失败是死亡（出锥、碰撞、超容差），说明组合环境里的修正层本身还有漏网，这是甲-1、甲-3 里要先堵的工程问题，与死胡同无关。
4. 成功的任务里也有 7–24% 曾短暂跌破 0.05 又恢复，所以判据作为"必死"的预测会有假阳性；作为"此刻无法同时改善所有约束"的陈述是准确的。

### 5.1 试验三：瞬时律能否靠"保住上升宽度"避开死胡同

设置：同一环境与任务，控制律改为采样选择：每步在零空间里取 16 个候选方向（进度梯度本身加 15 个在 60° 锥内的随机偏转），每个候选经同一修正层走一步试算，按"进度增益 $+\lambda\cdot$（试算点的 $w_\Phi$ − 当前 $w_\Phi$）"打分，取最高者执行；$\lambda=0$ 是只看进度的参考。脚本 `compose/study_wascent.py`，日志 `compose/runs/study_wascent.log`。

| 约束族 | $\lambda$ | 成功率 | 失败数 | 其中停住（累计无进度步数 > 10） |
|---|---|---|---|---|
| 刷–直线 + 锥 + 障碍球 + 墙 | 0 / 2 / 5 | 50.6% / 50.4% / 49.0% | 253 / 254 / 261 | 188 / 108 / 108 |
| 刷–直线 + 锥 + 障碍球 + 墙 + 带 | 0 / 2 / 5 | 50.6% / 50.6% / 49.2% | 253 / 253 / 260 | 188 / 115 / 117 |
| 笔–平面 + 锥 + 障碍球 | 0 / 2 / 5 | 64.6% / 60.5% / 57.4% | 181 / 202 / 218 | 105 / 34 / 32 |

读法：让瞬时律同时保住上升宽度，确实把"停住"减少了四到七成，但成功率一点没涨，甚至下降：被避开的死胡同变成了出锥或碰撞死亡。也就是说，在这些状态附近，局部可选的方向要么停住、要么撞上，死胡同是更早的姿态选择造成的几何事实，用当前一步的信息已经改不了。这正是"瞬时信息不够、需要更长时域的决策"在这套体系里真正成立的地方——与原论文的直觉一致，但成立的范围是"多约束同时活动的组合任务"，不是原论文的单路径任务（那里解析律已到上限）。

对计划的影响：试验三是负结果，但对乙是好消息：它排除了"加一项解析修正就够"的廉价替代，预见必须来自更早的决策，也就是带路径与约束预览的学习策略或显式规划。试验二（预览重训）因此成为乙唯一的开关。试验一不否决乙，但把乙的主张收窄为"零空间维数低时窗口不足一秒，预见必须来自路径前方的几何预览而不是 $w$ 本身的趋势"。因此试验二（约束预览重训）仍然是乙的真正开关；此外建议一个更便宜的试验三：在解析律里加入"上升宽度的上升"（在零空间里采样若干方向，用有限差分选使 $w_\Phi$ 不下降的方向），看停住的失败能减少多少。（试验三已做，见 5.1：停住减少四到七成但成功率不涨，失败转为死亡；预见确实需要更早的决策。）

## 6. 投稿前必须全文核实的来源

- Rubrecht 等 2012（Autonomous Robots）：相容性是否已用梯度正相关定义。
- Park、Chang、Kim 1999（IROS）："算法障碍"是否即活动约束梯度的正相关临界点。
- Molnar 与 Ames 2023（L-CSS）定理 2 的原文措辞。
- Mo 等 2026（Actuators）：仅摘要。
- 2024–2025 年机械臂障碍函数论文中是否已有沿轨迹的逐状态相容性裕度（检索预算用尽，未查）。

## 7. 来源清单

经典任务优先级：Liégeois 1977 IEEE SMC；Nakamura 等 1987 IJRR；Siciliano 与 Slotine 1991 ICAR；Baerlocher 与 Boulic 2004；Kanoun 等 2011 T-RO https://hal.archives-ouvertes.fr/hal-00486755 ；Escande 等 2014 IJRR https://gepettoweb.laas.fr/uploads/Publications/2014_escande_ijrr.pdf ；Flacco 等 2015 T-RO https://www.diag.uniroma1.it/~labrob/pub/papers/IROS12_SNS.pdf ；Kazemipour 等 2022 https://arxiv.org/abs/2202.13184 ；Fiore 等 2023 T-RO https://arxiv.org/abs/2204.03974 ；Moe 等 2016 https://www.frontiersin.org/articles/10.3389/frobt.2016.00016/full ；Di Lillo 等 2018/2019 https://arxiv.org/abs/1905.12459 https://arxiv.org/abs/1905.12945 ；Simetti 与 Casalino 2016 https://doi.org/10.1007/s10846-016-0368-6 ；Rubrecht 等 2012 https://link.springer.com/article/10.1007/s10514-011-9264-x ；Faverjon 与 Tournassoud 1987 ICRA；Notomista 等 2020 https://arxiv.org/abs/2003.02968 ，2023 https://arxiv.org/abs/2310.16189 ；Basso 与 Pettersen 2020 https://arxiv.org/abs/2001.07547 ；Decré 等 2009 iTaSC；Aertbeliën 与 De Schutter 2014 eTaSL https://orocos.org/book/export/html/4001 。

安全过滤：Dalal 等 2018 https://arxiv.org/abs/1801.08757 ；Pham 等 2018 https://arxiv.org/abs/1709.07643 ；Cheng 等 2019 https://arxiv.org/abs/1903.08792 ；Gros 与 Zanon 2020 https://arxiv.org/abs/2004.00915 ；Emam 等 2022 https://arxiv.org/abs/2110.05415 ；Brunke 等 2022 https://arxiv.org/abs/2108.06266 ；Hsu 等 2023 https://arxiv.org/abs/2309.05837 ；Krasowski 等 2023 https://arxiv.org/abs/2205.06750 ；Yang 等 2021 https://www.diva-portal.org/smash/get/diva2:1605135/FULLTEXT01.pdf ；Liu 等 ATACOM https://arxiv.org/abs/2404.09080 ；Morton 与 Pavone 2025 https://arxiv.org/abs/2503.06736 ；Muraccioli 等 2026 https://arxiv.org/abs/2607.14488 ；Spalter 等 2024 https://arxiv.org/abs/2409.08233 ；Thumm 与 Althoff 2022 https://arxiv.org/abs/2205.06311 ；Kiemel 等 2024 https://arxiv.org/abs/2411.05784 ；Hamilton 等 2022 https://arxiv.org/abs/2207.04117 ；Pizarro 等 2025 https://arxiv.org/abs/2410.11671 ；Yang 等 CBF-RL 2026 https://arxiv.org/abs/2510.14959 ；Mohnot 等 CoFiT 2026 https://arxiv.org/abs/2610.02341 ；Yun 等 PS2-RL 2026 https://arxiv.org/abs/2606.14536 ；Wu 等 S2C 2026 https://arxiv.org/abs/2609.27312 ；Oh 等 2026 https://arxiv.org/abs/2510.18082 ；Brunke 等 2024 https://arxiv.org/abs/2404.12329 。

约束条件化策略：Howard 等 2009 https://homepages.inf.ed.ac.uk/svijayak/publications/howard-IROS2009.pdf ；Towell 等 2010 https://homepages.inf.ed.ac.uk/svijayak/publications/towell-IROS2010.pdf ；Lin 等 2015 https://homepages.inf.ed.ac.uk/svijayak/publications/lin-ICRA2015.pdf ；Armesto 等 2017 https://roboticsproceedings.org/rss13/p36.html ，2018 https://homepages.inf.ed.ac.uk/svijayak/publications/arnesto-IJRR2018.pdf ；Shen 等 2022 https://pmc.ncbi.nlm.nih.gov/articles/PMC8870767/ ；Sharma 等 2020 https://arxiv.org/abs/2011.04627 ；Constraint-aware Policy 2023 https://arxiv.org/abs/2311.11007 ；Lee 等 2026 https://arxiv.org/abs/2605.03363 ；Mazzaglia 等 2024 https://arxiv.org/abs/2406.04144 ；Foland 等 2025 https://arxiv.org/abs/2510.01404 ；Diffusion-CCSP 2023 https://arxiv.org/abs/2309.00966 ；ReKep 2024 https://arxiv.org/abs/2409.01652 ；GeoManip 2025 https://arxiv.org/abs/2501.09783 。

退化与死锁：Fliege 与 Svaiter 2000 https://ideas.repec.org/a/spr/mathme/v51y2000i3p479-494.html ；Désidéri 2012；Hare 等 2020 https://arxiv.org/pdf/2004.03507 ；Tan 与 Dimarogonas 2022 https://arxiv.org/abs/2209.02284 ；Dai 等 2024 https://arxiv.org/abs/2406.18914 ；Cohen 等 2025 https://arxiv.org/abs/2509.04220 ；Molnar 与 Ames 2023 https://arxiv.org/abs/2309.06647 ；Mousavi 等 2026 https://arxiv.org/html/2601.12885v1 ；Sah 与 Keshavan 2026 https://arxiv.org/abs/2609.14935 ；Xiao 与 Belta 2022 https://arxiv.org/abs/2011.08248 ；Breeden 与 Panagou 2023 https://arxiv.org/abs/2210.01354 ；Grover 等 2020 https://arxiv.org/pdf/1911.09146 ，2022 https://arxiv.org/abs/2206.01781 ；Notomista 与 Saveriano 2021 https://arxiv.org/abs/2106.06330 ；Liu 等 2023 https://arxiv.org/abs/2301.01906 ；Koren 与 Borenstein 1991；Park 等 1999 IROS；van den Berg 等 2011 ORCA https://gamma.cs.unc.edu/ORCA/publications/ORCA.pdf ；Morton 等 2026 ElastiQP https://arxiv.org/abs/2609.19080 ；Cui 等 2026 https://arxiv.org/pdf/2609.24632 ；可行空间监测 2023 https://arxiv.org/abs/2312.07803 ；Wendel 1962；Cover 1965 https://isl.stanford.edu/~cover/papers/paper6.pdf 。

学习式冗余解算：Mo 等 2026 https://doi.org/10.3390/act15070408 ；Kumar 等 2021 https://arxiv.org/abs/2011.06332 ；Yoon 等 2023 https://arxiv.org/abs/2602.03418 ；Chan 与 Dubey 1995；Marey 与 Chaumette 2010 https://www.irisa.fr/lagadic/publi/publi/Marey10b-eng.html ；Mansard 等 2009 https://hal-lirmm.ccsd.cnrs.fr/lirmm-00798676 ；Jarquín 等 2013；Dietrich 等 2012 https://elib.dlr.de/75770 ；Haviland 与 Corke 2021 https://arxiv.org/abs/2010.08686 ；Rabiee 与 Hoagg 2023 https://arxiv.org/abs/2304.00693 ；Hauser 与 Emmons 2018 https://motion.cs.illinois.edu/redundancyresolution ；Zhong 等 2024 https://arxiv.org/abs/2405.13770 。

应用与形式语言：Stampede 2019 https://peopleandrobots.wisc.edu/publications/stampede-a-discrete-optimization-method-for-solving-pathwise-inverse-kinematics/ ；IKLink 2024 https://arxiv.org/abs/2402.16154 ；Wang 与 Gleicher 2025 https://arxiv.org/abs/2502.03676 ；CppFlow 2024 https://arxiv.org/abs/2309.09102 ；Yin 等 2024 https://arxiv.org/abs/2411.17034 https://arxiv.org/abs/2411.17052 ；Shen 等 2026 https://arxiv.org/abs/2606.29766 ；RangedIK 2023 https://arxiv.org/abs/2302.13935 ；TORM 2022 https://sglab.kaist.ac.kr/TORM-auro/ ；Berenson 等 2011 TSR；Kingston 等 2019 https://kavrakilab.org/publications/kingston2019exploring-implicit-spaces-for-constrained.html ；Englert 等 2021 https://roboticsproceedings.org/rss17/p039.html ；Toussaint 等 2022 https://arxiv.org/abs/2203.05390 ；Stelter 等 2026 https://arxiv.org/abs/2605.12053 ；Yuan 等 2026 https://arxiv.org/abs/2606.03390 。
