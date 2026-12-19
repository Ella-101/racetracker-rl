# 选题一：二维赛道赛车 — 项目背景与总体设计

| 项目 | 内容 |
|---|---|
| 课程 | 强化学习（原理与实践）期末综合实践 |
| 选题 | 选题一：二维赛道赛车 |
| 团队 | 张天成（组长）、徐文杰、魏一凡、李磊 |
| 文档版本 | v1.0（2026-12-19） |
| 当前阶段 | M0：需求与接口冻结、项目脚手架搭建 |
| 关联文档 | `Roadmap.md`（路线图与任务分配）、`AGENTS.md`（开发与协作规范） |

## 1. 任务背景与问题定义

本项目来自《强化学习课程综合实践选题——期末实践考核任务书》选题一。任务是控制一辆赛车在二维赛道上行驶，要求尽快到达终点、全程不偏离赛道、不撞墙。与基础验证性实验不同，本项目要求完成从任务定义、环境与奖励建模、算法选型、训练调试、对比实验到结果分析的完整闭环，并且重点考核**奖励设计与状态表征的论证**，而不仅是调用现成算法。

任务书给出两套环境方案：

- **方案 A（推荐，本项目主线）**：自建简化赛道，用 Pygame / matplotlib 绘制带弯道的折线或封闭赛道；智能体通过射线传感器探测边界距离，结合速度、朝向、距终点距离组成低维状态向量。
- **方案 B（进阶挑战，本项目 P2）**：使用 Gymnasium 的 `CarRacing-v2`，输入为 RGB 像素，需要 CNN 提取特征，动作连续或离散 5 动作，算力开销较大。

**项目决策**：以方案 A 作为核心验收路径；方案 B 仅在核心指标达成、算力与时间允许时启动，不阻塞验收。这样可以把主要精力投入任务书最看重的奖励函数、势能塑形消融、状态表征与表格 QL 对照实验。

## 2. 范围与验收标准

### 2.1 核心验收指标

- 自建赛道方案：最终 DQN 策略在标准评测集上**到达终点成功率 ≥ 80%**。评测使用 ≥100 个回合、3 个随机种子，报告均值与波动。
- 交付物：可运行环境代码、训练脚本、学习曲线（含奖励塑形消融对比）、实验报告。
- 对照实验：至少完成 DQN 与表格 QL 对比、有/无势能塑形消融、课程学习与直接训练对比。
- 工程要求：固定随机种子、记录依赖版本、保存训练日志与配置，保证结果可追溯、可复现。

### 2.2 进阶目标（可裁剪）

- P1：连续动作 PPO，对比离散 DQN 与连续控制的平滑性。
- P2：CarRacing 适配与 CNN + PPO/DQN 训练；若开展，目标平均回合奖励 ≥ 80。
- 选做：射线数量消融、Double DQN、学习率敏感性、仅稀疏奖励对照。

### 2.3 报告必须回答的问题

1. **为什么选择该状态表征？** 需要从样本效率、信息完整性、归一化与几何意义角度论证低维射线特征相对于像素输入的优势，并可用射线数量消融辅助说明。
2. **塑形项如何保证不改变最优策略？** 需要给出势能塑形的公式、望远镜求和证明，以及终止状态与超时截断的处理方式。
3. **消融实验说明了什么？** 需要用成功率曲线、达到 80% 所需回合数、稳定性等数据说明塑形与课程学习的收益与边界。

## 3. 技术路线

- 框架：Gymnasium 自定义环境 + PyTorch。
- 算法主线：DQN（经验回放、目标网络、ε-greedy 探索、Huber 损失，可选 Double DQN）。
- 对照基线：表格 Q-learning + 状态离散化；随机策略基线。
- 奖励设计：存活奖励、前进奖励、终点/撞墙奖励，加上可开关的 Potential-based Shaping。
- 训练技巧：观测归一化、固定种子、定期评估、按评估成功率保存 checkpoint。
- 课程学习：直道 → 缓弯 → S 弯 → 急弯，按评估成功率晋级。
- 进阶：连续动作 PPO（GAE、clipped surrogate、熵正则）；CarRacing 适配（P2）。

## 4. MDP 建模

### 4.1 赛道与车辆模型

- **赛道**：主线使用开放折线赛道（起点到终点），中心线由控制点生成 Catmull-Rom 样条并等弧长重采样；左右边界为中心线法向偏移 `±width/2`，以折线段表示，便于射线求交。
- **难度等级**：`straight`（直道）、`easy`（缓弯）、`medium`（S 弯）、`hard`（急弯/组合弯）。课程学习按此顺序推进。
- **车辆**：运动学自行车模型，状态为 `(x, y, psi, v)`；动作为转向 `steer ∈ [-1, 1]` 与纵向指令 `longitudinal ∈ [-1, 1]`（正为油门、负为刹车）。速度限制在 `[0, v_max]`，转向随速度生效。
- **碰撞**：车辆视为半径 `car_radius` 的圆，中心到中心线的横向距离超过 `width/2 - car_radius` 判定撞墙。
- **终点**：沿中心线到终点的剩余距离小于阈值，或车辆越过终点线。
- **超时**：每个回合最多 `max_steps`（建议 1000 步），超时记为 `truncated`，不是任务失败终止。

### 4.2 状态空间

默认 12 维连续向量，全部归一化到 `[-1, 1]` 或 `[0, 1]`，类型为 `float32`：

| 分量 | 维度 | 说明与归一化 |
|---|---|---|
| 射线距离 | 7 | 相对车头角度 `[-90°, -60°, -30°, 0°, 30°, 60°, 90°]`，距离除以最大量程 |
| 速度 | 1 | `v / v_max` |
| 航向误差 sin | 1 | 车头与最近中心线切向夹角的正弦 |
| 航向误差 cos | 1 | 同上，余弦；sin/cos 成对使用避免角度跳变 |
| 距终点距离 | 1 | 沿中心线剩余距离 `d / L`，`L` 为赛道总长 |
| 横向偏移 | 1 | 带符号横向距离除以半宽 |

射线数量可通过配置调整（5/7/11 等），默认 7 条；总维度为 `n_rays + 5`。航向误差相对赛道切向而不是绝对坐标轴，使状态具有平移/旋转不变性，降低学习难度。

### 4.3 动作空间

主线离散 5 动作，`Discrete(5)`：

| 动作编号 | 含义 | 转向 `steer` | 纵向指令 `longitudinal` |
|---|---|---|---|
| 0 | 左转 | -1.0 | 0.4 |
| 1 | 直行 | 0.0 | 0.4 |
| 2 | 右转 | +1.0 | 0.4 |
| 3 | 加速 | 0.0 | 1.0 |
| 4 | 刹车 | 0.0 | -0.6 |

连续模式使用 `Box(-1, 1, shape=(2,), dtype=float32)`，两个分量分别为转向与纵向指令，供 PPO 进阶使用。环境内部统一使用连续控制量，离散动作只是其映射，避免两套物理逻辑。

### 4.4 终止与截断

- `terminated=True`：撞墙、出界、到达终点。
- `truncated=True`：达到 `max_steps` 超时。
- 训练目标必须区分两者：`terminated` 不 bootstrap，`truncated` 仍按非终止状态 bootstrap。这一点与势能塑形处理直接相关。

### 4.5 奖励函数

基础奖励分量：

- **存活奖励**：`+0.1`/步（撞墙终止的当步不计），防止原地不动刷时间。
- **前进奖励**：`0.5 · (v / v_max) · cos(航向误差)`，鼓励朝赛道前进方向行驶。
- **终点奖励**：`+100`。
- **撞墙/出界惩罚**：`-10` 并终止。
- **超时**：不额外给终止奖励，按截断处理。

势能塑形（可开关）：

```text
Phi(s) = -d(s) / L
r_shape(s, a, s') = beta * (gamma * Phi(s') - Phi(s))
r = r_alive + r_forward + r_terminal + r_shape
```

其中 `d(s)` 为沿中心线到终点的剩余距离，`L` 为赛道总长，`beta ∈ {0, 1}` 为塑形开关。`Phi(s) = 0` 只用于真正的终止状态（到达终点或撞墙）；超时属于 `truncated`，保留 `Phi(s')` 的真实值并在 TD 目标中 bootstrap，**不能把超时当作终止状态并把势能置零**，否则会在超时瞬间产生正势能跳变，诱导智能体故意拖延时间。

各分量量级已做归一化：非终止步的密集奖励约在 `[-0.5, 0.6]` 量级，塑形项为小量，终点/撞墙奖励占主导但不过分稀疏。`info["reward_components"]` 记录各分量，便于调试与报告绘图。

### 4.6 势能塑形不改变最优策略的证明要点

对任意轨迹 `s_0, s_1, ..., s_T`（`s_T` 为真正终止状态且 `Phi(s_T)=0`）：

```text
sum_{t=0}^{T-1} gamma^t * (gamma * Phi(s_{t+1}) - Phi(s_t))
= gamma^T * Phi(s_T) - Phi(s_0)
= -Phi(s_0)
```

该总和只取决于初始状态，与策略无关，因此不改变最优策略。等价地，对任意策略 `pi` 有：

```text
Q'_pi(s, a) = Q_pi(s, a) - Phi(s)
```

所有动作的 Q 值减去同一个与动作无关的 `Phi(s)`，`argmax` 不变。对于 `truncated` 的超时状态，学习者继续 bootstrap，上述 Q 值平移关系在 TD 更新中仍然成立。项目会用玩具 MDP 单测验证：同一 MDP 在有/无塑形下的最优动作一致，且轨迹塑形回报之和等于 `-Phi(s_0)`。

### 4.7 状态表征论证

- 射线传感器是自我中心视角，直接给出“前方/左右边界还有多远”，类似赛车手的眼睛；7 条射线覆盖正前、侧前与侧方，足以判断弯道走向与车身边界距离。
- 速度、航向误差、距终点距离与横向偏移补充了任务进度和姿态信息；缺少其中任一维度都会使部分状态不可区分。
- 航向误差使用 sin/cos 成对表示，避免 `±pi` 附近的不连续；距离、速度全部归一化，避免量纲差异导致网络输入尺度失衡。
- 与像素输入相比，12 维特征样本效率高、CPU 可训练，适合课程项目规模；CarRacing 像素方案作为进阶对照，用来说明“状态表征决定学习难度”。

## 5. 系统架构与接口契约

### 5.1 目标目录结构

```text
racetrack_rl/
  envs/    track.py  car.py  sensors.py  race_env.py  rewards.py  wrappers.py  carracing_adapter.py
  agents/  dqn.py  replay_buffer.py  tabular_q.py  ppo.py
  models/  mlp_q.py  actor_critic.py  cnn_q.py
  utils/   seed.py  config.py  logger.py  metrics.py  plotting.py
  curriculum.py
  scripts/ train.py  train_tabular.py  train_ppo.py  evaluate.py  ablate.py
           baseline_random.py  check_env.py  plot_results.py
  configs/ tests/ docs/ results/ report/
```

### 5.2 核心接口

```python
class RaceEnv(gym.Env):
    def __init__(self, track, reward_fn, action_mode="discrete5", render_mode=None): ...
    def reset(self, seed=None, options=None): ...          # options 可传 {"track_id": ...}
    def step(self, action): ...                             # -> obs, reward, terminated, truncated, info
    def render(self): ...
    def close(self): ...

class RewardFunction:
    def reset(self, track): ...
    def compute(self, obs, action, next_obs, terminated, truncated, info): ...  # -> (reward, components)

class Agent(Protocol):
    def act(self, obs, explore=True): ...
    def observe(self, transition): ...
    def update(self): ...
    def save(self, path): ...
    def load(self, path): ...

class CurriculumManager:
    def select(self, episode, eval_stats): ...              # -> track_id
    def update(self, eval_stats): ...
```

接口约束：

- 环境不导入任何智能体或训练代码；奖励函数通过构造参数注入，环境本身只负责动力学、观测、终止与信息汇总。
- 智能体不依赖具体环境类，只依赖观测/动作维度与 Gymnasium 五元组；DQN/PPO 可先在 CartPole/Pendulum 上冒烟测试。
- 课程学习通过 `reset(options={"track_id": ...})` 切换赛道，不修改环境内部逻辑。
- 所有接口签名以 `docs/interfaces.md` 为唯一事实源；修改接口必须走 PR 并获得受影响模块 owner 批准。

## 6. 实验设计概览

| 编号 | 实验 | 关键设置 | 负责人 | 主要指标 |
|---|---|---|---|---|
| E0 | 随机策略基线 | 100 回合，固定种子 | 张天成 | 成功率、撞墙步数、平均回报 |
| E1 | 表格 QL 对照 | 3 射线×4 桶 + 速度 4 + 航向 5 + 距离 5 = 6400 状态；统计 7 射线×5 桶约 781 万状态的不可行性 | 李磊 | 成功率、状态表规模、收敛速度 |
| E2 | DQN 无塑形 | 基础密集奖励，`beta=0`，3 种子 | 魏一凡 | 成功率曲线、达到 80% 所需回合数 |
| E3 | DQN 有塑形 | 与 E2 同超参，`beta=1`，3 种子 | 魏一凡/徐文杰 | 同上，比较样本效率与稳定性 |
| E4 | 课程学习 | 直道→缓弯→S 弯→急弯，按评估成功率晋级；对照直接训练急弯 | 李磊 | 急弯成功率、各阶段耗时 |
| E5 | 表征/超参消融（选做） | 射线数 5/7/11、Double DQN、学习率 | 魏一凡 | 样本效率、最终成功率 |
| E6 | 连续动作 PPO（P1） | GAE、clip、熵正则 | 李磊 | 成功率、转向平滑度、样本效率 |
| E7 | CarRacing（P2） | 适配 `CarRacing-v2/v3`，CNN + PPO/DQN，观测 resize 到 84×84 | 李磊 | 平均回合回报（目标 ≥80，若开展） |

**DQN 起始超参**：学习率 `3e-4`、`gamma=0.99`、batch 64、回放容量 100k、目标网络每 1000 步同步、`epsilon 1.0→0.05`（前 20k 步线性衰减）、warmup 1000 步、MLP 2×128/256、Huber 损失；每个种子建议训练 200k–300k 步。

**评测协议**：每个实验 3 个种子；训练中每 10k 步在固定 20 回合上评估，最终在标准赛道 100 回合与预留未见过弯道 100 回合上评估。比较不同塑形配置时，统一使用“关闭塑形的固定评测奖励”和成功率，避免直接比较被塑形项放大的训练回报。报告成功率（可附 Wilson 置信区间）、达到 80% 所需回合数、撞墙率、平均完成时间、横向偏差。

## 7. 环境与依赖基线

### 7.1 依赖清单

| 依赖 | 用途/归属 | 必需性 | 缺失时的安装决策 |
|---|---|---|---|
| Python 3.11 | 运行环境 | 必需 | 3.10–3.12 可接受；若 `deepl` 超出范围，新建 `racetrack` Python 3.11 环境 |
| `numpy` | 几何、射线、回放缓冲 | 必需 | `python -m pip install "numpy>=1.26,<2"`；若 deepl 已有 2.x，先做兼容测试，冲突则隔离环境 |
| `gymnasium` | Env API、spaces、check_env | 必需 | 建议统一 `0.29.1` 对齐任务书 `CarRacing-v2`；若 deepl 已装 1.x，不降级，适配器改用 `CarRacing-v3` 并全队统一 |
| `torch` | DQN/PPO 网络 | 必需 | 已有 ≥2.2 直接复用；缺失装 CPU wheel；仅当 `nvidia-smi` 确认 GPU 且 CUDA 匹配才装 CUDA 版 |
| `pygame` | 赛道渲染、演示 | 必需 | `pip install "pygame>=2.5"`；服务器设置 `SDL_VIDEODRIVER=dummy`，训练默认 `render_mode=None` |
| `matplotlib` | 学习曲线、赛道静态图 | 必需 | `pip install "matplotlib>=3.8"`，使用 Agg 后端 |
| `PyYAML` | YAML 配置 | 必需 | `pip install "PyYAML>=6.0"` |
| `tqdm` | 训练进度显示 | 必需（辅助） | `pip install "tqdm>=4.66"` |
| `pytest` | 单元测试、CI | 必需（开发） | `pip install "pytest>=8.0"` |
| `gymnasium[box2d]` / `box2d-py` | 方案 B CarRacing | 条件必需 | 核心达标后再装；`pip install "gymnasium[box2d]"`；无预编译 wheel 时先 `conda install -c conda-forge swig` 重试；仍失败则放弃方案 B |
| `Pillow` | CarRacing 图像 resize | 条件必需 | 通常随 matplotlib 安装；缺失再装 `Pillow>=10` |
| 可选：`stable-baselines3`、`pandas`、`tensorboard`、`imageio[ffmpeg]`、`jupyterlab`、`ruff`、`scipy` | 参考基线、分析、录制、lint、样条 | 可选 | 默认不装；按需安装，不阻塞验收 |

**统计**：核心直接依赖 7 个（numpy、gymnasium、torch、pygame、matplotlib、PyYAML、tqdm）+ 开发测试 1 个（pytest）= 8 个直接必需；方案 B 条件依赖 2 个（box2d-py、Pillow）；可选 7 个。系统工具：conda、git、tmux（服务器长训练）、可选 `gh`，仅 box2d 源码构建时需要 SWIG。

### 7.2 环境原则

- 李磊的开发平台为 home-srv 服务器，使用 conda 的 `deepl` 虚拟环境；本地通过已保存的 SSH 密钥对登录。
- 先只读探测 `python -V`、`python -m pip list` 和逐包 import；缺失 → 用 `python -m pip install` 补装到 deepl；已有且满足约束 → 不重装；需要降级或冲突 → 不修改共享 deepl，改用 `conda create -n racetrack --clone deepl` 或新建 Python 3.11 环境。
- 低维 MLP 的 DQN 用 CPU 足够，不必为方案 A 强装 CUDA 版 torch。
- 安装完成后运行 `pytest`，把直接依赖精确版本写入 `requirements.txt`，由 CI 干净环境生成锁文件并经 PR 提交。

### 7.3 方案 B 适配注意

- 任务书写 CarRacing 观测为 84×84×3，但 Gymnasium CarRacing 实际常为 96×96×3；适配器必须以运行时 `observation_space.shape` 为准，再 resize 到 84×84。
- Gymnasium 1.x 中该环境 ID 已升级为 `CarRacing-v3`（`CarRacing-v2` 可能不存在），适配器需自动探测可用 ID。
- 方案 B 仅由李磊在 home-srv 上推进；box2d 安装失败或算力不足时直接裁剪，不影响核心验收。

## 8. 团队分工与协作原则

| 成员 | 负责模块 | 优先级 |
|---|---|---|
| 张天成（组长） | 环境核心：`track.py`、`car.py`、`sensors.py`、`race_env.py`、随机基线、环境设计文档 | P0 |
| 徐文杰 | 奖励与评测：`rewards.py`、`wrappers.py`、配置/日志/指标/绘图、评测与消融脚本、环境自检 | P0 |
| 魏一凡 | DQN 主线：`dqn.py`、`replay_buffer.py`、`mlp_q.py`、`seed.py`、`train.py`、DQN 设计文档 | P0 |
| 李磊 | 对照与进阶：表格 QL、课程学习、PPO 连续动作（P1）、CarRacing 适配（P2）、home-srv 长训练 | P0（QL/课程）+ P1/P2 |

详细任务分解、里程碑与周计划见 `Roadmap.md`；Git 协作、编码规范、测试与依赖规则见 `AGENTS.md`。

核心协作原则：

1. **接口先行**：M0 冻结 `docs/interfaces.md`，各模块通过协议和依赖注入解耦，禁止跨模块直接 import 具体实现。
2. **每人独立可开发**：张天成第一天提供 `StraightTrack` 夹具，徐文杰提供常量奖励桩，魏一凡/李磊可先在 CartPole/玩具 MDP 上开发，随后逐步替换真实环境。
3. **所有代码变更走 PR**：成员第一笔代码提交即走 PR #1，此后禁止直接 push `main`；CODEOWNERS 映射模块 owner。
4. **实验可复现**：配置与种子入库，汇总结果与图入库，`runs/` 与 checkpoint 不入库；checkpoint 放 GitHub Release。

## 9. 风险与裁剪原则

| 风险 | 应对 |
|---|---|
| 环境步速不足 | 射线求交向量化、中心线最近点局部搜索、性能剖析；必要时减少射线数 |
| DQN 不收敛 | 先检查环境终止与奖励，再降学习率、启用 Double DQN、增加训练步数或课程学习 |
| 塑形实现偏差 | 玩具 MDP 单测验证望远镜求和与 Q 值平移；重点检查终止与 timeout 处理 |
| 表格 QL 状态爆炸 | 使用 3 射线×4 桶的可控配置；用 7 射线×5 桶的状态数统计说明维度灾难 |
| box2d 安装失败 / 算力不足 | 裁剪 P2，不影响核心验收 |
| 服务器或网络故障 | 代码以 GitHub 为准，李磊可在本地克隆继续；训练结果定期推送 |
| 进度风险 | P0 优先，P1/P2 可裁剪；每周固定短会同步看板与阻塞项 |

## 10. 报告结构建议

1. 问题分析与方案设计（张天成）
2. 环境与 MDP 建模：赛道、车辆、射线、状态/动作/终止（张天成）
3. 奖励设计与势能塑形：公式、证明、timeout 处理（徐文杰）
4. DQN 实现与训练：网络、回放、目标网络、超参（魏一凡）
5. 对照与进阶：表格 QL、课程学习、PPO/CarRacing（李磊）
6. 实验结果的统一分析：曲线、消融结论、失败案例分析（全员讨论，张天成统稿）
7. 总结与心得（全员）

所有图表必须由 `scripts/plot_results.py` 从 `results/` 下的汇总 CSV 生成，保证报告数据与代码一致。
