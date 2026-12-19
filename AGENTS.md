# AGENTS.md — 开发与协作规范

本文件面向在本仓库工作的所有开发者与 AI 编码代理。开始任何任务前，先阅读 `Background.md` 与 `Roadmap.md`，再按本文件执行。

## 0. 当前状态与阅读顺序

- 当前仓库处于 **M0 文档阶段**：根目录仅有 `Background.md`、`Roadmap.md`、`AGENTS.md`。`racetrack_rl/`、`scripts/`、`tests/`、`configs/`、`docs/` 等目录将在 PR #1 中创建。
- 阅读顺序：`Background.md`（为什么这样设计）→ `Roadmap.md`（现在做什么、谁负责）→ `AGENTS.md`（怎么做、哪些不能做）→ `docs/interfaces.md`（接口唯一事实源，脚手架建立后生效）。
- 若文档冲突：接口以 `docs/interfaces.md` 为准，范围与验收以 `Background.md` 为准，排期以 `Roadmap.md` 为准，工程规则以本文件为准；发现冲突先在 Issue 中提出，不要自行猜测。

## 1. 项目概要

- 课程：强化学习期末综合实践，选题一“二维赛道赛车”。
- 主线：方案 A 自建二维赛道 + 低维射线观测 + DQN；对照：表格 QL；重点：奖励设计与势能塑形消融、课程学习。
- 验收：DQN 在标准评测集到达终点成功率 ≥ 80%（≥100 回合、3 个种子）；报告回答状态表征、塑形不变性、消融结论三问。
- 进阶：P1 连续动作 PPO；P2 CarRacing 适配与 CNN。P1/P2 不得阻塞 P0。

## 2. 模块所有权

| 成员 | 负责路径 | 说明 |
|---|---|---|
| 张天成（组长） | `racetrack_rl/envs/track.py`、`car.py`、`sensors.py`、`race_env.py`；`scripts/baseline_random.py`；`docs/env_design.md` | 环境核心与随机基线 |
| 徐文杰 | `racetrack_rl/envs/rewards.py`、`wrappers.py`；`racetrack_rl/utils/config.py`、`logger.py`、`metrics.py`、`plotting.py`；`scripts/evaluate.py`、`ablate.py`、`check_env.py`、`plot_results.py`；`docs/reward_design.md` | 奖励、评测、日志与绘图 |
| 魏一凡 | `racetrack_rl/agents/dqn.py`、`replay_buffer.py`；`racetrack_rl/models/mlp_q.py`；`racetrack_rl/utils/seed.py`；`scripts/train.py`；`docs/dqn_design.md` | DQN 主线与训练入口 |
| 李磊 | `racetrack_rl/agents/tabular_q.py`、`ppo.py`；`racetrack_rl/models/actor_critic.py`、`cnn_q.py`；`racetrack_rl/curriculum.py`；`racetrack_rl/envs/carracing_adapter.py`；`scripts/train_tabular.py`、`train_ppo.py`、`train_carracing.py`；`docs/advanced.md` | 表格 QL、课程学习、PPO、CarRacing |

规则：

- 只修改自己负责的模块；需要改他人模块时，先开 Issue 说明原因并 @ owner，由 owner 实施或明确授权后再改。
- `docs/interfaces.md`、`README.md`、`.github/`、`requirements*.txt` 为公共文件，修改需在 PR 中说明并请求对应 owner 评审。
- 子包 `__init__.py` 保持最小化，不做隐式导出，减少合并冲突。
- `configs/` 按模块分目录；实验负责人只新增自己的配置文件，不覆盖公共默认配置。

## 3. 环境与依赖

### 3.1 运行环境

- Python 3.11（3.10–3.12 可接受），推荐使用 conda 虚拟环境。
- 李磊的开发平台为 home-srv 服务器，使用 conda 的 `deepl` 环境；本地通过已保存的 SSH 密钥对登录。其他成员使用各自本地环境，但依赖版本以仓库锁定文件为准。
- 核心直接依赖 8 个：`numpy`、`gymnasium`、`torch`、`pygame`、`matplotlib`、`PyYAML`、`tqdm`、`pytest`。
- 条件依赖（仅方案 B）：`gymnasium[box2d]` / `box2d-py`、`Pillow`（通常随 matplotlib 安装）。
- 可选依赖：`stable-baselines3`、`pandas`、`tensorboard`、`imageio[ffmpeg]`、`jupyterlab`、`ruff`、`scipy`；默认不安装，按需引入。

### 3.2 安装决策

1. 先只读探测：`python -V`、`python -m pip list`、运行 `python scripts/check_env.py`（脚手架建立后）。
2. 缺失且属于核心依赖 → 在 `deepl` 中用 `python -m pip install` 补装；**不要使用裸 `pip`**。
3. 已存在且满足约束 → 复用，不重装；需要降级或版本冲突 → 不修改共享 `deepl`，改用 `conda create -n racetrack --clone deepl` 或新建 Python 3.11 环境。
4. `torch` 默认 CPU 版即可；仅当 `nvidia-smi` 确认 GPU 且 CUDA 版本匹配才安装 CUDA 版。
5. 方案 B 依赖只在核心达标后安装；box2d 无预编译 wheel 时先 `conda install -c conda-forge swig` 重试，仍失败则放弃 P2。
6. 新增依赖必须更新 `requirements.txt` 并在 PR 说明理由；禁止未经评审引入重型依赖或改变锁定版本。

### 3.3 标准命令（脚手架合并后生效）

```bash
# 李磊在 home-srv 上
conda activate deepl

# 测试
python -m pytest -q
python -m pytest -q -m "not slow"
SDL_VIDEODRIVER=dummy SDL_AUDIODRIVER=dummy MPLBACKEND=Agg python -m pytest -q

# 环境自检
python scripts/check_env.py

# 训练与评估示例（配置文件名以实际 configs/ 为准）
python scripts/train.py --config configs/dqn_shaping.yaml --seed 0
python scripts/evaluate.py --checkpoint checkpoints/best.pt --episodes 100
```

训练默认 `render_mode=None`；服务器无显示环境时必须设置 `SDL_VIDEODRIVER=dummy`、`SDL_AUDIODRIVER=dummy`、`MPLBACKEND=Agg`。

## 4. 接口契约（不得擅自破坏）

完整签名以 `docs/interfaces.md` 为准，以下为关键不变量：

```python
# 环境
RaceEnv(track, reward_fn, action_mode="discrete5", render_mode=None)
reset(seed=None, options=None) -> (obs, info)   # options 可含 {"track_id": ...}
step(action) -> (obs, reward, terminated, truncated, info)

# 奖励（通过构造参数注入环境）
RewardFunction.reset(track)
RewardFunction.compute(obs, action, next_obs, terminated, truncated, info) -> (reward, components)

# 智能体
Agent.act(obs, explore=True)
Agent.observe(transition)
Agent.update()
Agent.save(path) / Agent.load(path)

# 课程
CurriculumManager.select(episode, eval_stats) -> track_id
```

- 默认观测 12 维：7 条射线 + 速度 + 航向误差 sin/cos + 距终点距离 + 横向偏移，全部归一化，`float32`。
- 离散动作 `Discrete(5)`：左转、直行、右转、加速、刹车；连续动作 `Box(-1,1,(2,))` 表示 `(steer, longitudinal)`。
- 环境不导入任何智能体/训练代码；智能体不依赖具体环境类，只依赖观测/动作维度。
- `terminated`（撞墙/出界/到达终点）与 `truncated`（超时）必须严格区分；`truncated` 在 TD 目标中继续 bootstrap。
- 奖励：`r = 0.1(存活) + 0.5·(v/v_max)·cos(航向误差) + 终点 +100 / 撞墙 -10 + beta·(gamma·Phi(s') - Phi(s))`，`Phi(s) = -d(s)/L`。
- **`Phi(s)=0` 只用于真正的终止状态**；超时截断保留 `Phi(s')` 真实值并 bootstrap。严禁把超时当作终止并把势能置零，否则会产生正势能跳变奖励、诱导拖延。
- `info["reward_components"]` 必须包含各奖励分量，供调试、日志与报告使用。
- 修改接口必须单独开 PR，更新 `docs/interfaces.md`，并获得所有受影响模块 owner 批准。

## 5. 编码规范

- Python 3.11，4 空格缩进；使用类型标注、`dataclass`、`pathlib.Path`；避免硬编码绝对路径与魔法数字，超参放 `configs/`。
- 数组统一 `numpy`，观测与网络输入使用 `float32`；跨模块传递前检查 shape 与范围。
- 随机性统一通过 `utils/seed.py`（或等价工具）设置 Python、NumPy、PyTorch 种子；不要在业务代码中散落 `random.seed()`。
- Pygame 只在渲染路径导入或延迟导入；训练路径不得依赖显示设备。
- 绘图前设置 `matplotlib.use("Agg")`；图保存到 `results/` 对应实验目录，不在交互窗口阻塞。
- 指标通过 `utils/logger.py` 写入 CSV/JSONL，不依赖 `print` 作为唯一记录。
- 配置使用 YAML，加载后做 schema 校验与默认值合并；实验配置必须包含 `seed`、`reward`、`env`、`agent` 四段。
- 注释解释“为什么”，不重复代码字面；公开函数写简洁 docstring。
- 不引入未在 `requirements.txt` 声明的依赖；不提交密钥、token、私钥、个人绝对路径、`runs/`、checkpoint、大文件。

## 6. 测试要求

- 每个功能或修复必须附带或更新单测；测试放在 `tests/test_<module>.py`。
- 环境：几何/射线/碰撞单测；`gymnasium.utils.env_checker.check_env`；固定种子复现；无显示环境运行。
- 奖励：各分量数值单测；玩具 MDP 上验证有/无塑形最优动作一致、轨迹塑形回报和等于 `-Phi(s_0)`；验证 timeout 不会产生势能跳变奖励。
- 算法：回放缓冲环绕/采样、目标值计算、保存加载一致性、种子确定性；DQN/PPO 冒烟测试不要依赖“必须学会”的脆弱断言。
- 课程：阶段转移确定性、晋级规则边界、配置校验。
- 方案 B 测试使用 `pytest.importorskip("Box2D")`，缺失时自动 skip。
- 标记：耗时训练测试标 `@pytest.mark.slow`，CI 默认运行 `-m "not slow"`；CI 单测总时长控制在 2 分钟内。
- 不允许通过删除、放宽或跳过测试来“修复”失败；失败必须定位根因。

## 7. Git 与 PR 工作流（硬性规则）

1. **禁止直接 push `main`**；所有代码、配置、文档变更必须通过 PR。仓库初始化由 GitHub 生成 README，成员第一笔提交即走 PR #1。
2. 分支命名：`feat/<module>-<desc>`、`fix/<module>-<desc>`、`test/<module>-<desc>`、`exp/<name>`、`docs/<desc>`；短生命周期，合并后删除。
3. 提交信息使用 Conventional Commits：`feat(env): ...`、`fix(reward): ...`、`test(dqn): ...`、`exp(shaping): ...`、`docs: ...`。
4. 开始工作前：`git switch main && git pull --ff-only`，再切新分支；推送前 rebase 最新 `main`，不要 merge `main` 进特性分支。
5. PR 必须：关联 Issue（`Closes #N`）、填写模板、说明接口影响、给出测试命令与结果、通过 CI、至少 1 位非作者批准；作者不得自批。接口变更需所有受影响 owner 批准。
6. PR 尽量 ≤400 行；大任务拆多个小 PR；不要在同一 PR 混入无关重构或格式化。
7. 合并方式仅 Squash Merge；合并后自动删除分支；禁止对 `main` force push、禁止改写已推送的共享历史。
8. 评审响应 24 小时内；阻塞问题在 Issue 标记 `blocked` 并在站会同步。
9. 李磊在 home-srv 上为 GitHub 单独生成 SSH 密钥并添加到本人账号（或仓库 write deploy key），不复制本地私钥、不提交密钥；长训练放 `tmux`，结果通过 PR 回传。

## 8. 实验与可复现规范

- 每个正式实验固定 3 个种子（0、1、2），配置写入 `configs/`，汇总结果写入 `results/<experiment>/`。
- 每个实验目录至少包含：`config.yaml`、`summary.csv`、`curve.png`、`eval.json`。
- 原始 `runs/`、TensorBoard 事件、checkpoint 不入库；最终权重上传 GitHub Release。
- 比较不同奖励塑形配置时，统一使用“关闭塑形的固定评测奖励”和成功率，不直接比较训练回报；评测协议见 `Background.md`。
- 图表必须由 `scripts/plot_results.py` 从 `results/` 的 CSV 生成，保证报告数字与数据一致。
- 训练日志记录：episode、step、return、success、epsilon、loss、eval_success_rate、track_id、seed；DQN 额外记录 Q 均值与目标网络同步次数。
- 任何“调参提升”必须说明改了哪个变量、对照配置是什么、跑了几个种子；一次只调一个变量。

## 9. 已知坑与处理

| 问题 | 处理 |
|---|---|
| 势能塑形在 timeout 处产生正跳变 | timeout 按 `truncated` 处理，保留 `Phi(s')` 并 bootstrap；仅真正终止状态令 `Phi=0` |
| CarRacing 观测尺寸与任务书不一致 | 任务书写 84×84×3，Gymnasium 实际常为 96×96×3；以运行时 `observation_space.shape` 为准再 resize |
| CarRacing 环境 ID 不存在 | Gymnasium 1.x 使用 `CarRacing-v3`；适配器自动探测 v2/v3，不要硬编码 |
| box2d 安装失败 | 先装 conda-forge `swig` 重试；仍失败则跳过 P2，不阻塞验收 |
| 服务器无显示设备 | 设置 `SDL_VIDEODRIVER=dummy`、`SDL_AUDIODRIVER=dummy`、`MPLBACKEND=Agg`；训练 `render_mode=None` |
| 表格 QL 状态爆炸 | 主线固定 3 射线×4 桶等可控配置；用 7 射线×5 桶的状态数统计说明维度灾难 |
| deepl 中版本冲突 | 不降级共享环境；克隆或新建 `racetrack` 环境，并记录决策 |
| 训练不收敛 | 先查环境终止/奖励与观测范围，再调学习率、Double DQN、训练步数、课程；不要盲目加大网络 |
| 策略贴墙绕圈 | 检查存活奖励是否过高、撞墙惩罚是否被稀释、塑形 timeout 是否正确 |

## 10. Agent 任务执行流程

1. **确认任务**：阅读 Issue 与 `Roadmap.md` 对应里程碑，确认目标、验收标准、负责模块与依赖；不清楚先在 Issue 提问。
2. **确认边界**：只改自己模块；需要接口变更先更新 `docs/interfaces.md` 并走独立 PR。
3. **创建分支**：从最新 `main` 切出符合命名规范的分支。
4. **实现与测试**：先写/更新测试，再实现；运行相关单测与 `pytest -q -m "not slow"`；涉及环境时跑 `check_env` 与集成冒烟。
5. **更新文档**：接口、配置字段、运行命令变化同步到 `docs/` 与 `README.md`。
6. **提交 PR**：按模板填写，关联 Issue，说明测试证据；等待 CI 与评审；按意见修改，不绕过评审。
7. **合并与收尾**：批准且 CI 绿灯后 squash merge；确认 Issue 关闭；需要时更新看板与 `results/`。
8. **阻塞处理**：无法解决时在 Issue 标记 `blocked`，说明已尝试的方案与所需支持，不静默跳过。

**禁止事项**：直接 push `main`；自批自合；提交密钥/大文件/`runs/`；删除或弱化测试以通过 CI；未经批准修改他人模块或接口；擅自引入依赖或升级锁定版本；伪造实验结果或报告数字；把未验证的代码标为完成。

## 11. 联系人与占位符

| 角色 | 成员 | GitHub 账号（M0 填入 CODEOWNERS） |
|---|---|---|
| 组长 / 环境 owner | 张天成 | `<zhangtc-github>` |
| 奖励与评测 owner | 徐文杰 | `<xuwenjie-github>` |
| DQN 与训练 owner | 魏一凡 | `<weiyifan-github>` |
| 对照与进阶 owner | 李磊 | `<lilei-github>` |

M0 建立 `CODEOWNERS` 时，将上述占位符替换为真实 GitHub 账号；在此之前 CODEOWNERS 不生效，PR 由组长手动指派评审人。
