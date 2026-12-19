# 项目路线图与任务分配

| 项目 | 内容 |
|---|---|
| 项目 | 选题一：二维赛道赛车（`racetrack-rl`） |
| 版本 | v1.0（2026-12-19） |
| 计划周期 | 4 周（W1–W4，从项目启动日起算），预留 1 周缓冲 |
| 关联文档 | `Background.md`（背景与设计）、`AGENTS.md`（开发与协作规范） |

## 1. 项目目标与关键结果

- **KR1（环境）**：完成方案 A 自建赛道环境，通过 Gymnasium `check_env`，随机策略基线可复现。
- **KR2（算法）**：DQN 主线在标准评测集上到达终点成功率 ≥ 80%（≥100 回合、3 个种子）。
- **KR3（实验）**：完成 DQN vs 表格 QL、有/无势能塑形、课程学习 vs 直接训练三组对照，并输出可复现曲线与表格。
- **KR4（交付）**：完成实验报告、依赖锁定、`v1.0` 发布；P1/P2 进阶项按时间裁剪。

## 2. 团队职责与优先级

| 成员 | 负责模块 | 核心交付 | 优先级 |
|---|---|---|---|
| 张天成（组长） | `envs/track.py`、`car.py`、`sensors.py`、`race_env.py`、`scripts/baseline_random.py`、`docs/env_design.md` | 赛道生成、车辆运动学、7 射线测距、Gymnasium 环境与渲染、随机基线 | P0 |
| 徐文杰 | `envs/rewards.py`、`wrappers.py`、`utils/config.py`、`logger.py`、`metrics.py`、`plotting.py`、`scripts/evaluate.py`、`ablate.py`、`check_env.py`、`plot_results.py`、`docs/reward_design.md` | 奖励与势能塑形、观测归一化、评测协议、日志与绘图、消融脚本、环境自检 | P0 |
| 魏一凡 | `agents/dqn.py`、`replay_buffer.py`、`models/mlp_q.py`、`utils/seed.py`、`scripts/train.py`、`docs/dqn_design.md` | DQN 主线、训练入口、checkpoint、CartPole 冒烟、主线训练实验 | P0 |
| 李磊 | `agents/tabular_q.py`、`ppo.py`、`models/actor_critic.py`、`cnn_q.py`、`curriculum.py`、`envs/carracing_adapter.py`、`scripts/train_tabular.py`、`train_ppo.py`、`train_carracing.py`、`docs/advanced.md` | 表格 QL、课程学习、PPO 连续动作（P1）、CarRacing 适配（P2）、home-srv 长训练 | P0（QL/课程）+ P1/P2 |

**共同职责**：每人编写自己模块的单测；每人评审他人 PR（24 小时内首次响应）；全员参与报告对应章节与交叉校对；组长负责看板、接口冻结与最终统稿。

## 3. 里程碑总览

| 里程碑 | 时间 | 目标 | 退出标准（Exit Criteria） |
|---|---|---|---|
| **M0 接口与骨架** | W1 前半 | 仓库、接口、CI、依赖基线就绪 | PR #1 合并；`docs/interfaces.md` 冻结；`requirements.txt` 与 CI 通过；四人均可本地跑通 `pytest`；依赖探测完成 |
| **M1 环境可运行** | W1 末 | 方案 A 环境与随机基线完成 | 固定测试夹具与完整赛道均可用；`check_env` 通过；随机基线 CSV 产出；无显示环境可运行 |
| **M2 模块集成** | W2 中 | 奖励、评测、DQN、表格 QL 接入真实环境 | 奖励单测（含塑形不变性）通过；DQN 在真实环境完成一次短训练；表格 QL 跑通；集成冒烟 PR 合并 |
| **M3 核心实验** | W3 末 | 完成 E2/E3/E4 多种子实验 | 每组 3 个种子完成；成功率曲线与汇总表产出；至少一组达到 ≥80% 成功率；消融结论可写 |
| **M4 交付发布** | W4 末 | 报告、可选进阶、发布 | 报告完成三问；图表可由脚本复现；`v1.0` Release 含权重与报告；验收清单全部勾选 |

## 4. 周计划

### W1：接口冻结、骨架与依赖审计

| 成员 | 任务 |
|---|---|
| 张天成 | 创建 GitHub 仓库与协作者；提交 PR #1（目录骨架、`.gitignore`、`docs/interfaces.md`、CODEOWNERS 占位、PR/Issue 模板）；实现 `StraightTrack` 夹具与 `track.py` 基础几何；启动分支保护（先启用 PR + 审批，CI 合并后再加 required check） |
| 徐文杰 | 提交 `scripts/check_env.py`、`RewardConfig` 与常量奖励桩、日志/指标接口；在 deepl 上做只读依赖探测并记录结果；起草 `requirements.txt` |
| 魏一凡 | 实现 `utils/seed.py`、回放缓冲与 DQN 骨架；先在 `CartPole-v1` 上跑通 200 步冒烟；准备 `scripts/train.py` CLI |
| 李磊 | 在 home-srv 上配置 GitHub SSH 认证与仓库克隆；运行 `scripts/check_env.py` 核实 deepl 缺失依赖；实现表格 QL 并在玩具 MDP 上验证收敛 |

**W1 产出**：PR #1 合并；依赖安装决策记录；CI 绿灯；四人各自模块有可运行的最小骨架与单测。

### W2：环境完成与模块集成

| 成员 | 任务 |
|---|---|
| 张天成 | 完成 `car.py` 运动学、`sensors.py` 7 射线向量化求交、`race_env.py`（离散/连续动作、终止/截断、Pygame 可选渲染）；实现 `baseline_random.py`；性能基准测试 |
| 徐文杰 | 完成 `RewardFunction`（各分量 + 势能塑形）、`RunningMeanStd` 观测归一化、`evaluate.py`、`ablate.py`、`logger.py`、`metrics.py`、`plotting.py`；补齐奖励单测 |
| 魏一凡 | 完成 `DQNAgent`、`MLP Q` 网络与 `train.py`；接入真实 `RaceEnv` 跑通首次短训练；实现 checkpoint 与评估回调；添加 `tests/test_dqn.py` |
| 李磊 | 完成 `tabular_q.py` 状态离散化与 `train_tabular.py`；完成 `curriculum.py` 调度器与单测；接入 `train.py` 的课程配置钩子（与魏一凡按接口协作） |

**W2 产出**：环境、奖励、DQN、表格 QL 全部接入真实环境；集成冒烟测试合并；随机基线与首次学习曲线产出。

### W3：核心对照实验（3 种子）

| 成员 | 任务 |
|---|---|
| 张天成 | 环境性能与边界问题修复；补充未见过弯道的评测赛道；协助定位训练异常 |
| 徐文杰 | 执行 E2/E3 评测与汇总；生成塑形消融曲线、达到 80% 所需回合数、撞墙率等表格；维护 `results/` 目录规范 |
| 魏一凡 | 完成 E2/E3 各 3 个种子训练；调参（先查环境/奖励，再学习率、Double DQN、训练步数）；整理 DQN 章节素材 |
| 李磊 | 完成 E1 表格 QL 对照（含状态数统计）；完成 E4 课程学习 3 种子；在 home-srv 上跑最长训练并将汇总 CSV/图通过 PR 回传 |

**W3 产出**：E1–E4 数据齐备；至少一组 DQN 配置达到 ≥80% 成功率；消融结论与图表初稿。

### W4：进阶、报告与发布

| 成员 | 任务 |
|---|---|
| 张天成 | 统稿报告；核对验收指标；组织最终评审；打 `v1.0` 标签并发布 GitHub Release |
| 徐文杰 | 统一由 `plot_results.py` 生成最终图表；核对报告数字与 CSV 一致；补充评测协议说明 |
| 魏一凡 | 视情况完成 E5（射线数/Double DQN/学习率）；整理 DQN 实现与调试经验 |
| 李磊 | 视进度完成 E6 PPO 连续动作、E7 CarRacing 适配；整理进阶章节；上传 checkpoint 到 Release |

**W4 产出**：报告定稿；图表与数据可复现；Release 资产齐全；保留 1 周缓冲用于补跑失败种子。

## 5. Issue / PR 拆分建议

| Issue | 内容 | 负责人 | 评审人 | 验收要点 |
|---|---|---|---|---|
| #1 | 项目骨架、接口文档、CODEOWNERS、CI、模板 | 张天成 | 徐文杰 | PR 合并；CI 通过；接口签名冻结 |
| #2 | 赛道几何、车辆运动学、射线传感器、`RaceEnv` | 张天成 | 魏一凡 | 几何/传感器单测；`check_env` 通过 |
| #3 | 随机策略基线与性能基准 | 张天成 | 徐文杰 | 100 回合 CSV；步速达标 |
| #4 | 奖励函数、势能塑形与单测 | 徐文杰 | 张天成 | 分量单测；塑形不变性测试；timeout 处理正确 |
| #5 | 观测归一化、配置、日志、指标 | 徐文杰 | 魏一凡 | 配置校验；CSV/JSON 结构稳定 |
| #6 | 评测、消融、绘图脚本 | 徐文杰 | 李磊 | 固定评测协议；多种子图可复现 |
| #7 | 回放缓冲、MLP Q 网络、DQN、训练入口 | 魏一凡 | 徐文杰 | 单测；CartPole 冒烟；保存加载一致 |
| #8 | 真实环境集成冒烟与课程钩子 | 魏一凡 | 张天成/李磊 | 200 步训练不报错；课程配置可切换 |
| #9 | 表格 QL 与状态离散化 | 李磊 | 魏一凡 | 玩具 MDP 收敛；状态数统计脚本 |
| #10 | 课程学习调度器 | 李磊 | 张天成 | 阶段转移确定性单测；晋级规则可配置 |
| #11 | 连续动作 PPO（P1） | 李磊 | 魏一凡 | Pendulum 冒烟；GAE/clip 单测 |
| #12 | CarRacing 适配与 CNN（P2） | 李磊 | 张天成 | 自动探测 v2/v3；box2d 缺失自动 skip |
| #13 | 正式实验 E1–E4 配置与结果 | 魏一凡/李磊/徐文杰 | 组长 | 3 种子；配置入库；汇总 CSV/图入库 |
| #14 | 报告与 `v1.0` 发布 | 全员（张天成统稿） | 全员 | 报告三问；验收清单；Release 资产 |

每个 Issue 使用任务卡模板：目标、接口、验收标准、测试计划、依赖项。PR 标题关联 Issue，合并后自动关闭。

## 6. 实验矩阵与产出

| 编号 | 实验 | 种子 | 负责人 | 产出文件（`results/` 下） |
|---|---|---|---|---|
| E0 | 随机策略基线 | 3 | 张天成 | `random_baseline.csv` |
| E1 | 表格 QL 对照 | 3 | 李磊 | `tabular_ql/`（曲线、状态数统计、配置） |
| E2 | DQN 无塑形 | 3 | 魏一凡 | `dqn_no_shaping/`（曲线、最终评测 JSON） |
| E3 | DQN 有塑形 | 3 | 魏一凡/徐文杰 | `dqn_shaping/`（曲线、最终评测 JSON） |
| E4 | 课程学习 vs 直接训练 | 3 | 李磊 | `curriculum/`（急弯成功率、阶段耗时） |
| E5 | 表征/超参消融（选做） | 3 | 魏一凡 | `ablation_optional/` |
| E6 | PPO 连续动作（P1） | 3 | 李磊 | `ppo_continuous/` |
| E7 | CarRacing（P2） | 3 | 李磊 | `carracing/` |

每个实验目录至少包含：`config.yaml`、`summary.csv`、`curve.png`、`eval.json`；原始 `runs/` 不入库，checkpoint 上传 GitHub Release。

## 7. 依赖与安装计划（W1 执行）

1. **只读探测**：`conda activate deepl` 后检查 `python -V`、`python -m pip list`，并运行 `scripts/check_env.py` 输出缺失项与版本。
2. **分类决策**：
   - 缺失且属于核心 8 项（numpy、gymnasium、torch、pygame、matplotlib、PyYAML、tqdm、pytest）→ `python -m pip install` 补装到 deepl。
   - 已存在且满足约束 → 复用，不重装；需要降级或版本冲突 → 不修改共享 deepl，改用 `conda create -n racetrack --clone deepl` 或新建 Python 3.11 环境。
   - torch 默认 CPU 版；仅当 `nvidia-smi` 确认 GPU 且 CUDA 版本匹配才安装 CUDA 版。
   - 方案 B 的 `gymnasium[box2d]`、`stable-baselines3` 在核心达标后再装；box2d 无 wheel 时先装 conda-forge `swig` 重试，仍失败则放弃 P2。
3. **锁定与记录**：安装后运行 `pytest`；把直接依赖精确版本写入 `requirements.txt`；CI 在干净环境生成锁文件；在 `docs/env.md` 记录 Python、torch、CUDA/CPU 信息。
4. **预判（待核实）**：deepl 可能已有 numpy/torch/matplotlib；最可能缺失 pygame、PyYAML、pytest，以及方案 B 的 box2d-py、stable-baselines3。

## 8. 看板与例会

- GitHub Projects 看板列：`Backlog → Ready → In Progress → Review → Done`。
- 标签：`module:env`、`module:reward`、`module:agent`、`module:advanced`、`type:feat`、`type:test`、`type:exp`、`type:docs`、`blocked`。
- 节奏：每周固定一次 30 分钟站会（阻塞项、接口变更、实验进度）；PR 首次评审 24 小时内；接口变更即时在群内同步并补 `docs/interfaces.md`。
- 评审原则：PR ≤400 行、作者不得自批、CI 必须绿灯、跨模块改动需对应 owner 批准。

## 9. 验收清单

- [ ] 方案 A 环境可运行，`check_env` 通过，随机基线可复现。
- [ ] 奖励函数与势能塑形实现正确，塑形不变性单测与 timeout 测试通过。
- [ ] DQN 主线在标准评测集成功率 ≥80%（≥100 回合、3 种子均值）。
- [ ] 表格 QL 对照完成，包含状态表规模统计与性能对比。
- [ ] 有/无塑形消融完成，学习曲线与“达到 80% 所需回合数”可比较。
- [ ] 课程学习与直接训练对照完成。
- [ ] 报告回答状态表征、塑形不变性、消融结论三个问题。
- [ ] 配置、种子、日志、汇总 CSV、图可复现；checkpoint 在 Release。
- [ ] 依赖版本锁定；README/环境说明可让新成员从零跑通。
- [ ] `v1.0` Release 包含报告、最终配置、结果图与权重。

## 10. 风险与回退

| 风险 | 触发信号 | 回退动作 |
|---|---|---|
| 环境步速不足 | 单步耗时 >1 ms 或 200k 步过慢 | 射线求交向量化、局部最近点搜索、减少射线数；必要时缩短赛道 |
| DQN 不收敛 | 50k 步成功率无上升 | 先查环境/奖励；降 lr、启用 Double DQN、增加训练步数、先跑课程 |
| 塑形引发异常行为 | 绕圈、拖延、撞墙率上升 | 检查 timeout 是否误设 `Phi=0`；检查奖励分量量级；用玩具 MDP 单测复核 |
| 表格 QL 状态爆炸 | 状态表过大、内存不足 | 固定 3 射线×4 桶配置；用统计数字说明维度灾难即可 |
| box2d 安装失败 | pip 构建报错 | 尝试 conda-forge swig；仍失败则放弃 P2，不影响验收 |
| 服务器或网络故障 | 无法 SSH 或无法 push | 代码以 GitHub 为准；李磊本地克隆继续；结果定期推送 |
| 进度落后 | M3 未完成核心实验 | 冻结 P1/P2；集中完成 E0–E4 与报告；使用预留缓冲周 |

## 11. Definition of Done

一个任务只有同时满足以下条件才可标记 Done：

1. 代码/文档通过 PR 合并到 `main`，有至少 1 位非作者批准，CI 绿灯。
2. 新增或修改的逻辑有对应单测；涉及环境变更时通过 `check_env` 与集成冒烟。
3. 接口变更已更新 `docs/interfaces.md` 并获得受影响 owner 批准。
4. 没有提交密钥、个人路径、`runs/`、checkpoint 或大文件。
5. 实验类任务提交了配置、种子、汇总 CSV 与图，且命令可复现。
6. 文档/报告中的数字与 `results/` 一致。
