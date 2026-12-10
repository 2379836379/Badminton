# 规则

场内落地时，球所在半场的玩家输；出界、下网时，最后击球方输；发球超高或二次击球时，违例方输。开球下落后无人击球则开球方输。
策略控制频率为 50 Hz。
每回合随机选择先击球方，将球静止放置在其半场上方，自由下落，由机器人完成开球，开球击球高度不得超过1.15m。
落地、出界或下网结束回合并自动重置，不设置回合超时，摔倒本身不会直接判负。
不允许二次击球。
开球高度按球拍接触时球心相对球场地面的高度判定，超过 1.15 m 结束回合。

# 提交要求
每位同学需提交以下两个文件：

player_cfg.py：包含 ObsCfg 和 EventsCfg，定义模型使用的观测以及自身机器人的 root 初始位姿、关节初始状态。可参考 source/badmintonlab_game/badmintonlab_game/tasks/manager_based/badmintonlab_game/ 下的 player0_cfg.py 和 player1_cfg.py；自定义观测或初始化所需的 MDP 函数也应包含在该文件中。
模型文件（.pt）：可由 torch.jit.load() 加载的 TorchScript 模型，其输入观测的内容、顺序、维度和预处理须与提交的 player_cfg.py 一致。
评测方将双方提交的配置分别接入 player0_cfg.py 和 player1_cfg.py，按对应玩家侧设置资产引用及镜像坐标，再通过下述命令加载双方模型。player_cfg.py 仅用于观测及自身机器人初始化，不得修改公共物理参数、对手配置及比赛规则。