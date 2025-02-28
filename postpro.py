import numpy as np
import matplotlib
import matplotlib.pyplot as plt

matplotlib.use('TkAgg')  # 必须加这一行，不然无法正常显示

# 根据文件名的结构确定要加载的文件路径
file_path1 = f'./saved_memories/rews_buf_GraphOTA_2024-09-07_noise=uniform_reward=-0.02_ActorCriticRGCN_rew_eng=True.npy'
file_path2 = f'./saved_memories/rews_buf_GraphOTA_2024-09-08_noise=uniform_reward=-0.00_ActorCriticRGCN_rew_eng=True.npy'
file_path3 = f'./saved_memories/rews_buf_GraphLDO_2024-08-25_noise=uniform_reward=-0.36_ActorCriticRGCN_rew_eng=True.npy'

file_path5 = f'./saved_memories_sac/rews_buf_GraphOTA_2024-10-18_reward=1.61_ActorCriticRGCN_rew_eng=True.npy'
file_path6 = f'./saved_memories_sac/rews_buf_GraphOTA_2024-10-21_reward=1.51_ActorCriticRGCN_rew_eng=True.npy'

file_path7 = f'/home/zk/zhangke/code/sky130_ldo_rl-main/python/saved_memories/rews_buf_GraphOTA_2024-10-21_noise=uniform_reward=1.61_ActorCriticRGCN_rew_eng=True.npy'
file_path8 = f'/home/zk/zhangke/code/sky130_ldo_rl-main/python/saved_memories/rews_buf_GraphOTA_2024-10-11_noise=uniform_reward=1.28_ActorCriticRGCN_rew_eng=True.npy'
file_path9 = file_path6
file_path10 = file_path5

file_path11 = f'./saved_memories_sac/rews_buf_trans4_GraphOTA3_2024-11-27_OTA3_reward=0.73_ActorCriticRGCN_rew_eng=True.npy'
file_path4 = f'./saved_memories/rews_buf_trans3_GraphOTA3_2024-11-27_noise=uniform_reward=0.82_ActorCriticRGCN_rew_eng=True.npy'

# 根据文件名的结构确定要加载的文件路径
file_paths = [
    file_path7,
    file_path10
]

# # 定义颜色和标签
# colors = ['b', 'r', 'c']
# labels = ['D-RGCN + DDPG', 'P-RGCN + SAC']
#
# # 创建绘图
# plt.figure(figsize=(10, 6))
#
# # 遍历每个文件路径，加载并绘制奖励值
# for file_path, color, label in zip(file_paths, colors, labels):
#     rews_buf = np.load(file_path)
#     x = np.arange(len(rews_buf))  # 生成x轴数据，表示时间步长
#     plt.plot(x, rews_buf, color=color, label=label)
#
# # 添加标题和标签
# plt.title('Reward Values Over Time')
# plt.xlabel('Time Step')
# plt.ylabel('Reward')
#
# # 显示网格和图例
# plt.grid(True)
# plt.legend()
#
# # 显示图形
# plt.show()


# 使用 NumPy 的 load 函数读取保存的奖励值
rews_buf = np.load(file_path11)

# # 现在 rews_buf 中存储的就是之前保存的奖励值数组
# print(rews_buf)

# 生成x轴数据，表示时间步长
x = np.arange(len(rews_buf))  # 或者 x = range(len(rews_buf))

# 创建绘图
plt.figure(figsize=(10, 6))
plt.plot(x, rews_buf, label='Rewards')

# 添加标题和标签
plt.title('Reward Values Over Time')
plt.xlabel('Time Step')
plt.ylabel('Reward')

# 显示网格和图例
plt.grid(True)
plt.legend()

# 显示图形
plt.show()

