import pickle
import numpy as np
from sklearn.model_selection import StratifiedKFold
import os


def generate_custom_dataset(save_path='data/MyData/my_dataset_5cv.pkl'):
    """
    构造 WSI + CT 双模态数据集
    """

    # ---------------------------------------------------------
    # 1. 准备你的数据列表 (这里是示例，请替换为你真实读取 CSV 或文件夹的逻辑)
    # ---------------------------------------------------------
    # 假设你有 N 个病人
    # WSI 路径: 可以是相对路径 (相对于 dataroot) 或 绝对路径
    # CT 路径: 同上

    all_samples = [
        # (WSI路径, CT路径, 生存状态(0/1), 生存时间, 分级标签(0/1/2))
        ('slide_001.png', 'ct_001.png', 1, 12.5, 0),
        ('slide_002.png', 'ct_002.png', 0, 30.0, 1),
        ('slide_003.png', 'ct_003.png', 1, 5.2, 2),
        ('slide_004.png', 'ct_004.png', 0, 100.1, 0),
        ('slide_005.png', 'ct_005.png', 1, 8.8, 1),
        # ...以此类推，填入你所有的样本
    ]

    # 模拟生成 100 个样本用于演示
    for i in range(6, 106):
        all_samples.append((f'slide_{i:03d}.png', f'ct_{i:03d}.png',
                            np.random.randint(0, 2), np.random.rand() * 100, np.random.randint(0, 3)))

    # 转为 numpy 方便索引
    x_wsi = np.array([s[0] for s in all_samples])
    x_ct = np.array([s[1] for s in all_samples])
    e = np.array([s[2] for s in all_samples])  # Event
    t = np.array([s[3] for s in all_samples])  # Time
    g = np.array([s[4] for s in all_samples])  # Grade/Label (用于分层划分)

    # ---------------------------------------------------------
    # 2. 进行 5折交叉验证划分
    # ---------------------------------------------------------
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=2023)

    cv_splits = {}

    # 使用 g (分类标签) 进行分层划分，保证每折类别比例均衡
    for fold_idx, (train_index, test_index) in enumerate(skf.split(x_wsi, g), 1):
        print(f"Processing Fold {fold_idx}...")

        split_data = {
            'train': {
                'x_wsi': x_wsi[train_index],
                'x_ct': x_ct[train_index],
                'e': e[train_index],
                't': t[train_index],
                'g': g[train_index]
            },
            'test': {
                'x_wsi': x_wsi[test_index],
                'x_ct': x_ct[test_index],
                'e': e[test_index],
                't': t[test_index],
                'g': g[test_index]
            }
        }
        cv_splits[fold_idx] = split_data

    # ---------------------------------------------------------
    # 3. 保存主数据集文件
    # ---------------------------------------------------------
    final_dict = {'cv_splits': cv_splits}

    # 确保目录存在
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    with open(save_path, 'wb') as f:
        pickle.dump(final_dict, f)

    print(f"成功保存主数据集: {save_path}")

    # ---------------------------------------------------------
    # 4. (可选) 构造 Patches 数据集
    # 原代码中测试集是 Patch-based 的，如果你没有切割 Patch，
    # 可以直接复用 test 的 WSI 路径，或者在这里生成指向 Patch 文件夹的路径
    # ---------------------------------------------------------
    # 这里的示例为了简单，假设 Patch 路径就是 WSI 路径 (即一张大图直接作为输入)
    # 如果你有真实的 Patch，这里需要变成 List of Lists 或者指向文件夹

    # 假设逻辑：原代码在测试时读取 Patch，这里我们简单复制一份用于跑通代码
    with open(save_path.replace('.pkl', '_patches.pkl'), 'wb') as f:
        pickle.dump(final_dict, f)
    print(f"成功保存Patch数据集(示例): {save_path.replace('.pkl', '_patches.pkl')}")


if __name__ == '__main__':
    generate_custom_dataset()


# 关键点说明
# 路径问题：
# 如果 x_wsi 存的是 'image.png' (相对路径)，那么在 Dataloader 里会自动加上 opt.dataroot。
# 如果 opt.dataroot 是 D:/Data，那么最终读取的是 D:/Data/image.png。
# 标签格式：
# e: 生存事件 (0=存活/截尾, 1=死亡)。如果只做分类任务，这个可以填全0。
# t: 生存时间。如果只做分类，填随机数即可。
# g: 分类标签。非常重要，代码逻辑依赖它进行分类 Loss 计算。
# Patches 文件：
# 在源代码逻辑中，训练是用 ROI (大图/Resize图)，测试是用 Patches (切片)。
# 如果你只有一套图，可以将 _patches.pkl 的内容设置得和主文件完全一样，这样测试时也是读整图。
# 运行流程
# 准备好你的图片文件夹。
# 修改 build_dataset.py，填入你真实的图片路径和标签。
# 运行 python build_dataset.py，生成两个 .pkl 文件。
# 运行训练脚本：
# code
# Bash
# python main.py \
# --dataroot ./data/MyData \
# --dataset_pkl my_dataset_5cv.pkl \
# --dataset_patches_pkl my_dataset_5cv_patches.pkl \
# --mode fusion \
# --task grad