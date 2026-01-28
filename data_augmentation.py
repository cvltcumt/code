import os
import cv2
import numpy as np
import pickle
from tqdm import tqdm
import albumentations as A
from shutil import copyfile

# ================= 配置区域 =================
# 1. 图片的根目录 (dataroot)
DATA_ROOT = '/home/zxy/桌面/多模态病理数据/skin_multimodal/images'

# 2. 原始 .pkl 文件路径
ORIGIN_PKL = os.path.join(DATA_ROOT, 'skin_dataset_5cv_patches.pkl')

# 3. 输出的新 .pkl 文件路径
OUTPUT_PKL = os.path.join(DATA_ROOT, 'skin_dataset_5cv_patches_augmented.pkl')

# 4. 增强图片的保存目录 (会自动创建)
# 建议放在 images 目录下，方便 dataloader 读取
AUG_IMG_DIR = os.path.join(DATA_ROOT, 'augmented_images')

# 5. 目标样本数 (Target Number)
# 任何少于此数量的类别，都会被扩充到这个数量
# 你的最大类大概有几百张，建议设为 200 或 300
TARGET_SAMPLES_PER_CLASS = 200

# 6. 类别总数
NUM_CLASSES = 19


# ===========================================

def get_augmentation_pipeline():
    """
    定义数据增强的流水线
    """
    return A.Compose([
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.Rotate(limit=90, p=0.7),
        A.RandomBrightnessContrast(p=0.2),
        A.HueSaturationValue(p=0.2),
        A.GaussNoise(var_limit=(10.0, 50.0), p=0.2),
        A.GaussianBlur(blur_limit=(3, 7), p=0.2),
        A.CoarseDropout(max_holes=8, max_height=32, max_width=32, p=0.2),  # 模拟遮挡
    ])


def ensure_dir(path):
    if not os.path.exists(path):
        os.makedirs(path)


def augment_dataset():
    print(f"正在加载原始数据集: {ORIGIN_PKL}")
    with open(ORIGIN_PKL, 'rb') as f:
        data = pickle.load(f)

    cv_splits = data['cv_splits']
    transform = get_augmentation_pipeline()

    ensure_dir(AUG_IMG_DIR)

    # 遍历每一折
    for k, split_data in cv_splits.items():
        print(f"\n=== 正在处理第 {k} 折 (Split {k}) ===")
        train_data = split_data['train']

        # 获取当前训练集的原始数据
        x_wsi = list(train_data['x_wsi'])
        x_ct = list(train_data['x_ct'])
        g = list(train_data['g'])
        e = list(train_data['e'])
        t = list(train_data['t'])

        # 统计当前折的类别分布
        unique, counts = np.unique(g, return_counts=True)
        class_counts = dict(zip(unique, counts))

        print("原始类别分布:", class_counts)

        # 开始扩充
        new_wsi_paths = []
        new_ct_paths = []
        new_labels = []
        new_e = []
        new_t = []

        for cls in range(NUM_CLASSES):
            current_count = class_counts.get(cls, 0)

            # 如果该类样本太少，或者是 0 (虽然不太可能，因为是 stratify 划分)
            if current_count < TARGET_SAMPLES_PER_CLASS and current_count > 0:
                needs = TARGET_SAMPLES_PER_CLASS - current_count
                print(f"  -> 类别 {cls} 当前 {current_count} 张，需要扩充 {needs} 张")

                # 找到该类所有样本的索引
                indices = [i for i, label in enumerate(g) if label == cls]

                for _ in range(needs):
                    # 随机选择一个“种子”样本进行增强
                    idx = np.random.choice(indices)

                    # 原始相对路径
                    org_wsi_rel = x_wsi[idx]
                    org_ct_rel = x_ct[idx]

                    # 完整绝对路径 (用于读取)
                    wsi_abs = os.path.join(DATA_ROOT, org_wsi_rel)
                    ct_abs = os.path.join(DATA_ROOT, org_ct_rel)

                    # 读取图片
                    img_wsi = cv2.imread(wsi_abs)
                    img_ct = cv2.imread(ct_abs)

                    if img_wsi is None or img_ct is None:
                        print(f"    [Warning] 无法读取图片: {wsi_abs} 或 {ct_abs}, 跳过。")
                        continue

                    # 生成增强后的文件名 (相对路径)
                    # 格式: augmented_images/foldX_classY_uuid.jpg
                    import uuid
                    uid = str(uuid.uuid4())[:8]

                    aug_wsi_name = f"fold{k}_c{cls}_wsi_{uid}.jpg"
                    aug_ct_name = f"fold{k}_c{cls}_ct_{uid}.jpg"

                    # 执行增强 (WSI 和 CT 独立增强，增加多样性)
                    aug_wsi = transform(image=img_wsi)['image']
                    aug_ct = transform(image=img_ct)['image']

                    # 保存图片
                    cv2.imwrite(os.path.join(AUG_IMG_DIR, aug_wsi_name), aug_wsi)
                    cv2.imwrite(os.path.join(AUG_IMG_DIR, aug_ct_name), aug_ct)

                    # 记录相对路径
                    new_wsi_paths.append(os.path.join('augmented_images', aug_wsi_name))
                    new_ct_paths.append(os.path.join('augmented_images', aug_ct_name))
                    new_labels.append(cls)
                    new_e.append(e[idx])  # 继承生存状态
                    new_t.append(t[idx])  # 继承生存时间

            elif current_count == 0:
                print(f"  [Warning] 警告：类别 {cls} 在本折训练集中不存在，无法扩充！(建议使用 StratifiedKFold)")

        # 将扩充的数据合并回训练集
        if len(new_wsi_paths) > 0:
            print(f"  本折共新增图片: {len(new_wsi_paths)} 对")
            # 这里的 list 拼接方式取决于你的原始数据是 list 还是 numpy array
            # 为了安全，先转 list 再转 numpy

            train_data['x_wsi'] = np.concatenate([x_wsi, np.array(new_wsi_paths)])
            train_data['x_ct'] = np.concatenate([x_ct, np.array(new_ct_paths)])
            train_data['g'] = np.concatenate([g, np.array(new_labels)])
            train_data['e'] = np.concatenate([e, np.array(new_e)])
            train_data['t'] = np.concatenate([t, np.array(new_t)])

            print(f"  扩充后训练集大小: {len(train_data['g'])}")

            # 验证扩充后的分布
            u, c = np.unique(train_data['g'], return_counts=True)
            print(f"  扩充后分布: {dict(zip(u, c))}")

    # 保存新的 PKL
    print(f"\n正在保存新的数据集文件: {OUTPUT_PKL}")
    with open(OUTPUT_PKL, 'wb') as f:
        pickle.dump(data, f)
    print("完成！")


if __name__ == '__main__':
    augment_dataset()