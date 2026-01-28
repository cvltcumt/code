import os
import numpy as np
from PIL import Image
import torch
from torch.utils.data.dataset import Dataset
from torchvision import transforms


class TransformTwice:
    def __init__(self, transform):
        self.transform = transform

    def __call__(self, inp):
        out1 = self.transform(inp)
        out2 = self.transform(inp)
        return out1, out2


class CT_WSI_DatasetLoader(Dataset):
    def __init__(self, opt, data, split, mode='fusion'):
        """
        普通 Dataloader (用于测试/验证)
        """
        # 这里的 split 是必需参数，用来从 data 字典中选择 'train' 或 'test'
        self.wsi_paths = data[split]['x_wsi']
        self.ct_paths = data[split]['x_ct']
        self.e = data[split]['e']
        self.t = data[split]['t']
        self.g = data[split]['g']
        self.mode = mode
        self.dataroot = getattr(opt, 'dataroot', '')

        # 动态处理分类数
        if opt.label_dim == 2:
            label = np.array(self.g).astype(int)
            label[label == 0] = 0
            label[label == 1] = 1
            self.g = label

        self.wsi_transforms = transforms.Compose([
            transforms.Resize((opt.input_size_path, opt.input_size_path)),
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
        ])

        self.ct_transforms = transforms.Compose([
            transforms.Resize((opt.input_size_ct, opt.input_size_ct)),
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
        ])

    def _load_image(self, path):
        if not os.path.isabs(path):
            path = os.path.join(self.dataroot, path)
        return Image.open(path).convert('RGB')

    def __getitem__(self, index):
        single_e = torch.tensor(self.e[index]).type(torch.FloatTensor)
        single_t = torch.tensor(self.t[index]).type(torch.FloatTensor)
        single_g = torch.tensor(self.g[index]).type(torch.LongTensor)

        img_wsi = self._load_image(self.wsi_paths[index])
        img_ct = self._load_image(self.ct_paths[index])

        if self.mode == "wsi" or self.mode == "path":
            return (self.wsi_transforms(img_wsi), 0, 0, single_e, single_t, single_g)
        elif self.mode == "ct":
            return (0, self.ct_transforms(img_ct), 0, single_e, single_t, single_g)
        elif self.mode == "fusion":
            return (self.wsi_transforms(img_wsi), self.ct_transforms(img_ct), 0, single_e, single_t, single_g)

    def __len__(self):
        return len(self.wsi_paths)


class CT_WSI_InstanceSample(Dataset):
    def __init__(self, opt, data, split, mode='fusion', is_sample=True):
        """
        训练用 Dataloader (带 Memory Bank 采样)
        """
        super(CT_WSI_InstanceSample, self).__init__()
        self.p = opt.nce_p
        self.k = opt.nce_k
        self.is_sample = is_sample
        self.pos_mode = opt.pos_mode
        self.dataroot = getattr(opt, 'dataroot', '')

        # 使用 split 参数获取数据
        self.wsi_paths = data[split]['x_wsi']
        self.ct_paths = data[split]['x_ct']
        self.e = data[split]['e']
        self.t = data[split]['t']
        self.g = data[split]['g']
        self.mode = mode
        self.task = opt.task
        self.num_samples = len(self.wsi_paths)

        self.wsi_transforms = TransformTwice(transforms.Compose([
            transforms.RandomHorizontalFlip(0.5),
            transforms.RandomVerticalFlip(0.5),
            transforms.RandomCrop(opt.input_size_path),
            transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.05, hue=0.01),
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
        ]))

        self.ct_transforms = TransformTwice(transforms.Compose([
            transforms.RandomHorizontalFlip(0.5),
            transforms.RandomAffine(degrees=10, translate=(0.05, 0.05)),
            transforms.RandomCrop(opt.input_size_ct),
            transforms.ColorJitter(brightness=0.2, contrast=0.2),
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
        ]))

        if opt.task == "grad":
            # if opt.label_dim == 2:
            #     num_classes = 2
            #     label = np.array(self.g).astype(int)
            #     label[label == 1] = 0
            #     label[label == 2] = 1
            #     self.g = label
            # else:
            #     num_classes = opt.label_dim
            #     label = np.array(self.g).astype(int)

            label = np.array(self.g).astype(int)
            max_label_in_data = int(np.max(label))
            num_classes = max(opt.label_dim, max_label_in_data + 1)

            print(f"[Dataloader Debug] Config label_dim: {opt.label_dim}")
            print(f"[Dataloader Debug] Max label in data: {max_label_in_data}")
            print(f"[Dataloader Debug] Final num_classes: {num_classes}")

            # 3. 如果是特殊的二分类 (1 vs 2 -> 0 vs 1) 映射逻辑
            # 只有当显式指定 label_dim=2 且数据符合预期时才执行，避免误伤多分类数据
            if opt.label_dim == 2 and max_label_in_data <= 2:
                # 只有当你确定你的原始标签是 1 和 2 时才保留这块逻辑
                # 针对你的19分类，这段通常会被跳过
                pass
                # 4. 初始化正样本列表
            self.cls_positive = [[] for _ in range(num_classes)]
            for i in range(self.num_samples):
                # 这里的 label[i] 必须 < num_classes
                self.cls_positive[label[i]].append(i)

            # 5. 初始化负样本列表
            self.cls_negative = [[] for i in range(num_classes)]
            for i in range(num_classes):
                for j in range(num_classes):
                    if j == i:
                        continue
                    self.cls_negative[i].extend(self.cls_positive[j])

            self.cls_positive = [np.asarray(self.cls_positive[i]) for i in range(num_classes)]
            self.cls_negative = [np.asarray(self.cls_negative[i]) for i in range(num_classes)]

    def _load_image(self, path):
        if not os.path.isabs(path):
            path = os.path.join(self.dataroot, path)
        return Image.open(path).convert('RGB')

    def __getitem__(self, index):
        single_e = torch.tensor(self.e[index]).type(torch.FloatTensor)
        single_t = torch.tensor(self.t[index]).type(torch.FloatTensor)
        single_g = torch.tensor(self.g[index]).type(torch.LongTensor)

        img_wsi = self._load_image(self.wsi_paths[index])
        img_ct = self._load_image(self.ct_paths[index])

        wsi_out = self.wsi_transforms(img_wsi)
        ct_out = self.ct_transforms(img_ct)

        pos_idx = index
        neg_idx = []

        if self.task == "grad":
            if self.pos_mode == 'exact':
                pos_idx = np.asarray([index])
                all_neg_idx = list(range(0, self.num_samples))
                all_neg_idx.remove(index)
                neg_idx = np.random.choice(all_neg_idx, self.k, replace=True)
            elif self.pos_mode == 'multi_pos':
                current_class_indices = self.cls_positive[single_g]
                need_replace = True if self.p > len(current_class_indices) else False

                pos_idx = np.random.choice(current_class_indices, self.p, replace=need_replace)
                pos_idx[0] = index
                replace = True if self.k > len(self.cls_negative[single_g]) else False
                neg_idx = np.random.choice(self.cls_negative[single_g], self.k, replace=replace)

        sample_idx = np.hstack((pos_idx, neg_idx))

        return (wsi_out, ct_out, 0, single_e, single_t, single_g, index, sample_idx)

    def __len__(self):
        return len(self.wsi_paths)


# ==========================================
# 核心修复点：添加 split 参数
# ==========================================
def ct_wsi_dataloader(opt, data):
    # 训练集：传入 split='train'
    custom_data_loader = CT_WSI_InstanceSample(opt, data, split='train', mode='fusion')
    train_loader = torch.utils.data.DataLoader(
        dataset=custom_data_loader,
        batch_size=opt.batch_size,
        num_workers=4,
        shuffle=True,
        drop_last=True
    )

    # 测试集：传入 split='test'
    test_data_loader = CT_WSI_DatasetLoader(opt, data, split='test', mode='fusion')
    test_loader = torch.utils.data.DataLoader(
        dataset=test_data_loader,
        batch_size=opt.batch_size,
        num_workers=4,
        shuffle=False
    )

    return train_loader, test_loader, len(custom_data_loader)


def ct_wsi_patches_dataloader(opt, data):
    # Patch 测试：传入 split='test'
    test_data_loader = CT_WSI_DatasetLoader(opt, data, split='test', mode='fusion')
    test_loader = torch.utils.data.DataLoader(
        dataset=test_data_loader,
        batch_size=opt.batch_size,
        num_workers=4,
        shuffle=False
    )
    return test_loader