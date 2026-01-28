"""
Modified: Assistant
Date: 2023/10/xx

Description:
加载蒸馏训练好的单模态学生模型 (WSI 或 CT)，并在测试集上评估性能。
学生模型通常是由 Fusion Teacher 蒸馏得到的。
"""

import os
import logging
import numpy as np
import random
import pickle

import torch

# Env
from networks_new import define_net
from options import parse_args
# [修改 1] 导入适配后的 test_model (来自 train_test_path_multi_distill.py)
from train_test_path_multi_distill import test as test_model # 注意：引用的是该文件里的 test 函数
# [修改 2] 导入新的 dataloader
try:
    from data_loaders_MT import ct_wsi_dataloader
except ImportError:
    from data_loaders_MT import ct_wsi_dataloader

### 1. Initializes parser and device
opt = parse_args()
device = torch.device('cuda:{}'.format(opt.gpu_ids[0])) if opt.gpu_ids else torch.device('cpu')
print("Using device:", device)

if not os.path.exists(opt.checkpoints_dir): os.makedirs(opt.checkpoints_dir)
if not os.path.exists(os.path.join(opt.checkpoints_dir, opt.exp_name)): os.makedirs(os.path.join(opt.checkpoints_dir, opt.exp_name))
if not os.path.exists(os.path.join(opt.checkpoints_dir, opt.exp_name, opt.model_name)):
    os.makedirs(os.path.join(opt.checkpoints_dir, opt.exp_name, opt.model_name))

### 2. Initializes Data
ignore_missing_histype = 1 if 'grad' in opt.task else 0
# [修改 3] 逻辑适配 CT
ignore_missing_ct = 1 if 'ct' in opt.mode else 0

use_patch, roi_dir = '_patch_', 'all_st_patches_512'
use_rnaseq = '_rnaseq' if opt.use_rnaseq else ''

# [修改 4] 使用通用的 dataset_pkl 参数
data_cv_path = os.path.join(opt.dataroot, opt.dataset_pkl)
print("Loading %s" % data_cv_path)
if not os.path.exists(data_cv_path):
    raise FileNotFoundError(f"找不到数据集文件: {data_cv_path}")

data_cv = pickle.load(open(data_cv_path, 'rb'))
data_cv_splits = data_cv['cv_splits']

# [修改 5] 结果容器通用化 (改为 Student)
results = []
rocauc_student_all, ap_student_all, f1_micro_student_all, f1_gradeIV_student_all = [], [], [], []


### 3. Sets-Up Main Loop
for k, data in data_cv_splits.items():
    if k > 0:
        print("*******************************************")
        print("************** SPLIT (%d/%d) **************" % (k, len(data_cv_splits.items())))
        print("*******************************************")

        # 加载数据 (CT + WSI)
        # 注意：Student 测试时通常不需要 patches loader，除非你想做 patch-level 评估
        # 这里复用 ct_wsi_dataloader 加载测试集
        _, test_loader, n_data = ct_wsi_dataloader(opt, data)

        avg_all_metrics = np.array([0.0, 0.0, 0.0, 0.0])

        # 通常测试 _best 模型，这里保留原代码的 epoch 循环结构，也可简化
        for epoch in range(opt.niter_decay, opt.niter_decay+1):

            # 加载 Checkpoint
            load_path = os.path.join(opt.checkpoints_dir, opt.exp_name, \
                opt.model_name, '%s_%d_best.pt' % (opt.model_name, k))

            if not os.path.exists(load_path):
                print(f"Checkpoint not found: {load_path}")
                continue

            model_ckpt = torch.load(load_path, map_location=device)

            #### Loading Env
            model_state_dict = model_ckpt['model_state_dict']
            if hasattr(model_state_dict, '_metadata'): del model_state_dict._metadata

            # [修改 6] 定义 Student 模型 (Path 或 CT)
            # 必须与训练时的结构一致
            # 我们传递一个假 teacher 给 test_model，因为 test_model 可能需要两个模型参数位，或者我们只用 model
            if 'ct' in opt.mode and 'fusion' not in opt.mode:
                # CT Student
                print("Defining CT Student Model...")
                model = define_net(opt, k, ct_only=True)
            else:
                # Path Student (默认)
                print("Defining Path Student Model...")
                model = define_net(opt, k, path_only=True)

            if isinstance(model, torch.nn.DataParallel): model = model.module

            print('Loading the model from %s' % load_path)
            model.load_state_dict(model_state_dict)
            model = torch.nn.DataParallel(model)
            model = model.to(device)

            # [修改 7] 调用 test_model (来自 train_test_path_multi_distill.py 的 test 函数)
            # 注意：该 test 函数签名是 (opt, teacher, model, test_loader, device)
            # 我们这里只需要测试 model，所以 teacher 参数传 model 占位即可，函数内部只会用 model 进行推理
            loss_test, cindex_test, pvalue_test, _, grad_acc_test, all_grad_metrics, pred_test, \
                _, feats_test = test_model(opt, model, model, test_loader, device)

            avg_all_metrics += np.array(all_grad_metrics)

        # 取平均 (如果循环多次)
        all_grad_metrics = avg_all_metrics/1.0

        if opt.task == 'surv':
            print("[Final] Apply model to testing set: C-Index: %.10f, P-Value: %.10e" % (cindex_test, pvalue_test))
            results.append(cindex_test)

        elif opt.task == 'grad':
            print("[Final] Apply model to testing set: Loss: %.10f, Acc: %.4f" % (loss_test, grad_acc_test))
            results.append(grad_acc_test)

            # [修改 8] 记录 Student 指标
            # train_test_path_multi_distill.py 的 test 返回的是 [rocauc, ap, f1, g4]
            [rocauc_s, ap_s, f1_micro_s, f1_gradeIV_s] = all_grad_metrics

            rocauc_student_all.append(rocauc_s)
            ap_student_all.append(ap_s)
            f1_micro_student_all.append(f1_micro_s)
            f1_gradeIV_student_all.append(f1_gradeIV_s)


        if opt.task == 'surv':
            print('Accuracy:', results)
            print("Average:", np.array(results).mean())

        elif opt.task == 'grad':
            # [修改 9] 打印最终结果 (自适应名称)
            modality_name = "CT" if ('ct' in opt.mode and 'fusion' not in opt.mode) else "Pathology"

            print("[%s CNN Student] AUC: %.4f +/- %.4f, AP: %.4f +/- %.4f, F1_score: %.4f +/- %.4f, F1_GradeIV: %.4f +/- %.4f" % (
                modality_name,
                np.array(rocauc_student_all).mean(), np.array(rocauc_student_all).std(),
                np.array(ap_student_all).mean(), np.array(ap_student_all).std(),
                np.array(f1_micro_student_all).mean(), np.array(f1_micro_student_all).std(),
                np.array(f1_gradeIV_student_all).mean(), np.array(f1_gradeIV_student_all).std()))