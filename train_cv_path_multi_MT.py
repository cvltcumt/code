import os

os.environ["MKL_NUM_THREADS"] = '4'
os.environ["NUMEXPR_NUM_THREADS"] = '4'
os.environ["OMP_NUM_THREADS"] = '4'

import logging
import numpy as np
import random
import pickle
import torch

# Env
# [修改 1] 导入适配 WSI+CT 的 dataloader
try:
    from data_loaders_MT import ct_wsi_dataloader, ct_wsi_patches_dataloader
except ImportError:
    from data_loaders_MT import ct_wsi_dataloader

    ct_wsi_patches_dataloader = ct_wsi_dataloader

from options import parse_args
# 确保 train_test_path_multi_distill_v2 内部逻辑已支持根据 opt.mode 选择单模态输入
from train_test_path_multi_distill_v2 import train, test
# 保存原始 torch.load 函数
_original_torch_load = torch.load

# 覆盖 torch.load，默认强制 weights_only=False
def patched_torch_load(*args, **kwargs):
    kwargs['weights_only'] = False
    return _original_torch_load(*args, **kwargs)

# 应用 monkey patch
torch.load = patched_torch_load
#-------------------------------log----------------------------------------
import logging
import sys
def setup_logging(save_dir, log_name='train.log'):
    """
    配置日志：同时输出到控制台和文件
    """
    log_path = os.path.join(save_dir, log_name)

    # 配置日志格式
    log_format = '%(asctime)s - %(message)s'
    logging.basicConfig(
        level=logging.INFO,
        format=log_format,
        datefmt='%Y-%m-%d %H:%M:%S',
        handlers=[
            logging.FileHandler(log_path),  # 输出到文件
            logging.StreamHandler(sys.stdout)  # 输出到屏幕
        ]
    )
    print(f"日志将保存至: {log_path}")
#-------------------------------log----------------------------------------
### 1. Initializes parser and device
opt = parse_args()
device = torch.device('cuda:{}'.format(opt.gpu_ids[0])) if opt.gpu_ids else torch.device('cpu')
print("Using device:", device)

if not os.path.exists(opt.checkpoints_dir): os.makedirs(opt.checkpoints_dir)
if not os.path.exists(os.path.join(opt.checkpoints_dir, opt.exp_name)): os.makedirs(
    os.path.join(opt.checkpoints_dir, opt.exp_name))
if not os.path.exists(os.path.join(opt.checkpoints_dir, opt.exp_name, opt.model_name)): os.makedirs(
    os.path.join(opt.checkpoints_dir, opt.exp_name, opt.model_name))

#-------------------------------log----------------------------------------
# 1. 确保保存目录存在
save_dir = os.path.join(opt.checkpoints_dir, opt.exp_name, opt.model_name)
if not os.path.exists(save_dir):
    os.makedirs(save_dir)
# 2. [关键] 启动日志记录
setup_logging(save_dir, log_name='training_student.log')
# 3. 记录一下当前的配置参数
logging.info(f"Starting training with options: {opt}")
#-------------------------------log----------------------------------------
### 2. Initializes Data
ignore_missing_histype = 1 if 'grad' in opt.task else 0
# [修改 2] 增加对 CT 缺失数据的判断逻辑
ignore_missing_ct = 1 if 'ct' in opt.mode else 0

use_patch, roi_dir = ('_patch_', 'all_st_patches_512') if opt.use_vgg_features else ('_', 'all_st')
use_rnaseq = '_rnaseq' if opt.use_rnaseq else ''

# [修改 3] 使用通用的 dataset_pkl 参数加载数据，移除旧的硬编码逻辑
data_cv_path = os.path.join(opt.dataroot, opt.dataset_pkl)
print(f"Loading Main Dataset from: {data_cv_path}")
logging.info(f"Loading Main Dataset from: {data_cv_path}")

if not os.path.exists(data_cv_path):
    raise FileNotFoundError(f"找不到数据集文件: {data_cv_path}")

data_cv = pickle.load(open(data_cv_path, 'rb'))
data_cv_splits = data_cv['cv_splits']
# ================= [新增/修改] 自动检测并修正 label_dim =================
# 获取所有训练数据的标签来确定最大类别索引
all_labels = []
for k, v in data_cv_splits.items():
    if 'train' in v:
        all_labels.extend(v['train']['g'])

max_label = int(np.max(all_labels))
actual_num_classes = max_label + 1

print(f"\n[Auto-Config] 数据集最大标签为: {max_label}")
print(f"[Auto-Config] 实际类别数量应为: {actual_num_classes}")
logging.info("[Auto-Config] 数据集最大标签为: %d，实际类别数量应为: %d", max_label, actual_num_classes)
if opt.label_dim < actual_num_classes:
    print(f"[Warning] opt.label_dim ({opt.label_dim}) 小于实际类别数，正在强制修正为 {actual_num_classes}...")
    opt.label_dim = actual_num_classes
# ======================================================================

# [修改 4] 初始化结果容器 (区分 Path 和 CT)
results = []
# --- Pathology Containers ---
rocauc_path_all, ap_path_all, f1_micro_path_all, f1_gradeIV_path_all = [], [], [], []
best_auc_path_all, best_ap_path_all, best_f1_path_all, best_f1_gradeIV_path_all = [], [], [], []
avg_auc_path_all, avg_ap_path_all, avg_f1_path_all, avg_f1_gradeIV_path_all = [], [], [], []

# --- CT Containers (新增) ---
rocauc_ct_all, ap_ct_all, f1_micro_ct_all, f1_gradeIV_ct_all = [], [], [], []
best_auc_ct_all, best_ap_ct_all, best_f1_ct_all, best_f1_gradeIV_ct_all = [], [], [], []
avg_auc_ct_all, avg_ap_ct_all, avg_f1_ct_all, avg_f1_gradeIV_ct_all = [], [], [], []

### 读取裁剪之后的 patches (用于测试)
data_cv_path_patches = os.path.join(opt.dataroot, opt.dataset_patches_pkl)
print(f"Loading Patches Dataset from: {data_cv_path_patches}")

data_cv_splits_patches = None
if os.path.exists(data_cv_path_patches):
    data_cv_patches = pickle.load(open(data_cv_path_patches, 'rb'))
    data_cv_splits_patches = data_cv_patches['cv_splits']
else:
    print("Warning: Patch dataset not found. Using None for patch loader.")

### 3. Sets-Up Main Loop
for k, data in data_cv_splits.items():
    if k > 0:
        print("*******************************************")
        print("************** SPLIT (%d/%d) **************" % (k, len(data_cv_splits.items())))
        print("*******************************************")

        if os.path.exists(os.path.join(opt.checkpoints_dir, opt.exp_name, opt.model_name,
                                       '%s_%d_patch_pred_train.pkl' % (opt.model_name, k))):
            print("Train-Test Split already made. The model will be overwritten")

        # [修改 5] 使用新的 CT+WSI loader
        train_loader, test_loader, n_data = ct_wsi_dataloader(opt, data)

        test_loader_patches = None
        if data_cv_splits_patches is not None:
            data_patches = data_cv_splits_patches[k]
            test_loader_patches = ct_wsi_patches_dataloader(opt, data_patches)

        ### 3.1 Trains Model
        # train 函数内部会根据 opt.mode 决定创建 CT 模型还是 Path 模型
        fix_model, model, optimizer, metric_logger, best_test_metrics, avg_test_metrics = train(
            opt, train_loader, n_data, test_loader, test_loader_patches, device, k)

        ### 3.2 Evalutes Train + Test Error
        loss_test, cindex_test, pvalue_test, _, grad_acc_test, all_grad_metrics, pred_test, _, _ = test(
            opt, fix_model, model, test_loader_patches if test_loader_patches else test_loader, device)

        if opt.task == 'surv':
            print("[Final] Apply model to testing set: C-Index: %.10f, P-Value: %.10e" % (cindex_test, pvalue_test))
            results.append(cindex_test)

        elif opt.task == 'grad':
            print("[Final] Apply model to testing set: Loss: %.10f, Acc: %.4f" % (loss_test, grad_acc_test))
            logging.info("[Final] Apply model to testing set: Loss: %.10f, Acc: %.4f" % (loss_test, grad_acc_test))
            results.append(grad_acc_test)

            # [修改 6] 解包指标 (test函数返回当前单模态Student的4个指标)
            [rocauc_s, ap_s, f1_micro_s, f1_gradeIV_s] = all_grad_metrics
            [best_auc_s, best_ap_s, best_f1_s, best_f1_gradeIV_s] = best_test_metrics
            [avg_auc_s, avg_ap_s, avg_f1_s, avg_f1_gradeIV_s] = avg_test_metrics

            # [修改 7] 根据 Mode 存入不同的容器
            if 'ct' in opt.mode and 'fusion' not in opt.mode:
                # === CT Branch ===
                rocauc_ct_all.append(rocauc_s);
                ap_ct_all.append(ap_s)
                f1_micro_ct_all.append(f1_micro_s);
                f1_gradeIV_ct_all.append(f1_gradeIV_s)

                best_auc_ct_all.append(best_auc_s);
                best_ap_ct_all.append(best_ap_s)
                best_f1_ct_all.append(best_f1_s);
                best_f1_gradeIV_ct_all.append(best_f1_gradeIV_s)

                avg_auc_ct_all.append(avg_auc_s);
                avg_ap_ct_all.append(avg_ap_s)
                avg_f1_ct_all.append(avg_f1_s);
                avg_f1_gradeIV_ct_all.append(avg_f1_gradeIV_s)

            else:
                # === Path Branch ===
                rocauc_path_all.append(rocauc_s);
                ap_path_all.append(ap_s)
                f1_micro_path_all.append(f1_micro_s);
                f1_gradeIV_path_all.append(f1_gradeIV_s)

                best_auc_path_all.append(best_auc_s);
                best_ap_path_all.append(best_ap_s)
                best_f1_path_all.append(best_f1_s);
                best_f1_gradeIV_path_all.append(best_f1_gradeIV_s)

                avg_auc_path_all.append(avg_auc_s);
                avg_ap_path_all.append(avg_ap_s)
                avg_f1_path_all.append(avg_f1_s);
                avg_f1_gradeIV_path_all.append(avg_f1_gradeIV_s)

        ### 3.3 Saves Model
        if len(opt.gpu_ids) > 0 and torch.cuda.is_available():
            model_state_dict = model.module.cpu().state_dict()
        else:
            model_state_dict = model.cpu().state_dict()

        save_path = os.path.join(opt.checkpoints_dir, opt.exp_name, opt.model_name, '%s_%d.pt' % (opt.model_name, k))
        torch.save({
            'split': k,
            'opt': opt,
            'epoch': opt.niter + opt.niter_decay,
            'data': data,
            'model_state_dict': model_state_dict,
            'optimizer_state_dict': optimizer.state_dict(),
            'metrics': metric_logger},
            save_path)

        print("saving the model at:", save_path)
        logging.info(f"saving the model at:{save_path}")

        # pickle.dump(pred_test, open(os.path.join(opt.checkpoints_dir, opt.exp_name, opt.model_name, '%s_%d%spred_test.pkl' % (opt.model_name, k, use_patch)), 'wb'))

        if opt.task == 'surv':
            print('Accuracy:', results)
            print("Average:", np.array(results).mean())

        elif opt.task == 'grad':
            # [修改 8] 动态打印不同模态的指标

            if 'ct' in opt.mode and 'fusion' not in opt.mode:
                modality_name = "CT"
                # 指向 CT 的数据列表
                curr_roc = rocauc_ct_all
                curr_ap = ap_ct_all
                curr_f1 = f1_micro_ct_all
                curr_g4 = f1_gradeIV_ct_all
                curr_avg_auc = avg_auc_ct_all
                curr_avg_ap = avg_ap_ct_all
                curr_avg_f1 = avg_f1_ct_all
                curr_avg_g4 = avg_f1_gradeIV_ct_all
                curr_best_auc = best_auc_ct_all
                curr_best_ap = best_ap_ct_all
                curr_best_f1 = best_f1_ct_all
                curr_best_g4 = best_f1_gradeIV_ct_all
            else:
                modality_name = "Pathology"
                # 指向 Path 的数据列表
                curr_roc = rocauc_path_all
                curr_ap = ap_path_all
                curr_f1 = f1_micro_path_all
                curr_g4 = f1_gradeIV_path_all
                curr_avg_auc = avg_auc_path_all
                curr_avg_ap = avg_ap_path_all
                curr_avg_f1 = avg_f1_path_all
                curr_avg_g4 = avg_f1_gradeIV_path_all
                curr_best_auc = best_auc_path_all
                curr_best_ap = best_ap_path_all
                curr_best_f1 = best_f1_path_all
                curr_best_g4 = best_f1_gradeIV_path_all

            print(f"\n=== [{modality_name} CNN Student Results] ===")
            logging.info(f"\n=== [{modality_name} CNN Student Results] ===")

            print("[%s Final] AUC: %.4f +/- %.4f, AP: %.4f +/- %.4f, F1: %.4f +/- %.4f, GradeIV: %.4f +/- %.4f" % (
                modality_name,
                np.array(curr_roc).mean(), np.array(curr_roc).std(),
                np.array(curr_ap).mean(), np.array(curr_ap).std(),
                np.array(curr_f1).mean(), np.array(curr_f1).std(),
                np.array(curr_g4).mean(), np.array(curr_g4).std()))

            print("[%s Last3Avg] AUC: %.4f +/- %.4f, AP: %.4f +/- %.4f, F1: %.4f +/- %.4f, GradeIV: %.4f +/- %.4f" % (
                modality_name,
                np.array(curr_avg_auc).mean(), np.array(curr_avg_auc).std(),
                np.array(curr_avg_ap).mean(), np.array(curr_avg_ap).std(),
                np.array(curr_avg_f1).mean(), np.array(curr_avg_f1).std(),
                np.array(curr_avg_g4).mean(), np.array(curr_avg_g4).std()))

            print("[%s Best] AUC: %.4f +/- %.4f, AP: %.4f +/- %.4f, F1: %.4f +/- %.4f, GradeIV: %.4f +/- %.4f" % (
                modality_name,
                np.array(curr_best_auc).mean(), np.array(curr_best_auc).std(),
                np.array(curr_best_ap).mean(), np.array(curr_best_ap).std(),
                np.array(curr_best_f1).mean(), np.array(curr_best_f1).std(),
                np.array(curr_best_g4).mean(), np.array(curr_best_g4).std()))

            logging.info("[%s Final] AUC: %.4f +/- %.4f, AP: %.4f +/- %.4f, F1: %.4f +/- %.4f, GradeIV: %.4f +/- %.4f" % (
                modality_name,
                np.array(curr_roc).mean(), np.array(curr_roc).std(),
                np.array(curr_ap).mean(), np.array(curr_ap).std(),
                np.array(curr_f1).mean(), np.array(curr_f1).std(),
                np.array(curr_g4).mean(), np.array(curr_g4).std()))

            logging.info("[%s Last3Avg] AUC: %.4f +/- %.4f, AP: %.4f +/- %.4f, F1: %.4f +/- %.4f, GradeIV: %.4f +/- %.4f" % (
                modality_name,
                np.array(curr_avg_auc).mean(), np.array(curr_avg_auc).std(),
                np.array(curr_avg_ap).mean(), np.array(curr_avg_ap).std(),
                np.array(curr_avg_f1).mean(), np.array(curr_avg_f1).std(),
                np.array(curr_avg_g4).mean(), np.array(curr_avg_g4).std()))

            logging.info("[%s Best] AUC: %.4f +/- %.4f, AP: %.4f +/- %.4f, F1: %.4f +/- %.4f, GradeIV: %.4f +/- %.4f" % (
                modality_name,
                np.array(curr_best_auc).mean(), np.array(curr_best_auc).std(),
                np.array(curr_best_ap).mean(), np.array(curr_best_ap).std(),
                np.array(curr_best_f1).mean(), np.array(curr_best_f1).std(),
                np.array(curr_best_g4).mean(), np.array(curr_best_g4).std()))