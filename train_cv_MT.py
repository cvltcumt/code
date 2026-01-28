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
try:
    from data_loaders_MT import ct_wsi_dataloader
except ImportError:
    from data_loaders_MT import ct_wsi_dataloader

    # 这里的别名主要防止 Import 错误，但如果真实逻辑不同，建议显式定义
    ct_wsi_patches_dataloader = ct_wsi_dataloader

from options import parse_args
from train_test_tSVD import train, test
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
setup_logging(save_dir, log_name='training_teacher.log')
# 3. 记录一下当前的配置参数
logging.info(f"Starting training with options: {opt}")
#-------------------------------log----------------------------------------
### 2. Initializes Data
# ignore_missing_histype = 1 if 'grad' in opt.task else 0
# ignore_missing_ct = 1 if 'ct' in opt.mode else 0

use_patch, roi_dir = ('_patch_', 'all_st_patches_512') if opt.use_vgg_features else ('_', 'all_st')
# use_rnaseq = '_rnaseq' if opt.use_rnaseq else ''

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
logging.info(f"\n[Auto-Config] 数据集最大标签为: {max_label},[Auto-Config] 实际类别数量应为: {actual_num_classes}")
if opt.label_dim < actual_num_classes:
    print(f"[Warning] opt.label_dim ({opt.label_dim}) 小于实际类别数，正在强制修正为 {actual_num_classes}...")
    opt.label_dim = actual_num_classes
# ======================================================================

# 结果容器
results, results_path, results_ct = [], [], []
rocauc_fuse_all, ap_fuse_all, f1_micro_fuse_all, f1_gradeIV_fuse_all = [], [], [], []
rocauc_path_all, ap_path_all, f1_micro_path_all, f1_gradeIV_path_all = [], [], [], []
rocauc_ct_all, ap_ct_all, f1_micro_ct_all, f1_gradeIV_ct_all = [], [], [], []

# --- 加载 Patch 数据集 (可选) ---
# data_cv_path_patches = os.path.join(opt.dataroot, opt.dataset_patches_pkl)
data_cv_path_patches = os.path.join(opt.dataroot, opt.dataset_patches_pkl)
print(f"Loading Patches Dataset from: {data_cv_path_patches}")
logging.info(f"Loading Patches Dataset from: {data_cv_path_patches}")
data_cv_splits_patches = None  # 初始化以防报错

if os.path.exists(data_cv_path_patches):
    data_cv_patches = pickle.load(open(data_cv_path_patches, 'rb'))
    data_cv_splits_patches = data_cv_patches['cv_splits']
else:
    print("Warning: Patch dataset not found. Testing will proceed without patch-level logic (passing None).")

### 3. Sets-Up Main Loop
for k, data in data_cv_splits.items():
    if k > 0:
        print("*******************************************")
        print("************** SPLIT (%d/%d) **************" % (k, len(data_cv_splits.items())))
        print("*******************************************")

        logging.info("*******************************************")
        logging.info("************** SPLIT (%d/%d) **************" % (k, len(data_cv_splits.items())))
        logging.info("*******************************************")

        if os.path.exists(os.path.join(opt.checkpoints_dir, opt.exp_name, opt.model_name,
                                       '%s_%d_patch_pred_train.pkl' % (opt.model_name, k))):
            print("Train-Test Split already made. The model will be overwritten")

        # 加载训练数据
        train_loader, test_loader, n_data = ct_wsi_dataloader(opt, data)

        # 加载 Patch 数据 (如果有)
        test_loader_patches = None
        # if data_cv_splits_patches is not None:
        #     data_patches = data_cv_splits_patches[k]
        #     test_loader_patches = ct_wsi_patches_dataloader(opt, data_patches)

        ### 3.1 Trains Model
        module_list, model, ema_model, optimizer, metric_logger = train(
            opt, train_loader, n_data, test_loader, test_loader_patches, device, k)

        ### 3.2 Evalutes Train + Test Error
        loss_test, _, _, _, cindex_test, cindex_test_path, cindex_test_ct, pvalue_test, surv_acc_test, grad_acc_test, \
        grad_path_test, grad_ct_test, all_grad_metrics, pred_test, grads_test, feats_test = test(opt, module_list,
                                                                                                 model, test_loader,
                                                                                                 device)
        # loss_test: 测试集上的总Loss
        # _, _, _, (下划线): 占位符。表示test函数返回了这些值（可能是分项Loss），但你在主循环中不需要打印或记录它们，所以用_忽略掉。
        # cindex_... / pvalue_test: 生存分析相关的指标（如果任务是surv）。
        # grad_acc_test: 融合分支的分类准确率。
        # grad_path_test, grad_ct_test: 单模态分支的分类准确率。
        # all_grad_metrics: 一个列表，包含AUC, F1, AP等详细指标。
        # pred_test: 模型对测试集所有样本的预测值（Logits或概率）。
        # grads_test: 梯度信息（如果开启了return_grad，用于可视化热力图）。
        # feats_test: 模型提取的特征向量（用于画t - SNE其他分析）。

        # 记录结果 (Surv)
        if opt.task == 'surv':
            print("[Final] Apply model to testing set: C-Index: %.10f, pathology: %.10f, CT: %.10f, \
                P-Value: %.10e" % (cindex_test, cindex_test_path, cindex_test_ct, pvalue_test))
            logging.info(
                "[Final] Apply model to testing set: C-Index: %.10f, P-Value: %.10e" % (cindex_test, pvalue_test))
            results.append(cindex_test)
            results_path.append(cindex_test_path)
            results_ct.append(cindex_test_ct)

        # 记录结果 (Grad)
        elif opt.task == 'grad':
            print(f"DEBUG: all_grad_metrics length: {len(all_grad_metrics)}")  # 调试打印
            logging.info(f"DEBUG: all_grad_metrics length: {len(all_grad_metrics)}")

            # 情况 A: Teacher/Fusion 模式 (返回12个指标: Fuse, Path, CT)
            if len(all_grad_metrics) == 12:
                # Fuse (0-3)
                rocauc_fuse_all.append(all_grad_metrics[0])
                ap_fuse_all.append(all_grad_metrics[1])
                f1_micro_fuse_all.append(all_grad_metrics[2])
                f1_gradeIV_fuse_all.append(all_grad_metrics[3])

                # Path (4-7)
                rocauc_path_all.append(all_grad_metrics[4])
                ap_path_all.append(all_grad_metrics[5])
                f1_micro_path_all.append(all_grad_metrics[6])
                f1_gradeIV_path_all.append(all_grad_metrics[7])

                # CT (8-11)
                rocauc_ct_all.append(all_grad_metrics[8])
                ap_ct_all.append(all_grad_metrics[9])
                f1_micro_ct_all.append(all_grad_metrics[10])
                f1_gradeIV_ct_all.append(all_grad_metrics[11])

            # 情况 B: Student 模式 (返回4个指标)
            elif len(all_grad_metrics) == 4:
                # 只有一组指标，需要判断是 CT 还是 Path
                [roc, ap, f1_mic, f1_mac] = all_grad_metrics

                if 'ct' in opt.mode and 'fusion' not in opt.mode:
                    rocauc_ct_all.append(roc)
                    ap_ct_all.append(ap)
                    f1_micro_ct_all.append(f1_mic)
                    f1_gradeIV_ct_all.append(f1_mac)
                else:
                    rocauc_path_all.append(roc)
                    ap_path_all.append(ap)
                    f1_micro_path_all.append(f1_mic)
                    f1_gradeIV_path_all.append(f1_mac)

            else:
                print("Warning: Unexpected metrics length, skipping record.")

            print("[Final] Apply model to testing set: Loss: %.10f, fused Acc: %.4f, pathology: %.4f, CT: %.4f" % (
                loss_test, grad_acc_test, grad_path_test, grad_ct_test))
            logging.info("[Final] Apply model to testing set: Loss: %.10f, fused Acc: %.4f, pathology: %.4f, CT: %.4f" % (
                loss_test, grad_acc_test, grad_path_test, grad_ct_test))
            logging.info("[Final] Apply model to testing set: Loss: %.10f, Acc: %.4f" % (loss_test, grad_acc_test))
            results.append(grad_acc_test)
            results_path.append(grad_path_test)
            results_ct.append(grad_ct_test)

            [rocauc_fuse, ap_fuse, f1_micro_fuse, f1_gradeIV_fuse, rocauc_path, ap_path, f1_micro_path, \
             f1_gradeIV_path, rocauc_ct, ap_ct, f1_micro_ct, f1_gradeIV_ct] = all_grad_metrics

            rocauc_fuse_all.append(rocauc_fuse)
            ap_fuse_all.append(ap_fuse)
            f1_micro_fuse_all.append(f1_micro_fuse)
            f1_gradeIV_fuse_all.append(f1_gradeIV_fuse)

            rocauc_path_all.append(rocauc_path)
            ap_path_all.append(ap_path)
            f1_micro_path_all.append(f1_micro_path)
            f1_gradeIV_path_all.append(f1_gradeIV_path)

            rocauc_ct_all.append(rocauc_ct)
            ap_ct_all.append(ap_ct)
            f1_micro_ct_all.append(f1_micro_ct)
            f1_gradeIV_ct_all.append(f1_gradeIV_ct)

        ### 3.3 Saves Model
        if len(opt.gpu_ids) > 0 and torch.cuda.is_available():
            model_state_dict = model.module.cpu().state_dict()
            ema_model_state_dict = ema_model.module.cpu().state_dict()
        else:
            model_state_dict = model.cpu().state_dict()
            ema_model_state_dict = ema_model.cpu().state_dict()

        save_path = os.path.join(opt.checkpoints_dir, opt.exp_name, opt.model_name, '%s_%d.pt' % (opt.model_name, k))
        torch.save({
            'split': k,
            'opt': opt,
            'epoch': opt.niter + opt.niter_decay,
            'data': data,
            'model_state_dict': model_state_dict,
            'ema_model_state_dict': ema_model_state_dict,
            'optimizer_state_dict': optimizer.state_dict(),
            'metrics': metric_logger},
            save_path)

        print("saving the model at:", save_path)

        # 保存预测
        pickle.dump(pred_test, open(os.path.join(opt.checkpoints_dir, opt.exp_name, opt.model_name,
                                                 '%s_%d%spred_test.pkl' % (opt.model_name, k, use_patch)), 'wb'))

        # 打印平均结果
        if opt.task == 'surv':
            print('Fusion Results:', results)
            print("Average:", np.array(results).mean())
            print('Pathology Results:', results_path)
            print("Average:", np.array(results_path).mean())
            print('CT Results:', results_ct)
            print("Average:", np.array(results_ct).mean())

        elif opt.task == 'grad':
            print("[CT+WSI Fuse] AUC: %.4f, AP: %.4f, F1_score: %.4f, F1_GradeIV: %.4f" % (
                np.array(rocauc_fuse_all).mean(), \
                np.array(ap_fuse_all).mean(), np.array(f1_micro_fuse_all).mean(), np.array(f1_gradeIV_fuse_all).mean()))
            print("[Pathology CNN] AUC: %.4f, AP: %.4f, F1_score: %.4f, F1_GradeIV: %.4f" % (
                np.array(rocauc_path_all).mean(), \
                np.array(ap_path_all).mean(), np.array(f1_micro_path_all).mean(), np.array(f1_gradeIV_path_all).mean()))
            print("[CT CNN] AUC: %.4f, AP: %.4f, F1_score: %.4f, F1_GradeIV: %.4f" % (
                np.array(rocauc_ct_all).mean(), \
                np.array(ap_ct_all).mean(), np.array(f1_micro_ct_all).mean(), np.array(f1_gradeIV_ct_all).mean()))

            logging.info("[CT+WSI Fuse] AUC: %.4f, AP: %.4f, F1_score: %.4f, F1_GradeIV: %.4f" % (
                np.array(rocauc_fuse_all).mean(), \
                np.array(ap_fuse_all).mean(), np.array(f1_micro_fuse_all).mean(), np.array(f1_gradeIV_fuse_all).mean()))
            logging.info("[Pathology CNN] AUC: %.4f, AP: %.4f, F1_score: %.4f, F1_GradeIV: %.4f" % (
                np.array(rocauc_path_all).mean(), \
                np.array(ap_path_all).mean(), np.array(f1_micro_path_all).mean(), np.array(f1_gradeIV_path_all).mean()))
            logging.info("[CT CNN] AUC: %.4f, AP: %.4f, F1_score: %.4f, F1_GradeIV: %.4f" % (
                np.array(rocauc_ct_all).mean(), \
                np.array(ap_ct_all).mean(), np.array(f1_micro_ct_all).mean(), np.array(f1_gradeIV_ct_all).mean()))

    # 保存最终统计结果
    pickle.dump(results,
                open(os.path.join(opt.checkpoints_dir, opt.exp_name, opt.model_name, '%s_results.pkl' % opt.model_name),
                     'wb'))