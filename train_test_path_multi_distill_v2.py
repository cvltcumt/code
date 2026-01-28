"""
Author: Xing Xiaohan 
Date: 2022/12/17
Modified: Assistant
Date: 2025/12/05
Description:
从 multimodal Teacher (WSI+CT) 蒸馏知识到 unimodal Student (WSI 或 CT).
包含完整的日志记录和曲线绘制功能。
"""

from functools import reduce
import random
import re
from torch.nn.modules import module
from tqdm import tqdm
import numpy as np
import torch
import torch.nn as nn
import torch.backends.cudnn as cudnn
import torch.nn.functional as F
from torch.autograd import Variable
from torch.utils.data import RandomSampler
from sklearn.preprocessing import LabelBinarizer
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score, recall_score, confusion_matrix

# --- 日志和绘图库 ---
import logging
import matplotlib.pyplot as plt
import os
import pickle
import pdb

# --- 自定义模块 (保持不变) ---
from CL_utils.CRD_criterion_v3 import CRDLoss
from CL_utils.KD_losses import pred_KD_loss, SP_loss
from CL_utils.optimization import find_optimal_svm

from distiller_zoo import DistillKL, HintLoss, Attention, Similarity, Correlation, VIDLoss, RKDLoss
from distiller_zoo import PKT, ABLoss, FactorTransfer, KDSVD, FSP, NSTLoss, GNNLoss, feats_KL

from networks_new import define_net, define_reg, define_optimizer, define_scheduler
from utils import CoxLoss, CIndex_lifeline, cox_log_rank, accuracy_cox, count_parameters, sigmoid_rampup


# ==========================================
# [新增] Helper Function: 配置 Logger
# ==========================================
def get_logger(filename, verbosity=1, name=None):
    level_dict = {0: logging.DEBUG, 1: logging.INFO, 2: logging.WARNING}
    formatter = logging.Formatter(
        "[%(asctime)s][%(filename)s][line:%(lineno)d][%(levelname)s] %(message)s"
    )
    logger = logging.getLogger(name)
    logger.setLevel(level_dict[verbosity])

    # 清除旧的 handler 防止重复打印
    if logger.hasHandlers():
        logger.handlers.clear()

    # 文件处理器 (写入 log 文件)
    fh = logging.FileHandler(filename, "w")
    fh.setFormatter(formatter)
    logger.addHandler(fh)

    # 流处理器 (输出到控制台)
    sh = logging.StreamHandler()
    sh.setFormatter(formatter)
    logger.addHandler(sh)

    return logger

# ==========================================
# [新增] Helper Function: 绘制并保存曲线
# ==========================================
def draw_curves(metric_logger, save_dir, task='grad'):
    try:
        if not os.path.exists(save_dir):
            os.makedirs(save_dir)

        epochs = range(1, len(metric_logger['train']['loss']) + 1)

        # 1. 绘制 Loss 曲线
        plt.figure()
        plt.plot(epochs, metric_logger['train']['loss'], label='Train Loss')
        plt.plot(epochs, metric_logger['test']['loss'], label='Test Loss')
        plt.title('Loss Curve')
        plt.xlabel('Epochs')
        plt.ylabel('Loss')
        plt.legend()
        plt.grid(True)
        plt.savefig(os.path.join(save_dir, 'loss_curve.png'))
        plt.close()

        # 2. 绘制 Accuracy 曲线 (Grad任务) 或 C-Index (Surv任务)
        plt.figure()
        if task == 'grad':
            if len(metric_logger['train']['grad_acc']) > 0:
                plt.plot(epochs, metric_logger['train']['grad_acc'], label='Train Acc')
                plt.plot(epochs, metric_logger['test']['grad_acc'], label='Test Acc')
                plt.ylabel('Accuracy')
        elif task == 'surv':
             if len(metric_logger['train']['cindex']) > 0:
                plt.plot(epochs, metric_logger['train']['cindex'], label='Train C-Index')
                plt.plot(epochs, metric_logger['test']['cindex'], label='Test C-Index')
                plt.ylabel('C-Index')

        plt.title('Metric Curve')
        plt.xlabel('Epochs')
        plt.legend()
        plt.grid(True)
        plt.savefig(os.path.join(save_dir, 'metric_curve.png'))
        plt.close()
        print(f"Curves saved to {save_dir}")

    except Exception as e:
        print(f"Error drawing curves: {e}")


# ==========================================
# Existing Helper Functions
# ==========================================
def update_ema_variables(model, ema_model, alpha, global_step):
    # Use the true average until the exponential average is more correct
    alpha = min(1 - 1 / (global_step + 1), alpha)
    for ema_param, param in zip(ema_model.parameters(), model.parameters()):
        ema_param.data.mul_(alpha).add_(1 - alpha, param.data)


def GK_refine(optimizer, main_loss, loss_t_list, model_s):
    loss_t_list.append(main_loss)
    grads = []
    for obj in loss_t_list:
        optimizer.zero_grad(set_to_none=True)
        obj.backward(retain_graph=True)
        grad = []
        num_params = 0
        for name, param in model_s.named_parameters():
            if param.grad is not None:
                if 'fc_new2' not in name:
                    num_params += 1
                    grad.append(param.grad.clone())
        flatten_grad = torch.cat([g.flatten() for g in grad])
        grads.append(flatten_grad)

    losses_div_tensor = torch.stack(loss_t_list) ##[5, 1]
    all_grads = torch.stack(grads).view(len(grads), -1) ##[5, d]
    grads_norm = torch.norm(all_grads, p=2, dim=1, keepdim=True)
    grads_relation = torch.matmul(all_grads, all_grads.T)/torch.matmul(grads_norm, grads_norm.T)
    scale = torch.sum(grads_relation, dim=1)

    total_KD_loss = torch.dot(scale.cuda()[:-1], losses_div_tensor.cuda()[:-1])

    return scale, total_KD_loss


def momentum_AEKD_loss(opt, optimizer, main_loss, feat_s, loss_t_list, mo_scale):
    grads = []
    feat_s.register_hook(lambda grad: grads.append(
        Variable(grad.data.clone(), requires_grad=False)))

    for loss_t in loss_t_list:
        optimizer.zero_grad()
        loss_t.backward(retain_graph=True)

    if opt.CE_grads:
        optimizer.zero_grad()
        main_loss.backward(retain_graph=True)

    losses_div_tensor = torch.stack(loss_t_list)
    all_grads = torch.stack(grads).view(len(grads), -1)
    grads_norm = torch.norm(all_grads, p=2, dim=1, keepdim=True)
    grads_relation = torch.matmul(all_grads, all_grads.T)/torch.matmul(grads_norm, grads_norm.T)
    if opt.grads_thresh == "True":
        grads_relation = torch.where(grads_relation>opt.thresh, 1.0, 0.0)
    scale = torch.sum(grads_relation, dim=1)

    if mo_scale is None:
        mo_scale = scale
    else:
        mo_scale = opt.grads_m * mo_scale + (1-opt.grads_m)*scale

    if torch.cuda.is_available():
        mo_scale = mo_scale.cuda()
        losses_div_tensor.cuda()

    total_KD_loss = torch.dot(mo_scale[:-1], losses_div_tensor)

    return mo_scale, total_KD_loss


def AEKD_loss(opt, optimizer, main_loss, feat_s, loss_t_list):
    grads = []
    feat_s.register_hook(lambda grad: grads.append(
        Variable(grad.data.clone(), requires_grad=False)))

    for loss_t in loss_t_list:
        optimizer.zero_grad()
        loss_t.backward(retain_graph=True)

    if opt.CE_grads:
        optimizer.zero_grad()
        main_loss.backward(retain_graph=True)

    losses_div_tensor = torch.stack(loss_t_list)
    all_grads = torch.stack(grads).view(len(grads), -1)
    grads_norm = torch.norm(all_grads, p=2, dim=1, keepdim=True)
    grads_relation = torch.matmul(all_grads, all_grads.T)/torch.matmul(grads_norm, grads_norm.T)
    scale = torch.sum(grads_relation, dim=1)

    if torch.cuda.is_available():
        scale = scale.cuda()
        losses_div_tensor.cuda()

    total_KD_loss = torch.dot(scale[:-1], losses_div_tensor)

    return scale, total_KD_loss


def AEKD_loss_v2(opt, optimizer, main_loss, feat_s, KD_loss_list):
    grads = []
    feat_s.register_hook(lambda grad: grads.append(
        Variable(grad.data.clone(), requires_grad=False)))

    if opt.sample_KD == "True":
        loss_t_list = [torch.sum(KD_loss_list[i])/opt.batch_size for i in range(len(KD_loss_list))]
    else:
        loss_t_list = KD_loss_list

    for loss_t in loss_t_list:
        optimizer.zero_grad()
        loss_t.backward(retain_graph=True)

    if opt.CE_grads:
        optimizer.zero_grad()
        main_loss.backward(retain_graph=True)

    if opt.sample_KD == "True":
        grads_all = torch.permute(torch.stack(grads), (1,0,2))
        grads_norm = torch.norm(grads_all, p=2, dim=2, keepdim=True)
        KD_loss_grads, CE_loss_grads = grads_all[:,:-1,:], torch.unsqueeze(grads_all[:,-1,:], 2)
        KD_loss_grads_norm, CE_loss_grads_norm = grads_norm[:,:-1,:], torch.unsqueeze(grads_norm[:,-1,:], 2)

    else:
        grads_all = torch.reshape(torch.stack(grads), (len(grads), -1))
        grads_norm = torch.norm(grads_all, p=2, dim=1, keepdim=True)
        KD_loss_grads, CE_loss_grads = grads_all[:-1], torch.unsqueeze(grads_all[-1], 1)
        KD_loss_grads_norm, CE_loss_grads_norm = grads_norm[:-1], torch.unsqueeze(grads_norm[-1], 1)

    grads_similarity = torch.matmul(KD_loss_grads, CE_loss_grads)
    grads_similarity = torch.squeeze(grads_similarity/torch.matmul(KD_loss_grads_norm, CE_loss_grads_norm))
    scale = torch.where(grads_similarity > 0, 1.0, 0.0)

    losses_div_tensor = torch.stack(KD_loss_list).T

    if torch.cuda.is_available():
        scale = scale.cuda()
        losses_div_tensor.cuda()

    if opt.sample_KD == "True":
        total_KD_loss = torch.sum(torch.multiply(scale, losses_div_tensor))/opt.batch_size
    else:
        total_KD_loss = torch.sum(torch.multiply(scale, losses_div_tensor))

    return total_KD_loss


# ==========================================
# Main Train Function
# ==========================================
def train(opt, train_loader, n_data, test_loader, test_loader_patches, device, k):
    cudnn.deterministic = True
    seed = 2019
    torch.cuda.manual_seed_all(seed)
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)

    # [新增] 配置 Logger
    log_dir = os.path.join(opt.checkpoints_dir, opt.exp_name, opt.model_name)
    if not os.path.exists(log_dir):
        os.makedirs(log_dir)
    logger = get_logger(os.path.join(log_dir, f'train_distill_log_split_{k}.log'))
    logger.info(f"Start Distillation Training Split {k}...")

    def get_current_consistency_weight(epoch):
        return sigmoid_rampup(epoch, opt.consistency_rampup)

    ### 1. Load Pretrained Teacher Model (Fusion Model)
    load_path = os.path.join(opt.checkpoints_dir, opt.exp_name, opt.fixed_model, '%s_%d_best.pt' % (opt.fixed_model, k))
    model_ckpt = torch.load(load_path, map_location=device)
    model_state_dict = model_ckpt['model_state_dict']
    if hasattr(model_state_dict, '_metadata'): del model_state_dict._metadata

    original_mode = opt.mode
    opt.mode = "fusion"
    logger.info(f"Initializing Teacher Model as 'fusion' (temporarily overriding '{original_mode}')")
    fix_modal = define_net(opt,k)
    opt.mode = original_mode
    if isinstance(fix_modal, torch.nn.DataParallel): fix_model = fix_modal.module

    logger.info('Loading the Teacher model from %s' % load_path)
    fix_model.load_state_dict(model_state_dict)

    fix_model = torch.nn.DataParallel(fix_model).to(device)

    for param in fix_model.parameters():
        param.detach_()
        param.requires_grad = False

    ### 2. Create Student Model
    def create_model(ema=False):
        if 'ct' in opt.mode and 'fusion' not in opt.mode: # CT 单模态蒸馏
             model = define_net(opt, k, ct_only=True).cuda()
             logger.info("Creating CT Student Model")
        else: # 默认为 Path 单模态蒸馏
             model = define_net(opt, k, path_only=True).cuda()
             logger.info("Creating Path Student Model")

        if ema:
            for param in model.parameters():
                param.detach_()
        return model

    model = create_model()
    ema_model = create_model(ema=True)

    if torch.cuda.device_count() > 1:
        model = torch.nn.DataParallel(model)
        ema_model = torch.nn.DataParallel(ema_model)
    model = model.to(device)
    ema_model = ema_model.to(device)

    module_list = nn.ModuleList([])
    module_list.append(model)


    """不同类型的knowledge distillation"""
    criterion_div = DistillKL(opt.kd_T)
    if opt.distill == 'kd':
        criterion_kd = DistillKL(opt.kd_T)
    elif opt.distill == 'feats_KL':
        criterion_kd = feats_KL()
    elif opt.distill == 'crd':
        criterion_kd = CRDLoss(opt, n_data).to(device)
        module_list.append(criterion_kd.embed_s)
        module_list.append(criterion_kd.embed_t)

        criterion_kd_student = CRDLoss(opt, n_data).to(device)
        module_list.append(criterion_kd_student.embed_s)
        module_list.append(criterion_kd_student.embed_t)

    elif opt.distill == 'rkd':
        criterion_kd = RKDLoss()
    elif opt.distill == 'pkt':
        criterion_kd = PKT()
    elif opt.distill == 'similarity':
        criterion_kd = Similarity()
    elif opt.distill == 'hkd':
        opt.n_data = n_data
        criterion_kd = GNNLoss(opt)
        module_list.append(criterion_kd.embed_s)
        module_list.append(criterion_kd.embed_t)
        module_list.append(criterion_kd.gnn_s)
        module_list.append(criterion_kd.gnn_t)


    optimizer = define_optimizer(opt, module_list)
    scheduler = define_scheduler(opt, optimizer)

    logger.info(f"Activation Type: {opt.act_type}")
    logger.info(f"Optimizer Type: {opt.optimizer_type}")
    logger.info(f"Regularization Type: {opt.reg_type}")

    metric_logger = {'train':{'loss':[], 'pvalue':[], 'cindex':[], 'surv_acc':[], 'grad_acc':[]},
                      'test':{'loss':[], 'pvalue':[], 'cindex':[], 'surv_acc':[], 'grad_acc':[]}}

    iter_num = opt.global_step

    best_acc = 0.0
    best_epoch = 0
    # 初始化 best_metrics 避免 UnboundLocalError
    best_metrics = [0.0, 0.0, 0.0, 0.0]
    avg_all_metrics = np.array([0.0, 0.0, 0.0, 0.0])
    scale = None

    for epoch in tqdm(range(opt.epoch_count, opt.niter+opt.niter_decay+1)):

        # logger.info(f"learning rate: {scheduler.get_lr()}")
        module_list.train()
        fix_model.train()

        risk_pred_all, risk_student_all, risk_ct_all = np.array([]), np.array([]), np.array([])
        censor_all, survtime_all = np.array([]), np.array([])
        loss_epoch, loss_fuse_epoch, loss_student_epoch = 0, 0, 0
        grad_acc_epoch, grad_student_epoch = 0, 0
        loss_cls_epoch, loss_div_epoch, loss_kd_epoch = 0, 0, 0
        loss_weights = np.array([0.0, 0.0, 0.0, 0.0, 0.0])

        for batch_idx, ((x_path, ema_x_path), (x_ct, ema_x_ct), _, censor, survtime, \
            grade, index, sample_idx) in enumerate(train_loader):

            censor = censor.to(device) if "surv" in opt.task else censor
            grade = grade.to(device) if "grad" in opt.task else grade

            is_ct_student = 'ct' in opt.mode and 'fusion' not in opt.mode

            if is_ct_student:
                input_s = {'x_path': x_ct.to(device)}
                input_s_ema = {'x_path': ema_x_ct.to(device)}
            else:
                input_s = {'x_path': x_path.to(device)}
                input_s_ema = {'x_path': ema_x_path.to(device)}

            input_t = {'x_path': x_path.to(device), 'x_ct': x_ct.to(device)}

            ### student model forward
            _, student_feat, logit_student, pred_student, _ = model(**input_s)

            ### self mean teacher model forward
            with torch.no_grad():
                _, ema_student_feat, ema_logit_student, ema_pred_student, _ = ema_model(**input_s_ema)

                # Teacher (Fusion) Forward
                fuse_feat, _, _, _, logits, pred, _, _, _, _, _ = fix_model(**input_t)

            loss_cox = CoxLoss(survtime, censor, pred_student, device) if opt.task == "surv" else 0
            loss_cls = F.nll_loss(pred_student, grade) if opt.task == "grad" else 0

            # --- Distillation Losses ---
            if opt.num_teachers == 2:
                loss_div1 = criterion_div(logit_student, logits[-1].detach()) # vs Fusion Teacher
                loss_div2 = criterion_div(logit_student, ema_logit_student.detach()) # vs Self EMA
                loss_div = loss_div1 + loss_div2
            elif opt.num_teachers == 1 and opt.which_teacher == "fuse":
                loss_div = criterion_div(logit_student, logits[-1].detach())
            elif opt.num_teachers == 1 and opt.which_teacher == "self_EMA":
                loss_div = criterion_div(logit_student, ema_logit_student.detach())

            # Feature Distillation
            if opt.distill == 'kd':
                loss_kd = 0
            elif opt.distill == 'feats_KL':
                loss_kd = criterion_kd(student_feat, fuse_feat.detach())
            elif opt.distill == 'crd':
                if opt.num_teachers == 2:
                    loss_kd1 = criterion_kd(epoch/opt.niter_decay, student_feat, fuse_feat.detach(), index.cuda(), sample_idx.cuda())
                    loss_kd2 = criterion_kd_student(epoch/opt.niter_decay, student_feat, ema_student_feat.detach(), index.cuda(), sample_idx.cuda())
                    loss_kd = loss_kd1 + loss_kd2
                elif opt.num_teachers == 1 and opt.which_teacher == "fuse":
                    loss_kd = criterion_kd(epoch/opt.niter_decay, student_feat, fuse_feat.detach(), index.cuda(), sample_idx.cuda())
                elif opt.num_teachers == 1 and opt.which_teacher == "self_EMA":
                    loss_kd = criterion_kd(epoch/opt.niter_decay, student_feat, ema_student_feat.detach(), index.cuda(), sample_idx.cuda())
            else:
                 loss_kd = criterion_kd(student_feat, fuse_feat.detach())

            # --- Weights Calculation (AEKD) ---
            if opt.num_teachers == 2:
                loss_div1 = opt.alpha * loss_div1
                loss_div2 = opt.alpha * loss_div2
                if opt.distill == 'crd':
                    loss_kd1 = opt.beta * loss_kd1
                    loss_kd2 = opt.beta * loss_kd2
                    KD_loss_list = [loss_div1, loss_div2, loss_kd1, loss_kd2]
                elif opt.distill == 'kd':
                    KD_loss_list = [loss_div1, loss_div2]

            if opt.assign_weights == "True":
                scale, loss_KD = momentum_AEKD_loss(opt, optimizer, loss_cls, student_feat, KD_loss_list, scale)
                loss_weights += scale.detach().cpu().numpy()
                if opt.grads_thresh == "False":
                    loss_KD = loss_KD * len(KD_loss_list)
            else:
                loss_KD = opt.alpha * loss_div + opt.beta * loss_kd


            loss_reg = define_reg(opt, model)
            loss = opt.lambda_cox * loss_cox + opt.lambda_nll * loss_cls + opt.lambda_reg * loss_reg + loss_KD

            loss_kd = opt.beta * loss_kd

            loss_epoch += loss.data.item()
            loss_cls_epoch += loss_cls.item()
            if loss_div > 0.0: loss_div_epoch += loss_div.item()
            if loss_kd > 0.0: loss_kd_epoch += loss_kd.item()

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            update_ema_variables(model, ema_model, opt.ema_decay, iter_num)
            iter_num = iter_num + 1

            if opt.task == "surv":
                risk_pred_all = np.concatenate((risk_pred_all, pred.detach().cpu().numpy().reshape(-1)))
                risk_student_all = np.concatenate((risk_student_all, pred_student.detach().cpu().numpy().reshape(-1)))
                censor_all = np.concatenate((censor_all, censor.detach().cpu().numpy().reshape(-1)))
                survtime_all = np.concatenate((survtime_all, survtime.detach().cpu().numpy().reshape(-1)))

            elif opt.task == "grad":
                pred_student = pred_student.argmax(dim=1, keepdim=True)
                grad_student_epoch += pred_student.eq(grade.view_as(pred_student)).sum().item()

        scheduler.step()
        # print("loss weights:", loss_weights / len(train_loader))

        if opt.measure or epoch == (opt.niter+opt.niter_decay - 1):
            loss_cls_epoch /= len(train_loader)
            loss_div_epoch /= len(train_loader)
            loss_kd_epoch /= len(train_loader)

            cindex_epoch = CIndex_lifeline(risk_student_all, censor_all, survtime_all) if opt.task == 'surv' else 0
            # [关键] 计算 Train Accuracy
            grad_acc_epoch = grad_student_epoch / len(train_loader.dataset) if opt.task == 'grad' else 0

            # 记录 Train Metrics
            metric_logger['train']['loss'].append(loss_cls_epoch)
            if opt.task == 'grad':
                metric_logger['train']['grad_acc'].append(grad_acc_epoch)
            elif opt.task == 'surv':
                metric_logger['train']['cindex'].append(cindex_epoch)


            ### Test the model
            current_test_loader = test_loader
            if epoch > (opt.niter + opt.niter_decay - 20) and test_loader_patches is not None:
                current_test_loader = test_loader_patches

            # [关键] 传递 logger 到 test 函数
            loss_test, cindex_test, pvalue_test, surv_acc_test, grad_acc_test, \
                all_grad_metrics, pred_test, _, _ = test(
                    opt, fix_model, model, current_test_loader, device, logger=logger)

            if epoch > opt.niter_decay-3 and all_grad_metrics is not None:
                avg_all_metrics += np.array(all_grad_metrics)

            # 记录 Test Metrics
            metric_logger['test']['loss'].append(loss_test)
            if opt.task == 'grad':
                metric_logger['test']['grad_acc'].append(grad_acc_test)
            elif opt.task == 'surv':
                metric_logger['test']['cindex'].append(cindex_test)

            # Early Stopping Logic (Optional)
            if opt.task == 'grad' and loss_epoch < opt.patience:
                logger.info(f"Early stopping at Epoch {epoch}")
                break

            # [关键] 更新并保存最佳模型
            if epoch > 10:
                # 兼容 grad 和 surv 的比较指标
                current_metric = grad_acc_test if opt.task == 'grad' else cindex_test

                # 如果是 Grad 任务，还可以参考详细指标均值
                if opt.task == 'grad' and all_grad_metrics is not None:
                    avg_metric = np.mean(np.array(all_grad_metrics))
                    # 这里您可以选择用 avg_metric 还是 grad_acc_test 来判断最佳
                    # 这里暂用 avg_metric 保持原逻辑
                    compare_metric = avg_metric
                else:
                    compare_metric = current_metric

                if compare_metric > best_acc:
                    best_metrics = all_grad_metrics
                    best_acc = compare_metric
                    best_epoch = epoch

                    save_path = os.path.join(opt.checkpoints_dir, opt.exp_name, opt.model_name, \
                        '%s_%d_best.pt' % (opt.model_name, k))
                    model_state_dict = model.module.state_dict()
                    torch.save({
                        'split':k,
                        'opt': opt,
                        'epoch': opt.niter+opt.niter_decay,
                        'model_state_dict': model_state_dict,
                        'optimizer_state_dict': optimizer.state_dict(),
                        'metrics': metric_logger,
                        'best_acc': best_acc},
                        save_path)
                    logger.info(f"==> Saving Best Model (Val: {best_acc:.4f}) to {save_path}")

            # [关键] 打印每个 Epoch 的日志
            log_msg = (f"Epoch [{epoch}/{opt.niter+opt.niter_decay}] "
                       f"Train Loss: {loss_cls_epoch:.4f} | "
                       f"Test Loss: {loss_test:.4f} | ")
            if opt.task == 'grad':
                log_msg += f"Train Acc: {grad_acc_epoch:.4f} | Test Acc: {grad_acc_test:.4f} | Best Avg: {best_acc:.4f} (Ep {best_epoch})"
            elif opt.task == 'surv':
                log_msg += f"Train C-Idx: {cindex_epoch:.4f} | Test C-Idx: {cindex_test:.4f} | Best C-Idx: {best_acc:.4f} (Ep {best_epoch})"

            logger.info(log_msg)

    avg_metrics = avg_all_metrics/3.0
    logger.info(f"Average metrics [Student CNN]: {avg_metrics}")

    # 训练结束，画图
    logger.info("Training finished. Drawing curves...")
    draw_curves(metric_logger, log_dir, task=opt.task)

    return fix_model, model, optimizer, metric_logger, best_metrics, avg_metrics


# ==========================================
# Modified Test Function with Logging
# ==========================================
def test(opt, fix_model, model, test_loader, device, logger=None):
    fix_model.eval()
    model.eval()

    # 辅助打印函数
    def log_msg(msg):
        if logger: logger.info(msg)
        else: print(msg)

    risk_pred_all, risk_student_all = np.array([]), np.array([])
    censor_all, survtime_all = np.array([]), np.array([])

    probs_all, probs_student, gt_all = None, None, np.array([])
    loss_test, grad_student_test = 0, 0
    grads_fuse_all, grads_student_all = None, None
    feat_fuse_all, feat_student_all = None, None

    with torch.no_grad():
        for batch_idx, (x_path, x_ct, _, censor, survtime, grade) in enumerate(test_loader):

            censor = censor.to(device) if "surv" in opt.task else censor
            grade = grade.to(device) if "grad" in opt.task else grade

            # Student Forward
            is_ct_student = 'ct' in opt.mode and 'fusion' not in opt.mode
            input_s = {'x_path': x_ct.to(device)} if is_ct_student else {'x_path': x_path.to(device)}
            input_t = {'x_path': x_path.to(device), 'x_ct': x_ct.to(device)}

            _, feat_student, _, pred_student, grads_student = model(**input_s)

            # Teacher (只用来占位或对比，不影响 student 评估)
            # fuse_feat, _, _, _, _, pred, _, _, _, _, _ = fix_model(**input_t)

            loss_cox = CoxLoss(survtime, censor, pred_student, device) if opt.task == "surv" else 0
            loss_reg = define_reg(opt, model)
            loss_nll = F.nll_loss(pred_student, grade) if opt.task == "grad" else 0

            loss = opt.lambda_cox*loss_cox + opt.lambda_nll*loss_nll + opt.lambda_reg*loss_reg
            loss_test += loss.data.item()

            gt_all = np.concatenate((gt_all, grade.detach().cpu().numpy().reshape(-1)))

            feat_student = feat_student.detach().cpu().numpy()
            feat_student_all = feat_student if feat_student_all is None else np.concatenate((feat_student_all, feat_student), axis=0)

            if opt.return_grad == "True":
                grads_student_all = grads_student if grads_student_all is None else np.concatenate((grads_student_all, grads_student), axis=0)

            if opt.task == "surv":
                risk_student_all = np.concatenate((risk_student_all, pred_student.detach().cpu().numpy().reshape(-1)))
                censor_all = np.concatenate((censor_all, censor.detach().cpu().numpy().reshape(-1)))
                survtime_all = np.concatenate((survtime_all, survtime.detach().cpu().numpy().reshape(-1)))

            elif opt.task == "grad":
                grad_student_test, probs_student = compute_accuracy(pred_student, grade, probs_student, grad_student_test)


    ###################################################
    # ==== Measuring Test Loss, C-Index, P-Value ==== #
    ###################################################
    loss_test /= len(test_loader)
    cindex_student = CIndex_lifeline(risk_student_all, censor_all, survtime_all) if opt.task == 'surv' else None
    pvalue_test = cox_log_rank(risk_pred_all, censor_all, survtime_all) if opt.task == 'surv' else None
    surv_acc_test = accuracy_cox(risk_pred_all, censor_all) if opt.task == 'surv' else None

    grad_student_test = grad_student_test / len(test_loader.dataset) if opt.task == 'grad' else None

    """compute other metrics for the grading task"""
    all_grad_metrics = None
    if opt.task == "grad":
        max_label = int(np.max(gt_all))
        actual_num_classes = max(opt.label_dim, max_label + 1)

        gt_tensor = torch.LongTensor(gt_all).view(-1, 1)
        grad_gt = torch.zeros(gt_tensor.size(0), actual_num_classes)
        grad_gt.scatter_(1, gt_tensor, 1)

        # Padding
        if probs_student.shape[1] < actual_num_classes:
            pad_size = actual_num_classes - probs_student.shape[1]
            probs_student = np.pad(probs_student, ((0, 0), (0, pad_size)), 'constant')

        rocauc_student, ap_student, f1_micro_student, f1_gradeIV_student = grading_metrics(grad_gt, probs_student)

        # [关键] 使用 logger 记录
        log_msg("-" * 50)
        log_msg(f"[Test Report] Student Branch | Acc: {grad_student_test:.4f} | AUC: {rocauc_student:.4f} | AP: {ap_student:.4f} | F1-Micro: {f1_micro_student:.4f} | F1-Macro: {f1_gradeIV_student:.4f}")
        log_msg("-" * 50)

        all_grad_metrics = [rocauc_student, ap_student, f1_micro_student, f1_gradeIV_student]

    ### save predictions
    pred_test = [risk_student_all, survtime_all, censor_all, probs_student, gt_all]
    grads_test = [grads_student_all]
    feats_test = [feat_student_all, gt_all]

    return loss_test, cindex_student, pvalue_test, surv_acc_test, grad_student_test, \
         all_grad_metrics, pred_test, grads_test, feats_test


def compute_accuracy(preds, labels, probs_all, grad_acc_test):
    """
    Compute the grading accuracy and return the predicted probs.
    """
    grade_pred = preds.argmax(dim=1, keepdim=True)
    grad_acc_test += grade_pred.eq(labels.view_as(grade_pred)).sum().item()
    probs_np = preds.detach().cpu().numpy()
    probs_all = probs_np if probs_all is None else np.concatenate((probs_all, probs_np), axis=0)

    return grad_acc_test, probs_all


def grading_metrics(y_label, y_pred, avg='micro'):
    """
    适用于 19 分类的通用评估函数
    """
    # 建议 softmax 后再计算 AUC
    try:
        y_prob = torch.softmax(torch.tensor(y_pred), dim=1).numpy()
    except:
        y_prob = y_pred

    try:
        rocauc = roc_auc_score(y_label, y_prob, average='macro', multi_class='ovr')
    except ValueError:
        rocauc = 0.5

    ap = average_precision_score(y_label, y_prob, average='macro')

    y_true_idx = np.argmax(y_label, axis=1)
    y_pred_idx = y_pred.argmax(axis=1)

    f1_micro = f1_score(y_true_idx, y_pred_idx, average='micro')
    f1_macro = f1_score(y_true_idx, y_pred_idx, average='macro')

    return rocauc, ap, f1_micro, f1_macro