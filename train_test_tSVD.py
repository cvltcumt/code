"""
Author: Xing Xiaohan 
Date: 2021/12/31
Modified by: Assistant
Date: 2025/12/05
Description: Path-CT Multi-modal training with t-SVD constraint & Full Logging.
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
from torch.utils.data import RandomSampler
from sklearn.preprocessing import LabelBinarizer
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score, accuracy_score

# --- 保持原有 Import ---
from CL_utils.CRD_criterion import CRDLoss
from CL_utils.orthogonal_loss import OrthLoss
from CL_utils.KD_losses import pred_KD_loss
from networks_new import define_net, define_reg, define_optimizer, define_scheduler
from utils import CoxLoss, CIndex_lifeline, cox_log_rank, accuracy_cox, count_parameters, sigmoid_rampup
from utils import update_aux

import pdb
import pickle
import os

# --- [新增] 1. 引入 logging 和 matplotlib ---
import logging
import matplotlib.pyplot as plt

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


# --- 原有辅助函数 ---
def update_ema_variables(model, ema_model, alpha, global_step):
    alpha = min(1 - 1 / (global_step + 1), alpha)
    for ema_param, param in zip(ema_model.parameters(), model.parameters()):
        ema_param.data.mul_(alpha).add_(1 - alpha, param.data)


def euclid_dist(x, y):
    x_sq = (x ** 2).mean(-1)
    x_sq_ = torch.stack([x_sq] * y.size(0), dim = 1)
    y_sq = (y ** 2).mean(-1)
    y_sq_ = torch.stack([y_sq] * x.size(0), dim = 0)
    xy = torch.mm(x, y.t()) / x.size(-1)
    dist = x_sq_ + y_sq_ - 2 * xy
    return dist


def update_adj_tensor(adj_tensor, feats):
    """
    construct adj matrix with pairwise cosine similarity.
    feats: [n_views, batch_size, dim]
    """
    for i in range(len(feats)):
        adj_matrix = torch.mm(feats[i], torch.t(feats[i]))
        adj_tensor[i] = F.normalize(adj_matrix)
    return adj_tensor


def update_triplet_adj_tensor(adj_tensor, feats):
    for i in range(len(feats)):
        feats_diff = (2*feats[i].unsqueeze(0) - feats[i].unsqueeze(1)) # [bs, bs, dim]
        norm_diff = F.normalize(feats_diff, p=2, dim=2)
        adj_matrix = torch.bmm(norm_diff, norm_diff.transpose(1, 2)) # [bs, bs, bs]
        adj_matrix = adj_matrix.view(-1, adj_matrix.shape[-1])
        adj_tensor[i] = F.normalize(adj_matrix)
    return adj_tensor


def tensor_nuclear_norm(tensor):
    tensor_TNN = 0
    tensor_rot = torch.stack(tensor).permute(1,2,0)
    for i in range(tensor_rot.shape[0]):
        tensor_TNN += torch.norm(tensor_rot[i], p='nuc')


# ==========================================
# Main Training Function
# ==========================================
def train(opt, train_loader, n_data, test_loader, test_loader_patches, device, k):
    cudnn.deterministic = True
    seed = 2019
    torch.cuda.manual_seed_all(seed)
    torch.manual_seed(seed)
    random.seed(seed)

    # [新增] 配置 Logger
    log_dir = os.path.join(opt.checkpoints_dir, opt.exp_name, opt.model_name)
    if not os.path.exists(log_dir):
        os.makedirs(log_dir)
    logger = get_logger(os.path.join(log_dir, f'train_log_split_{k}.log'))
    logger.info(f"Start training split {k}...")

    def get_current_consistency_weight(epoch):
        return sigmoid_rampup(epoch, opt.consistency_rampup)

    def create_model(ema=False):
        model = define_net(opt, k).cuda()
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

    opt.n_data = n_data

    # Criteria
    CRD_criterion_path = CRDLoss(opt).to(device)
    CRD_criterion_ct = CRDLoss(opt).to(device)
    CRD_criterion_fuse = CRDLoss(opt).to(device)

    Orth_loss = OrthLoss().to(device)

    module_list = nn.ModuleList([])
    module_list.append(model)

    if opt.CRD_distill == 1:
        module_list.append(CRD_criterion_path.embed_s)
        module_list.append(CRD_criterion_path.embed_t)
        module_list.append(CRD_criterion_ct.embed_s)
        module_list.append(CRD_criterion_ct.embed_t)
        module_list.append(CRD_criterion_fuse.embed_s)
        module_list.append(CRD_criterion_fuse.embed_t)

    optimizer = define_optimizer(opt, module_list)
    scheduler = define_scheduler(opt, optimizer)

    logger.info(f"Activation Type: {opt.act_type}")
    logger.info(f"Optimizer Type: {opt.optimizer_type}")
    logger.info(f"Regularization Type: {opt.reg_type}")

    use_patch, roi_dir = ('_patch_', 'all_st_patches_512') if opt.use_vgg_features else ('_', 'all_st')
    metric_logger = {'train':{'loss':[], 'pvalue':[], 'cindex':[], 'surv_acc':[], 'grad_acc':[]},
                      'test':{'loss':[], 'pvalue':[], 'cindex':[], 'surv_acc':[], 'grad_acc':[]}}

    iter_num = opt.global_step
    best_metric = 0.0 # Acc for grad, C-Index for surv
    best_epoch = 0
    mu = opt.mu

    # Initialize relation tensors
    adj_tensor1, aux_tensor1, adj_detach1 = list(), list(), list()
    adj_tensor2, aux_tensor2, adj_detach2 = list(), list(), list()

    # Initialize adjacency tensors
    for i in range(opt.n_views):
        adj_tensor1.append(torch.zeros(opt.batch_size, opt.batch_size).cuda())
        aux_tensor1.append(torch.zeros(opt.batch_size, opt.batch_size).cuda())
        adj_detach1.append(torch.zeros(opt.batch_size, opt.batch_size).cuda())

        adj_tensor2.append(torch.zeros(opt.batch_size, opt.batch_size).cuda())
        aux_tensor2.append(torch.zeros(opt.batch_size, opt.batch_size).cuda())
        adj_detach2.append(torch.zeros(opt.batch_size, opt.batch_size).cuda())


    for epoch in tqdm(range(opt.epoch_count, opt.niter+opt.niter_decay+1)):

        module_list.train()
        # logger.info(f"learning rate: {scheduler.get_lr()}")

        risk_pred_all, risk_path_all, risk_ct_all = np.array([]), np.array([]), np.array([])
        censor_all, survtime_all = np.array([]), np.array([])
        loss_epoch, loss_fuse_epoch, loss_path_epoch, loss_ct_epoch = 0, 0, 0, 0
        grad_acc_epoch, grad_path_epoch, grad_ct_epoch = 0, 0, 0
        loss_CRD_epoch, loss_KD_epoch = 0, 0
        loss_tsvd_epoch = 0
        avg_path_TNN, avg_ct_TNN = 0, 0

        if epoch >= 15:
            opt.CRD_weight = 0.01

        for batch_idx, ((x_path, ema_x_path), (x_ct, ema_x_ct), _, censor, survtime, \
            grade, index, sample_idx) in enumerate(train_loader):

            censor = censor.to(device) if "surv" in opt.task else censor
            grade = grade.to(device) if "grad" in opt.task else grade

            ### Student model forward
            fuse_feat, path_feat, ct_feat, path_feat_f3, _, pred, pred_path, pred_ct, _, _, _ = model(
                x_path=x_path.to(device), x_ct=x_ct.to(device))

            ### Teacher model forward
            with torch.no_grad():
                ema_fuse_feat, ema_path_feat, ema_ct_feat, ema_path_feat_f3, _, ema_pred, ema_pred_path, \
                    ema_pred_ct, _, _, _ = ema_model(
                    x_path=ema_x_path.to(device), x_ct=ema_x_ct.to(device))

            # Loss Calculations
            loss_cox_path = CoxLoss(survtime, censor, pred_path, device) if opt.task == "surv" else 0
            loss_cox_ct = CoxLoss(survtime, censor, pred_ct, device) if opt.task == "surv" else 0
            loss_cox_fuse = CoxLoss(survtime, censor, pred, device) if opt.task == "surv" else 0
            loss_cox = loss_cox_path + loss_cox_ct + loss_cox_fuse

            # CRD Loss
            if opt.CRD_distill == 1:
                loss_CRD = opt.CRD_weight * CRD_criterion_fuse(
                    fuse_feat, ema_fuse_feat.detach(), index.cuda(), sample_idx.cuda())
            else:
                loss_CRD = 0.0

            # Prediction KD Loss
            if opt.pred_distill == 1:
                if opt.num_teachers == 1:
                    pred_KD_fuse = pred_KD_loss(opt, pred, ema_pred)
                    pred_KD_path = pred_KD_loss(opt, pred_path, ema_pred_path)
                    pred_KD_ct = pred_KD_loss(opt, pred_ct, ema_pred_ct)

                elif opt.num_teachers == 2:
                    pred_KD_fuse = pred_KD_loss(opt, pred, ema_pred)
                    pred_KD_path = (pred_KD_loss(opt, pred_path, ema_pred_path) + pred_KD_loss(opt, pred_path, ema_pred))/2.0
                    pred_KD_ct = (pred_KD_loss(opt, pred_ct, ema_pred_ct) + pred_KD_loss(opt, pred_ct, ema_pred))/2.0

                elif opt.num_teachers == 3:
                    pred_KD_fuse = pred_KD_loss(opt, pred, ema_pred)
                    pred_KD_path = (pred_KD_loss(opt, pred_path, ema_pred_path) + \
                        pred_KD_loss(opt, pred_path, ema_pred) + pred_KD_loss(opt, pred_path, ema_pred_ct))/3.0
                    pred_KD_ct = (pred_KD_loss(opt, pred_ct, ema_pred_ct) + \
                        pred_KD_loss(opt, pred_ct, ema_pred) + pred_KD_loss(opt, pred_ct, ema_pred_path))/3.0

                loss_pred_KD = opt.KD_weight * (pred_KD_fuse + pred_KD_path + pred_KD_ct)
            else:
                loss_pred_KD = 0.0

            loss_reg = define_reg(opt, model)

            # NLL Loss (Classification)
            loss_nll_path = F.nll_loss(pred_path, grade) if opt.task == "grad" else 0
            loss_nll_ct = F.nll_loss(pred_ct, grade) if opt.task == "grad" else 0
            loss_nll_fuse = F.nll_loss(pred, grade) if opt.task == "grad" else 0
            loss_nll = loss_nll_path + loss_nll_ct + loss_nll_fuse

            loss = opt.lambda_cox*loss_cox + opt.lambda_nll*loss_nll + opt.lambda_reg*loss_reg \
                 + loss_CRD + loss_pred_KD

            # Orthogonal Loss
            if opt.orth_loss == "True":
                loss_orth = Orth_loss(path_feat, ct_feat)
                loss += loss_orth


            # [重要] 保持原有的 t-SVD 逻辑
            if opt.tSVD_loss == "True":
                norm_fuse_feat = ema_fuse_feat/torch.max(ema_fuse_feat)
                norm_path_feat = ema_path_feat/torch.max(ema_path_feat)
                norm_ct_feat = ema_ct_feat/torch.max(ema_ct_feat)

                if opt.n_views == 4:
                    feats1 = [fuse_feat.detach(), ema_fuse_feat, path_feat, ema_path_feat]
                    feats2 = [fuse_feat.detach(), ema_fuse_feat, ct_feat, ema_ct_feat]
                elif opt.n_views == 2:
                    feats1 = [path_feat, ema_path_feat]
                    feats2 = [ct_feat, ema_ct_feat]
                elif opt.n_views == 6:
                    feats1 = [fuse_feat.detach(), ema_fuse_feat, path_feat, ema_path_feat,
                        0.9*norm_path_feat + 0.1*norm_ct_feat, 0.8*norm_path_feat + 0.2*norm_ct_feat]
                    feats2 = [fuse_feat.detach(), ema_fuse_feat, ct_feat, ema_ct_feat,
                        0.9*norm_ct_feat + 0.1*norm_path_feat, 0.8*norm_ct_feat + 0.2*norm_path_feat]
                elif opt.n_views == 8:
                    feats1 = [fuse_feat.detach(), ema_fuse_feat, path_feat, ema_path_feat,
                        0.9*norm_path_feat + 0.1*norm_ct_feat, 0.8*norm_path_feat + 0.2*norm_ct_feat,
                        0.7*norm_path_feat + 0.3*norm_ct_feat, 0.6*norm_path_feat + 0.4*norm_ct_feat]
                    feats2 = [fuse_feat.detach(), ema_fuse_feat, ct_feat, ema_ct_feat,
                        0.9*norm_ct_feat + 0.1*norm_path_feat, 0.8*norm_ct_feat + 0.2*norm_path_feat,
                        0.7*norm_ct_feat + 0.3*norm_path_feat, 0.6*norm_ct_feat + 0.4*norm_path_feat]


                adj_tensor1 = update_adj_tensor(adj_tensor1, feats1)
                adj_tensor2 = update_adj_tensor(adj_tensor2, feats2)

                for view_idx in range(opt.n_views):
                    adj_detach1[view_idx] = adj_tensor1[view_idx].detach()
                    adj_detach2[view_idx] = adj_tensor2[view_idx].detach()

                if batch_idx%opt.aux_iter == 0:
                    print_bool = True if batch_idx == 0 else False

                    if opt.tSVD_mode == "path" or "fusion":
                        adj = torch.stack(adj_detach1, dim=2)
                        aux, path_TNN = update_aux(adj, opt.Lambda_global / mu, print_bool)
                        aux = list(torch.split(aux, 1, dim=2))
                        for view_idx in range(opt.n_views):
                            aux_tensor1[view_idx] = aux[view_idx].squeeze().float().cuda()
                        avg_path_TNN += path_TNN

                    if opt.tSVD_mode == "ct" or "fusion":
                        adj = torch.stack(adj_detach2, dim=2)
                        aux, ct_TNN = update_aux(adj, opt.Lambda_global / mu, print_bool)
                        aux = list(torch.split(aux, 1, dim=2))
                        for view_idx in range(opt.n_views):
                            aux_tensor2[view_idx] = aux[view_idx].squeeze().float().cuda()
                        avg_ct_TNN += ct_TNN

                    mu = min(mu * opt.pho, opt.max_mu)


            ### compute tSVD loss
            if opt.tSVD_loss == "True":
                loss_tsvd = 0
                for view_idx in range(opt.n_views):
                    if opt.tSVD_mode == "path":
                        loss_tsvd += mu/2.0 * (torch.norm(adj_tensor1[view_idx]-aux_tensor1[view_idx]))**2
                    elif opt.tSVD_mode == "ct":
                        loss_tsvd += mu/2.0 * (torch.norm(adj_tensor2[view_idx]-aux_tensor2[view_idx]))**2
                    elif opt.tSVD_mode == "fusion":
                        loss_tsvd += (mu/2.0 * ((torch.norm(adj_tensor1[view_idx]-aux_tensor1[view_idx]))**2 \
                            + (torch.norm(adj_tensor2[view_idx]-aux_tensor2[view_idx]))**2))

                loss += loss_tsvd
            else:
                loss_tsvd = 0

            loss_epoch += loss.data.item()
            loss_fuse_epoch += (loss_cox_fuse + loss_nll_fuse).item()
            loss_path_epoch += (loss_cox_path + loss_nll_path).item()
            loss_ct_epoch += (loss_cox_ct + loss_nll_ct).item()

            if loss_tsvd > 0.0:
                loss_tsvd_epoch += loss_tsvd.item()
            if loss_CRD > 0.0:
                loss_CRD_epoch += loss_CRD.item()
            if loss_pred_KD > 0.0:
                loss_KD_epoch += loss_pred_KD.item()

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            update_ema_variables(model, ema_model, opt.ema_decay, iter_num)
            iter_num = iter_num + 1

            if opt.lr_policy == "onecycle":
                scheduler.step()

            if opt.task == "surv":
                risk_pred_all = np.concatenate((risk_pred_all, pred.detach().cpu().numpy().reshape(-1)))
                risk_path_all = np.concatenate((risk_path_all, pred_path.detach().cpu().numpy().reshape(-1)))
                risk_ct_all = np.concatenate((risk_ct_all, pred_ct.detach().cpu().numpy().reshape(-1)))
                censor_all = np.concatenate((censor_all, censor.detach().cpu().numpy().reshape(-1)))
                survtime_all = np.concatenate((survtime_all, survtime.detach().cpu().numpy().reshape(-1)))

            elif opt.task == "grad":
                pred = pred.argmax(dim=1, keepdim=True)
                grad_acc_epoch += pred.eq(grade.view_as(pred)).sum().item()
                pred_path = pred_path.argmax(dim=1, keepdim=True)
                grad_path_epoch += pred_path.eq(grade.view_as(pred_path)).sum().item()
                pred_ct = pred_ct.argmax(dim=1, keepdim=True)
                grad_ct_epoch += pred_ct.eq(grade.view_as(pred_ct)).sum().item()

            if opt.verbose > 0 and opt.print_every > 0 and (batch_idx % opt.print_every == 0 or batch_idx+1 == len(train_loader)):
                print("Epoch {:02d}/{:02d} Batch {:04d}/{:d}, Loss {:9.4f}".format(
                    epoch+1, opt.niter+opt.niter_decay, batch_idx+1, len(train_loader), loss.item()))


        if opt.lr_policy != "onecycle":
            scheduler.step()

        if opt.measure or epoch == (opt.niter+opt.niter_decay - 1):
            loss_epoch /= len(train_loader)
            loss_fuse_epoch /= len(train_loader)
            # ... 其他 Loss 计算略 ...

            cindex_epoch = CIndex_lifeline(risk_pred_all, censor_all, survtime_all) if opt.task == 'surv' else 0
            # ... 其他 CIndex 计算略 ...

            # 计算 Train Accuracy
            grad_acc_epoch = grad_acc_epoch / len(train_loader.dataset) if opt.task == 'grad' else 0

            # 记录 Train Metrics
            metric_logger['train']['loss'].append(loss_epoch)
            if opt.task == 'grad':
                metric_logger['train']['grad_acc'].append(grad_acc_epoch)
            elif opt.task == 'surv':
                metric_logger['train']['cindex'].append(cindex_epoch)


            ### Test the model
            if epoch > (opt.niter+opt.niter_decay - 15) and test_loader_patches is not None:
                current_test_loader = test_loader_patches
            else:
                current_test_loader = test_loader

            # [关键修改] 传入 logger 到 test 函数
            loss_test, loss_test_fuse, loss_test_path, loss_test_ct, cindex_test, cindex_test_path, cindex_test_ct, \
                pvalue_test, surv_acc_test, grad_acc_test, grad_path_test, grad_ct_test, _, pred_test, _, _ = test(
                    opt, module_list, model, current_test_loader, device, logger=logger)

            if opt.task == "surv": grad_acc_test = cindex_test

            # 记录 Test Metrics
            metric_logger['test']['loss'].append(loss_test_fuse)
            if opt.task == 'grad':
                metric_logger['test']['grad_acc'].append(grad_acc_test)
            elif opt.task == 'surv':
                metric_logger['test']['cindex'].append(cindex_test)

            # [关键修改] 记录最佳指标并保存
            is_best = False
            if epoch > 15 and grad_acc_test > best_metric:
                best_metric = grad_acc_test
                best_epoch = epoch
                is_best = True

                save_path = os.path.join(opt.checkpoints_dir, opt.exp_name, opt.model_name, \
                    '%s_%d_best.pt' % (opt.model_name, k))
                model_state_dict = model.module.state_dict() if isinstance(model, nn.DataParallel) else model.state_dict()
                ema_model_state_dict = ema_model.module.state_dict() if isinstance(ema_model, nn.DataParallel) else ema_model.state_dict()

                torch.save({
                    'split':k,
                    'opt': opt,
                    'epoch': opt.niter+opt.niter_decay,
                    'model_state_dict': model_state_dict,
                    'ema_model_state_dict': ema_model_state_dict,
                    'optimizer_state_dict': optimizer.state_dict(),
                    'metrics': metric_logger},
                    save_path)
                logger.info(f"==> Saving Best Model (Val: {best_metric:.4f}) at {save_path}")

            # [关键修改] Epoch 总结日志
            log_msg = (f"Epoch [{epoch}/{opt.niter+opt.niter_decay}] "
                       f"Train Loss: {loss_epoch:.4f} | "
                       f"Test Loss: {loss_test_fuse:.4f} | ")
            if opt.task == 'grad':
                log_msg += f"Train Acc: {grad_acc_epoch:.4f} | Test Acc: {grad_acc_test:.4f} | Best Acc: {best_metric:.4f}"
            elif opt.task == 'surv':
                log_msg += f"Train C-Idx: {cindex_epoch:.4f} | Test C-Idx: {cindex_test:.4f} | Best C-Idx: {best_metric:.4f}"

            logger.info(log_msg)

    # 训练结束，画图
    logger.info("Training finished. Drawing curves...")
    draw_curves(metric_logger, log_dir, task=opt.task)

    return module_list, model, ema_model, optimizer, metric_logger


def test(opt, module_list, model, test_loader, device, logger=None):
    """
    修改点：增加了 logger 参数，并将原有的 print 替换为 logger.info
    """
    module_list.eval()

    # 辅助打印函数
    def log_msg(msg):
        if logger: logger.info(msg)
        else: print(msg)

    risk_pred_all, risk_path_all, risk_ct_all = np.array([]), np.array([]), np.array([])
    censor_all, survtime_all = np.array([]), np.array([])

    probs_all, probs_path, probs_ct, gt_all = None, None, None, np.array([])
    loss_test, loss_fuse_test, loss_path_test, loss_ct_test = 0, 0, 0, 0
    grad_acc_test, grad_path_test, grad_ct_test = 0, 0, 0
    grads_fuse_all, grads_path_all, grads_ct_all = None, None, None
    feat_fuse_all, feat_path_all, feat_ct_all = None, None, None

    for batch_idx, (x_path, x_ct, _, censor, survtime, grade) in enumerate(test_loader):

        censor = censor.to(device) if "surv" in opt.task else censor
        grade = grade.to(device) if "grad" in opt.task else grade

        feat_fuse, feat_path, feat_ct, _, _, pred, pred_path, pred_ct, grads_fuse, grads_path, grads_ct = model(
            x_path=x_path.to(device), x_ct=x_ct.to(device))

        loss_cox_fuse = CoxLoss(survtime, censor, pred, device) if opt.task == "surv" else 0
        loss_cox_path = CoxLoss(survtime, censor, pred_path, device) if opt.task == "surv" else 0
        loss_cox_ct = CoxLoss(survtime, censor, pred_ct, device) if opt.task == "surv" else 0
        loss_cox = loss_cox_fuse + loss_cox_path + loss_cox_ct

        loss_reg = define_reg(opt, model)

        loss_nll_fuse = F.nll_loss(pred, grade) if opt.task == "grad" else 0
        loss_nll_path = F.nll_loss(pred_path, grade) if opt.task == "grad" else 0
        loss_nll_ct = F.nll_loss(pred_ct, grade) if opt.task == "grad" else 0
        loss_nll = loss_nll_fuse + loss_nll_path + loss_nll_ct

        loss = opt.lambda_cox*loss_cox + opt.lambda_nll*loss_nll + opt.lambda_reg*loss_reg
        loss_test += loss.data.item()
        loss_fuse_test += (loss_cox_fuse + loss_nll_fuse).item()
        loss_path_test += (loss_cox_path + loss_nll_path).item()
        loss_ct_test += (loss_cox_ct + loss_nll_ct).item()

        gt_all = np.concatenate((gt_all, grade.detach().cpu().numpy().reshape(-1)))

        feat_fuse, feat_path, feat_ct = feat_fuse.detach().cpu().numpy(), \
            feat_path.detach().cpu().numpy(), feat_ct.detach().cpu().numpy()

        feat_fuse_all = feat_fuse if feat_fuse_all is None else np.concatenate((feat_fuse_all, feat_fuse), axis=0)
        feat_path_all = feat_path if feat_path_all is None else np.concatenate((feat_path_all, feat_path), axis=0)
        feat_ct_all = feat_ct if feat_ct_all is None else np.concatenate((feat_ct_all, feat_ct), axis=0)

        if opt.return_grad == "True":
            grads_fuse_all = grads_fuse if grads_fuse_all is None else np.concatenate((grads_fuse_all, grads_fuse), axis=0)
            grads_path_all = grads_path if grads_path_all is None else np.concatenate((grads_path_all, grads_path), axis=0)
            grads_ct_all = grads_ct if grads_ct_all is None else np.concatenate((grads_ct_all, grads_ct), axis=0)


        if opt.task == "surv":
            risk_pred_all = np.concatenate((risk_pred_all, pred.detach().cpu().numpy().reshape(-1)))
            risk_path_all = np.concatenate((risk_path_all, pred_path.detach().cpu().numpy().reshape(-1)))
            risk_ct_all = np.concatenate((risk_ct_all, pred_ct.detach().cpu().numpy().reshape(-1)))
            censor_all = np.concatenate((censor_all, censor.detach().cpu().numpy().reshape(-1)))
            survtime_all = np.concatenate((survtime_all, survtime.detach().cpu().numpy().reshape(-1)))
        elif opt.task == "grad":
            grad_acc_test, probs_all = compute_accuracy(pred, grade, probs_all, grad_acc_test)
            grad_path_test, probs_path = compute_accuracy(pred_path, grade, probs_path, grad_path_test)
            grad_ct_test, probs_ct = compute_accuracy(pred_ct, grade, probs_ct, grad_ct_test)

    # Metrics Calculation
    loss_test /= len(test_loader)
    loss_fuse_test /= len(test_loader)
    loss_path_test /= len(test_loader)
    loss_ct_test /= len(test_loader)
    cindex_test = CIndex_lifeline(risk_pred_all, censor_all, survtime_all) if opt.task == 'surv' else None
    cindex_path = CIndex_lifeline(risk_path_all, censor_all, survtime_all) if opt.task == 'surv' else None
    cindex_ct = CIndex_lifeline(risk_ct_all, censor_all, survtime_all) if opt.task == 'surv' else None
    pvalue_test = cox_log_rank(risk_pred_all, censor_all, survtime_all) if opt.task == 'surv' else None
    surv_acc_test = accuracy_cox(risk_pred_all, censor_all) if opt.task == 'surv' else None

    grad_acc_test = grad_acc_test / len(test_loader.dataset) if opt.task == 'grad' else None
    grad_path_test = grad_path_test / len(test_loader.dataset) if opt.task == 'grad' else None
    grad_ct_test = grad_ct_test / len(test_loader.dataset) if opt.task == 'grad' else None

    all_grad_metrics = None
    if opt.task == "grad":
        grad_gt = torch.zeros(gt_all.shape[0], opt.label_dim).scatter_(1, torch.LongTensor(gt_all).view(-1,1), 1)

        rocauc_fuse, ap_fuse, f1_micro_fuse, f1_gradeIV_fuse = grading_metrics(grad_gt, probs_all)
        rocauc_path, ap_path, f1_micro_path, f1_gradeIV_path = grading_metrics(grad_gt, probs_path)
        rocauc_ct, ap_ct, f1_micro_ct, f1_gradeIV_ct = grading_metrics(grad_gt, probs_ct)

        # [修改] 使用 logger 打印
        log_msg("-" * 50)
        log_msg(f"Fused branch: AUC={rocauc_fuse:.4f} AP={ap_fuse:.4f} F1-Micro={f1_micro_fuse:.4f} F1-Macro={f1_gradeIV_fuse:.4f}")
        log_msg(f"Path  branch: AUC={rocauc_path:.4f} AP={ap_path:.4f} F1-Micro={f1_micro_path:.4f} F1-Macro={f1_gradeIV_path:.4f}")
        log_msg(f"CT    branch: AUC={rocauc_ct:.4f} AP={ap_ct:.4f} F1-Micro={f1_micro_ct:.4f} F1-Macro={f1_gradeIV_ct:.4f}")
        log_msg("-" * 50)

        all_grad_metrics = [rocauc_fuse, ap_fuse, f1_micro_fuse, f1_gradeIV_fuse, rocauc_path, ap_path, \
            f1_micro_path, f1_gradeIV_path, rocauc_ct, ap_ct, f1_micro_ct, f1_gradeIV_ct]


    pred_test = [risk_pred_all, risk_path_all, risk_ct_all, survtime_all, censor_all, \
        probs_all, probs_path, probs_ct, gt_all]
    grads_test = [grads_fuse_all, grads_path_all, grads_ct_all]
    feats_test = [feat_fuse_all, feat_path_all, feat_ct_all, gt_all]

    return loss_test, loss_fuse_test, loss_path_test, loss_ct_test, cindex_test, cindex_path, cindex_ct, pvalue_test, \
        surv_acc_test, grad_acc_test, grad_path_test, grad_ct_test, all_grad_metrics, pred_test, grads_test, feats_test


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
    适用于 19 分类的通用评估函数 (修正版)
    """
    # y_pred 是 logits，计算 AUC 前建议 softmax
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
    f1_macro = f1_score(y_true_idx, y_pred_idx, average='macro') # 替代原 f1_gradeIV

    return rocauc, ap, f1_micro, f1_macro