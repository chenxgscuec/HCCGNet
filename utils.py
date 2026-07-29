import os
import torch
import numpy as np
np.random.seed(123)
from tqdm import tqdm
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, recall_score, precision_score, f1_score, roc_auc_score, matthews_corrcoef


def normalize_adj(adj):
    rowsum = np.array(adj.sum(1))
    with np.errstate(divide='ignore'):
        d_inv_sqrt = np.power(rowsum, -0.5).flatten()
    d_inv_sqrt[np.isinf(d_inv_sqrt)] = 0.
    d_mat_inv_sqrt = np.diag(d_inv_sqrt)
    return adj.dot(d_mat_inv_sqrt).transpose().dot(d_mat_inv_sqrt)


def build_pcc_adj(x, thr):
    corr = np.corrcoef(x)
    adj = (corr > thr).astype(float)
    np.fill_diagonal(adj, 1.0)
    return adj


def build_cross_pcc_adj(x, y, thr):
    # x:(Nx,T), y:(Ny,T)
    full = np.corrcoef(x, y)
    n = x.shape[0]
    adj = full[:n, n:]
    adj = (adj > thr).astype(float)
    return adj


def build_adj(gene_feat, smri_feat, fmri_feat, intra_thr=0.5, cross_thr=0.7):
    num_g, num_s, num_f = 42, 116, 116
    # ---------- 模态内 ----------
    adj_gg = build_pcc_adj(gene_feat, intra_thr)
    adj_ss = build_pcc_adj(smri_feat, intra_thr)
    adj_ff = build_pcc_adj(fmri_feat, intra_thr)
    # ---------- 跨模态 ----------
    # G <-> S
    adj_gs = build_cross_pcc_adj(gene_feat, smri_feat, cross_thr)
    adj_sg = adj_gs.T
    # S <-> F
    adj_sf = build_cross_pcc_adj(smri_feat, fmri_feat, cross_thr)
    adj_fs = adj_sf.T
    # 禁止 G <-> F
    # adj_gf = build_cross_pcc_adj(gene_feat, fmri_feat, cross_thr)
    # adj_fg = adj_gf.T
    adj_gf = np.zeros((num_g, num_f))
    adj_fg = np.zeros((num_f, num_g))
    # ---------- 拼接 ----------
    row1 = np.concatenate([adj_gg, adj_gs, adj_gf], axis=1)
    row2 = np.concatenate([adj_sg, adj_ss, adj_sf], axis=1)
    row3 = np.concatenate([adj_fg, adj_fs, adj_ff], axis=1)
    adj_full = np.concatenate([row1, row2, row3], axis=0)
    adj_full = normalize_adj(adj_full)
    return adj_full


def get_adj_and_feat(data_root, task_name):
    data_2d = np.load(os.path.join(data_root, "DATA.npz"), allow_pickle=True)
    class_0_name, class_1_name = task_name.split('-')
    if "MCI" in [class_0_name, class_1_name]:
        full_order = ["NC", "MCI", "AD"]
    else:
        full_order = ["NC", "EMCI", "LMCI", "AD"]
    start_idx = full_order.index(class_0_name)
    end_idx = full_order.index(class_1_name)
    needed_stages = full_order[start_idx: end_idx + 1]
    groups = {stage: {'id': [], 'raw_f': [], 'raw_g': [], 'raw_s': [], 'adj': [], 'norm_f': [], 'norm_g': [], 'norm_s': []} for stage in full_order}
    scaler = StandardScaler()
    total_len = len(data_2d['labels'])
    for i in tqdm(range(total_len), desc=f"正在构建任务: {task_name}"):
        id = data_2d['subjects_list'][i]
        stage = str(data_2d['labels'][i])
        # === 修改点 2：如果是 MCI 任务，将 EMCI 和 LMCI 标签合并为 MCI ===
        if "MCI" in [class_0_name, class_1_name] and stage in ["EMCI", "LMCI"]:
            stage = "MCI"
        f = data_2d['fmri_data'][i]
        g = data_2d['gene_codes'][i]
        s = data_2d['smri_data'][i]
        # 归一化仅用于构图 & 原型
        fn = scaler.fit_transform(f)
        gn = scaler.fit_transform(g)
        sn = scaler.fit_transform(s)
        adj = build_adj(gn, sn, fn, intra_thr=0.5, cross_thr=0.7)
        if stage in groups:
            groups[stage]['id'].append(id)
            groups[stage]['raw_f'].append(f)
            groups[stage]['raw_g'].append(g)
            groups[stage]['raw_s'].append(s)
            groups[stage]['adj'].append(adj)
            groups[stage]['norm_f'].append(fn)
            groups[stage]['norm_g'].append(gn)
            groups[stage]['norm_s'].append(sn)
    prototypes = {}
    for stage in needed_stages:
        if len(groups[stage]['id']) > 0:
            prototypes[stage] = {
                "fmri": torch.tensor(np.mean(groups[stage]['norm_f'], axis=0)).float().unsqueeze(0),
                "gene": torch.tensor(np.mean(groups[stage]['norm_g'], axis=0)).float().unsqueeze(0),
                "smri": torch.tensor(np.mean(groups[stage]['norm_s'], axis=0)).float().unsqueeze(0),
                "adj": torch.tensor(np.mean(groups[stage]['adj'], axis=0)).float()
            }
        else:
            raise ValueError(f"任务 {task_name} 需要 {stage} 阶段的原型，但数据集中未找到该阶段的数据！")
    out_id, out_f, out_g, out_s, out_adj, out_lbl = [], [], [], [], [], []
    for stage in [class_0_name, class_1_name]:
        samples_n = len(groups[stage]['id'])
        out_id.extend(groups[stage]['id'])
        out_f.extend(groups[stage]['raw_f'])
        out_g.extend(groups[stage]['raw_g'])
        out_s.extend(groups[stage]['raw_s'])
        out_adj.extend(groups[stage]['adj'])
        binary_label = 0 if stage == class_0_name else 1
        out_lbl.extend([binary_label] * samples_n)
    print(f"Task {task_name} Loaded! Samples: {len(out_lbl)}. Needed prototypes: {needed_stages}")
    return (out_id,
            torch.tensor(np.array(out_g)).float(),
            torch.tensor(np.array(out_s)).float(),
            torch.tensor(np.array(out_f)).float(),
            torch.tensor(np.array(out_adj)).float(),
            torch.tensor(np.array(out_lbl)).long(),
            data_2d['roi_list'],
            data_2d['gene_list'],
            prototypes)


def stastic_indicators(output, labels):
    y_pred = output.max(1)[1]
    y_true = labels.cpu().numpy()
    y_pred_np = y_pred.cpu().numpy()
    num_classes = output.shape[1]
    ACC = accuracy_score(y_true, y_pred_np)
    if num_classes == 2:
        TP = ((y_pred == 1) & (labels == 1)).sum().item()
        TN = ((y_pred == 0) & (labels == 0)).sum().item()
        FN = ((y_pred == 0) & (labels == 1)).sum().item()
        FP = ((y_pred == 1) & (labels == 0)).sum().item()
        SEN = TP / (TP + FN) if (TP + FN) > 0 else 0
        SPE = TN / (TN + FP) if (TN + FP) > 0 else 0
        P = TP / (TP + FP) if (TP + FP) > 0 else 0
        BAC = (SEN + SPE) / 2
        F1 = (2 * P * SEN) / (P + SEN) if (P + SEN) > 0 else 0
        denominator = ((TP + FP) * (TP + FN) * (TN + FP) * (TN + FN)) ** 0.5
        MCC = (TP * TN - FP * FN) / denominator if denominator > 0 else 0
        y_prob = torch.softmax(output, dim=1)[:, 1].detach().cpu().numpy()
        AUC = roc_auc_score(y_true, y_prob)
    else:
        # 多分类情况# 使用宏平均计算召回率、精确率等指标
        SEN = recall_score(y_true, y_pred_np, average='macro', zero_division=0)
        P = precision_score(y_true, y_pred_np, average='macro', zero_division=0)
        F1 = f1_score(y_true, y_pred_np, average='macro', zero_division=0)
        BAC = recall_score(y_true, y_pred_np, average='macro', zero_division=0)        # 对于多分类，BAC使用平衡准确率
        SPE = calculate_multiclass_specificity(y_true, y_pred_np, num_classes)         # 计算多分类的特异性（需要自定义函数）
        MCC = matthews_corrcoef(y_true, y_pred_np)                                     # 多分类MCC
        y_prob = torch.softmax(output, dim=1).detach().cpu().numpy()                   # 多分类AUC（需要one-hot编码）
        if len(np.unique(y_true)) == num_classes:                                      # 确保所有类别都有样本
            AUC = roc_auc_score(y_true, y_prob, multi_class='ovr', average='macro')
        else:
            AUC = 0.0
    return ACC, SEN, SPE, BAC, F1, MCC, AUC


def calculate_multiclass_specificity(y_true, y_pred, num_classes):
    specificity_scores = []
    for class_idx in range(num_classes):
        tp = np.sum((y_true == class_idx) & (y_pred == class_idx))
        tn = np.sum((y_true != class_idx) & (y_pred != class_idx))
        fp = np.sum((y_true != class_idx) & (y_pred == class_idx))
        fn = np.sum((y_true == class_idx) & (y_pred != class_idx))
        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
        specificity_scores.append(specificity)
    return np.mean(specificity_scores)
