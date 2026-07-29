import os
import torch
import argparse
import torch.nn as nn
from model import HCCGCN
import numpy as np
from ig import StageWiseIG
import torch.utils.data as Data
from utils import get_adj_and_feat, stastic_indicators
from sklearn.model_selection import train_test_split, StratifiedKFold


def train_epoch(model, train_loader, optimizer, loss_func, device):
    """训练一个epoch"""
    model.train()
    total_loss = 0.0
    for step, (train_roi_features, train_gene_features, train_smri_features, train_adj_matrixs, train_labels) in enumerate(train_loader):
        train_roi_features = train_roi_features.to(device)
        train_gene_features = train_gene_features.to(device)
        train_smri_features = train_smri_features.to(device)  # 新增
        train_adj_matrixs = train_adj_matrixs.to(device)
        train_labels = train_labels.to(device)
        output, extra = model(train_roi_features, train_gene_features, train_smri_features, train_adj_matrixs)
        loss = loss_func(output, train_labels)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    return total_loss


def validate_epoch(model, val_loader, loss_func, device):
    """验证一个epoch"""
    model.eval()
    total_val_loss = 0.0
    with torch.no_grad():
        for step, (val_roi_features, val_gene_features, val_smri_features, val_adj_matrixs, val_labels) in enumerate(val_loader):
            val_roi_features = val_roi_features.to(device)
            val_gene_features = val_gene_features.to(device)
            val_smri_features = val_smri_features.to(device)
            val_adj_matrixs = val_adj_matrixs.to(device)
            val_labels = val_labels.to(device)
            outputs, extra = model(val_roi_features, val_gene_features, val_smri_features, val_adj_matrixs)
            val_loss = loss_func(outputs, val_labels)
            total_val_loss += val_loss.item()
            ACC, SEN, SPE, BAC, F1, MCC, AUC = stastic_indicators(outputs, val_labels)
    return total_val_loss, ACC, SEN, SPE, BAC, F1, MCC, AUC


def evaluate_epoch(model, test_loader, device):
    """在测试集上评估模型"""
    model.eval()
    with torch.no_grad():
        for step, (test_roi_features, test_gene_features, test_smri_features, test_adj_matrixs, test_labels) in enumerate(test_loader):
            test_roi_features = test_roi_features.to(device)
            test_gene_features = test_gene_features.to(device)
            test_smri_features = test_smri_features.to(device)
            test_adj_matrixs = test_adj_matrixs.to(device)
            test_labels = test_labels.to(device)
            outputs, extra = model(test_roi_features, test_gene_features, test_smri_features, test_adj_matrixs)
            ACC, SEN, SPE, BAC, F1, MCC, AUC = stastic_indicators(outputs, test_labels)
    return ACC, SEN, SPE, BAC, F1, MCC, AUC


def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=str, default="./DATA")
    parser.add_argument("--task", type=str, default="NC-AD", help="NC-, EMCI-, LMCI-, MCI-, AD")
    parser.add_argument("--learning_rate", default=0.0001, type=float, help="Learning rate")
    parser.add_argument("--num_epochs", default=100, type=int, help="Number of training epochs")
    parser.add_argument("--dropout", default=0.2, type=float, help="Dropout")
    parser.add_argument("--hidden_size", default=90, type=int)
    parser.add_argument("--nhead", default=6, type=int)
    parser.add_argument("--num_classes", default=2, type=int)
    parser.add_argument("--output", type=str, default="./NC_AD")
    args = parser.parse_args()
    return args


def main(args):
    os.makedirs(args.output, exist_ok=True)
    results_out = os.path.join(args.output, "results.txt")
    weight_out = os.path.join(args.output, "best_model.pth")
    id, gene_feat, smri_feat, roi_feat, adj_mats, labels, roi_list, gene_list, prototypes = get_adj_and_feat(args.input, args.task)
    print(f"Data Loaded! Samples: {labels.shape[0]} ")
    indices = np.arange(len(labels))
    train_val_idx, test_idx = train_test_split(indices, test_size=0.2, stratify=labels, random_state=42)
    test_dataset = Data.TensorDataset(roi_feat[test_idx], gene_feat[test_idx], smri_feat[test_idx], adj_mats[test_idx], labels[test_idx])
    test_loader = Data.DataLoader(dataset=test_dataset, batch_size=len(test_dataset), shuffle=False)  # 测试集通常不shuffle
    rem_roi, rem_gene, rem_smri, rem_adj, rem_lbl = roi_feat[train_val_idx], gene_feat[train_val_idx], smri_feat[train_val_idx], adj_mats[train_val_idx], labels[train_val_idx]
    kfold = StratifiedKFold(n_splits=5, shuffle=True, random_state=123)
    fold_results = {'ACC': [], 'SEN': [], 'SPE': [], 'BAC': [], 'F1': [], 'MCC': [], 'AUC': [], 'best_epoch': []}
    for fold, (train_idx, val_idx) in enumerate(kfold.split(rem_roi, rem_lbl)):
        print(f"\n{'=' * 40}")
        print(f"Fold {fold + 1}")
        model = HCCGCN(feat_dim=90,
                        hidden_size=args.hidden_size,
                        num_classes=args.num_classes,
                        nhead=args.nhead,
                        dropout=args.dropout).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
        loss_func = nn.CrossEntropyLoss().to(device)
        train_ds = Data.TensorDataset(rem_roi[train_idx], rem_gene[train_idx], rem_smri[train_idx], rem_adj[train_idx], rem_lbl[train_idx])
        val_ds = Data.TensorDataset(rem_roi[val_idx], rem_gene[val_idx], rem_smri[val_idx], rem_adj[val_idx], rem_lbl[val_idx])
        train_loader = Data.DataLoader(train_ds, batch_size=len(train_ds), shuffle=True)
        val_loader = Data.DataLoader(val_ds, batch_size=len(val_ds), shuffle=False)
        best_val_acc = 0.0
        best_epoch = 0
        best_test_metrics = None
        for epoch in range(1, args.num_epochs + 1):
            train_loss = train_epoch(model, train_loader, optimizer, loss_func, device)# 训练
            val_loss, val_acc, val_sen, val_spe, val_bac, val_f1, val_mcc, val_auc = validate_epoch(model, val_loader, loss_func, device)  # 验证
            print('| epoch {:3d} | train loss {:5.2f}  | val acc {:5.2f}  | sen {:5.2f} | spe {:5.2f} | auc {:5.2f} | F1 {:5.2f} | mcc {:5.2f} | auc {:5.2f}'.format(
                    epoch, train_loss, val_acc * 100, val_sen * 100, val_spe * 100, val_bac * 100, val_f1 * 100, val_mcc * 100, val_auc * 100))
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                best_epoch = epoch
                best_model_state = model.state_dict().copy()
                torch.save(best_model_state, weight_out)
                test_acc, test_sen, test_spe, test_bac, test_f1, test_mcc, test_auc = evaluate_epoch(model, test_loader, device)
                best_test_metrics = (test_acc, test_sen, test_spe, test_bac, test_f1, test_mcc, test_auc)
                print('| epoch {:3d} | val loss {:5.2f} | test acc {:5.2f}  | sen {:5.2f} | spe {:5.2f} | bac {:5.2f} | F1 {:5.2f} | mcc {:5.2f} | auc {:5.2f}'.format(
                        epoch, val_loss, test_acc * 100, test_sen * 100, test_spe * 100, test_bac * 100, test_f1 * 100, test_mcc * 100, test_auc * 100))

        if best_test_metrics:
            fold_results['ACC'].append(best_test_metrics[0])
            fold_results['SEN'].append(best_test_metrics[1])
            fold_results['SPE'].append(best_test_metrics[2])
            fold_results['BAC'].append(best_test_metrics[3])
            fold_results['F1'].append(best_test_metrics[4])
            fold_results['MCC'].append(best_test_metrics[5])
            fold_results['AUC'].append(best_test_metrics[6])
            fold_results['best_epoch'].append(best_epoch)

    # 五折交叉验证结果汇总（基于测试集）
    print(f"\n{'=' * 60}")
    print("五折交叉验证结果汇总")
    with open(results_out, 'w') as f:
        for metric in ['ACC', 'SEN', 'SPE', 'BAC', 'F1', 'MCC', 'AUC']:
            values = fold_results[metric]
            mean_val = np.mean(values)
            std_val = np.std(values)
            print(f"{metric}: {mean_val * 100:.2f}% ± {std_val * 100:.2f}%")
            f.write(f"{metric}_mean: {mean_val:.4f}\n")
    print(f"最佳轮次: {fold_results.get('best_epoch', 'N/A')}")
    print("\n五折交叉验证完成！")

    # ===== 事后分析 =====
    print("\n正在加载最佳模型进行全数据集反事实分析...")
    best_model = HCCGCN(feat_dim=90,
                        hidden_size=args.hidden_size,
                        num_classes=args.num_classes,
                        nhead=args.nhead,
                        dropout=args.dropout
                        ).to(device)
    best_model.load_state_dict(torch.load(weight_out))
    print("\nRunning Stage-wise Integrated Gradients on All Data...")
    ig = StageWiseIG(best_model)
    ig_save_dir = os.path.join(args.output, "all_data_ig")
    ig.run_from_dataset(
        prototypes=prototypes,
        gene_list=gene_list,
        roi_list=roi_list,
        save_dir=ig_save_dir,
        task_name=args.task,
        steps=50)
    print(f"全数据集致病因素识别完成！已保存 Top-K 结果至: {ig_save_dir}")


if __name__ == '__main__':
    args = get_args()
    np.random.seed(123)
    torch.manual_seed(123)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(123)
    print("using {} device".format(device))
    main(args)