import torch
import numpy as np
import pandas as pd
import os
import matplotlib.pyplot as plt


class StageWiseIG:
    def __init__(self, model):
        self.model = model
        self.model.eval()
        torch.set_grad_enabled(True)

    def integrated_gradients(self, inputs, baseline, target_adj, base_adj, target_label_idx, steps=50):
        device = inputs["fmri"].device
        target_adj = target_adj.to(device)
        base_adj = base_adj.to(device)
        for k in ["fmri", "gene", "smri"]:
            assert inputs[k].shape == baseline[k].shape, f"{k} shape mismatch"
        B = inputs["fmri"].shape[0]
        D = inputs["fmri"].shape[-1]
        N_adj = target_adj.shape[-1]
        with torch.no_grad():
            _, base_extras = self.model(baseline["fmri"], baseline["gene"], baseline["smri"], base_adj)
            _, target_extras = self.model(inputs["fmri"], inputs["gene"], inputs["smri"], target_adj)

        delta_gene = (inputs["gene"] - baseline["gene"]).detach()
        delta_smri = (target_extras["xs_hat"] - base_extras["xs_hat"]).detach()
        delta_fmri = (target_extras["xf_hat"] - base_extras["xf_hat"]).detach()
        alphas = torch.linspace(0, 1, steps, device=device).view(steps, 1, 1, 1)
        scaled_features = {}
        diffs = {}
        for key in ["gene", "smri", "fmri"]:
            base = baseline[key].detach()
            target = inputs[key].detach()
            diff = target - base
            diffs[key] = diff
            scaled_features[key] = base.unsqueeze(0) + alphas * diff.unsqueeze(0)
            scaled_features[key].requires_grad_(True)

        diff_adj = target_adj - base_adj
        scaled_adj = base_adj.unsqueeze(0) + alphas.squeeze(-1) * diff_adj.unsqueeze(0)
        scaled_adj = scaled_adj.reshape(steps * B, N_adj, N_adj)

        fmri_batch = scaled_features["fmri"].view(steps * B, -1, D)
        gene_batch = scaled_features["gene"].view(steps * B, -1, D)
        smri_batch = scaled_features["smri"].view(steps * B, -1, D)
        logits, _ = self.model(fmri_batch, gene_batch, smri_batch, scaled_adj)
        target_scores = logits[:, target_label_idx].sum()
        grads = torch.autograd.grad(outputs=target_scores, inputs=[gene_batch, smri_batch, fmri_batch], create_graph=False)
        attributions = {}
        keys = ["gene", "smri", "fmri"]
        for idx, key in enumerate(keys):
            grad = grads[idx].view(steps, B, -1, D)
            avg_grad = (grad[0] + grad[-1]) / 2.0 + grad[1:-1].sum(dim=0)
            avg_grad = avg_grad / (steps - 1)
            attributions[key] = (diffs[key] * avg_grad).detach().cpu()
        attributions["smri_causal"] = delta_smri.cpu()
        attributions["fmri_causal"] = delta_fmri.cpu()
        return attributions

    def run_from_dataset(self, prototypes, gene_list, roi_list, save_dir, task_name, steps=50):
        full_order = ["NC", "EMCI", "LMCI", "AD"]
        class_0, class_1 = task_name.split('-')
        start_idx, end_idx = full_order.index(class_0), full_order.index(class_1)
        def pack(d): return {k: v.to(next(self.model.parameters()).device).float() for k, v in d.items() if k in ["fmri", "gene", "smri"]}

        stages_to_compute = [(full_order[i], full_order[i + 1]) for i in range(start_idx, end_idx)]
        if end_idx - start_idx > 1:
            stages_to_compute.append((class_0, class_1))
        trajectory = {}
        for s_stage, e_stage in stages_to_compute:
            stage_key = f"{s_stage}_to_{e_stage}"
            trajectory[stage_key] = self.integrated_gradients(
                inputs=pack(prototypes[e_stage]),
                baseline=pack(prototypes[s_stage]),
                target_adj=prototypes[e_stage]["adj"],
                base_adj=prototypes[s_stage]["adj"],
                target_label_idx=1,
                steps=steps)
        self.analyze_and_visualize(trajectory, gene_list, roi_list, os.path.join(save_dir, task_name))
        return trajectory

    def analyze_and_visualize(self, trajectory_attr, gene_list, roi_list, save_dir, custom_genes=None, custom_rois=None, top_k=15):  # 推荐看Top20
        os.makedirs(save_dir, exist_ok=True)
        modalities = ["gene", "smri", "fmri"]
        stage_keys = list(trajectory_attr.keys())
        global_stats = {}
        for mod in modalities:
            all_vals = torch.cat([trajectory_attr[k][mod] for k in stage_keys])
            norms = torch.norm(all_vals, p=2, dim=-1).flatten()
            global_stats[mod] = {"abs_max": torch.quantile(norms, 0.95).item() + 1e-9}

        report_path = os.path.join(save_dir, "Advanced_Trajectory_Report.txt")
        # prev_stage_metrics = {mod: None for mod in modalities}
        with open(report_path, "w", encoding="utf-8") as f:
            f.write("=" * 70 + "\n")
            f.write("HIERARCHICAL NEURO-GENOMIC DYNAMIC DRIVER REPORT\n")
            f.write("=" * 70 + "\n")
            for stage_key in stage_keys:
                f.write(f"\n>>> TRANSITION: {stage_key} <<<\n")
                f.write("-" * 60 + "\n")
                stage_data = trajectory_attr[stage_key]
                stage_dfs = []
                for mod in modalities:
                    raw_attr = stage_data[mod].squeeze()  # Shape: (Nodes, D)
                    patho_raw = torch.clamp(raw_attr, min=0).sum(dim=-1).cpu().numpy()
                    comp_raw = torch.clamp(raw_attr, max=0).sum(dim=-1).cpu().numpy()
                    patho_scaled = (patho_raw / global_stats[mod]["abs_max"])
                    comp_scaled = (comp_raw / global_stats[mod]["abs_max"])

                    names = gene_list if mod == "gene" else roi_list
                    names = names[:len(patho_raw)]
                    vec_sum = patho_scaled + comp_scaled
                    abs_sum = np.abs(patho_scaled) + np.abs(comp_scaled)

                    df = pd.DataFrame({
                        "Modality": mod,
                        "Node_Idx": np.arange(len(patho_raw)),
                        "Name": names,
                        "Patho_Score": patho_scaled,
                        "Comp_Score": comp_scaled,
                        "Vec_Sum": vec_sum,
                        "Abs_Sum": abs_sum
                    })
                    stage_dfs.append(df.copy())
                    target_list = (custom_genes if mod == "gene" else custom_rois)
                    if target_list:
                        df_display = df[df["Name"].isin(target_list)].copy()
                    else:
                        df_display = df.sort_values(by="Vec_Sum", ascending=False).head(top_k)
                    f.write(f"[{mod.upper()}] Drivers\n")
                    header = (
                        f"{'Name':<22}"
                        f"{'Patho':>10}"
                        f"{'Comp':>10}"
                        f"{'Vec_Sum':>10}"
                        f"{'Abs_Sum':>10}\n"
                    )
                    f.write(header)
                    for _, row in df_display.iterrows():
                        f.write(
                            f"{row['Name']:<22}"
                            f"{row['Patho_Score']:10.4f}"
                            f"{row['Comp_Score']:10.4f}"
                            f"{row['Vec_Sum']:10.4f}"
                            f"{row['Abs_Sum']:10.4f}\n"
                        )
                    f.write("\n")

                    # 这里原有调用绘图函数代码保持不变
                    self.plot_scatter_stage(
                        stage_key=stage_key,
                        mod=mod,
                        patho_scaled=patho_scaled,
                        comp_scaled=comp_scaled,
                        importance_scores=df['Vec_Sum'].values,
                        names=names,
                        highlight_list=target_list,
                        save_dir=save_dir)
                consolidated_df = pd.concat(stage_dfs, ignore_index=True)
                csv_path = os.path.join(save_dir, f"{stage_key}_NodeContribution_Report.csv")
                consolidated_df.to_csv(csv_path, index=False)
        print(f"分层高级分析报告已生成: {report_path}")
        print(f"各阶段 CSV 已保存到: {save_dir}")

    def plot_scatter_stage(self, stage_key, mod, patho_scaled, comp_scaled, importance_scores, names, highlight_list, save_dir):
        n = len(patho_scaled)
        current_names = names[:n]
        plt.figure(figsize=(8, 6))
        sc = plt.scatter(patho_scaled, comp_scaled, c=importance_scores, cmap='viridis', alpha=0.7, edgecolors='k', linewidth=0.3)
        cb = plt.colorbar(sc)
        cb.set_label("Score")
        plt.xlabel('Pathogenic Score (+)')
        plt.ylabel('Compensatory Score (-)')
        plt.title(f'{stage_key} - {mod.upper()} Feature Attribution')
        plt.axhline(0, color='gray', linestyle='--', linewidth=0.8)
        plt.axvline(0, color='gray', linestyle='--', linewidth=0.8)
        plt.grid(True, alpha=0.3)
        top_k = min(10, n)
        # top_indices = np.argsort(np.abs(importance_scores))[::-1][:top_k]
        top_indices = np.argsort(importance_scores)[::-1][:top_k]
        for i in top_indices:
            plt.annotate(current_names[i],
                         xy=(patho_scaled[i], comp_scaled[i]),
                         textcoords="offset points",
                         xytext=(5, 5),
                         fontsize=7,
                         color='black',
                         alpha=0.9,
                         arrowprops=dict(arrowstyle='->', color='black', lw=0.5))

        # ----- 如果有自定义列表，用红色额外标注 -----
        if highlight_list:
            for i, name in enumerate(current_names):
                if name in highlight_list:
                    plt.annotate(name,
                                 xy=(patho_scaled[i], comp_scaled[i]),
                                 textcoords="offset points",
                                 xytext=(5, 5),
                                 fontsize=7,
                                 color='red',
                                 alpha=0.9,
                                 arrowprops=dict(arrowstyle='->', color='red', lw=0.8))

        plt.tight_layout()
        scatter_path = os.path.join(save_dir, f"{stage_key}_{mod}_scatter.png")
        plt.savefig(scatter_path, dpi=150)
        plt.close()
        print(f"散点图已保存至: {scatter_path}")