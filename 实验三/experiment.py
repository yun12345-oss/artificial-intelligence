"""CIFAR-10 三层 CNN 与 ResNet-18 对照实验。运行命令见 README.md。"""

import argparse
import csv
import json
import math
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.backends.backend_pdf import PdfPages
from torch import nn
from torch.utils.data import DataLoader, Subset
from torchvision import transforms as T
from torchvision.datasets import CIFAR10
from torchvision.models import ResNet18_Weights, resnet18


# 每组独立训练。配置依次为：增强方式、是否余弦调度、标签平滑系数。
GROUPS = {
    "R0": ("none", False, 0.0), "R1": ("none", False, 0.0),
    "P0": ("none", False, 0.0), "G0": ("none", False, 0.0),
    "G1": ("flip", False, 0.0), "G2": ("crop_flip", False, 0.0),
    "G3": ("crop_flip", True, 0.0), "G4": ("crop_flip", True, 0.05),
}
# 样本编号使用官方训练集的原始下标，均属于固定验证集。
COMPARISONS = [
    ("R0", "R1", 47528), ("R1", "G0", 49336), ("P0", "G0", 8243),
    ("G0", "G1", 24015), ("G1", "G2", 31406), ("G2", "G3", 34345),
    ("G3", "G4", 1958),
]
SEED, BATCH, EPOCHS = 42, 32, 30


def dataset(root, policy="none", test=False):
    ops = []
    if policy == "crop_flip":
        ops.append(T.RandomCrop(32, padding=4))
    if policy in ("flip", "crop_flip"):
        ops.append(T.RandomHorizontalFlip(0.5))
    ops.extend([T.Resize((224, 224), antialias=True), T.ToTensor(),
                T.Normalize((.485, .456, .406), (.229, .224, .225))])
    return CIFAR10(root, train=not test, transform=T.Compose(ops), download=True)


def split(targets):
    """按原实验顺序生成索引，每类留 500 张验证图。"""
    labels = torch.as_tensor(targets)
    rng = torch.Generator().manual_seed(SEED)
    train_ids, val_ids = [], []
    for label in labels.unique(sorted=True):
        ids = torch.where(labels == label)[0]
        ids = ids[torch.randperm(len(ids), generator=rng)].tolist()
        val_ids.extend(ids[:500])
        train_ids.extend(ids[500:])
    return train_ids, val_ids


def model_for(group, initialize=False):
    if group == "R0":
        layers = []
        for cin, cout in [(3, 32), (32, 64), (64, 128)]:
            layers.append(nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1, bias=False),
                                        nn.BatchNorm2d(cout), nn.ReLU(), nn.MaxPool2d(2)))
        return nn.Sequential(*layers, nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(128, 10))
    weights = ResNet18_Weights.IMAGENET1K_V1 if initialize and group != "R1" else None
    model = resnet18(weights=weights)
    model.fc = nn.Linear(model.fc.in_features, 10)
    if group == "P0" and initialize:
        model.requires_grad_(False)
        model.fc.requires_grad_(True)
    return model


def train_epoch(model, loader, opt, scaler, group):
    model.train()
    if group == "P0":
        model.eval()  # 固定主干 BatchNorm 统计量。
        model.fc.train()
    loss_sum = right = count = 0
    for x, y in loader:
        x, y = x.cuda(), y.cuda()
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.float16):
            logits = model(x)
            loss = nn.functional.cross_entropy(logits, y, label_smoothing=GROUPS[group][2])
        # 与原训练脚本一致：先求批量总损失的梯度，解除缩放后再按样本数平均。
        scaler.scale(loss * len(y)).backward()
        scaler.unscale_(opt)
        for param in model.parameters():
            if param.grad is not None:
                param.grad.div_(len(y))
        scaler.step(opt)
        scaler.update()
        count += len(y)
        loss_sum += loss.item() * len(y)
        right += (logits.argmax(1) == y).sum().item()
    return loss_sum / count, right / count


@torch.inference_mode()
def evaluate(model, loader, device, collect=False):
    model.eval()
    total_loss = right = count = 0
    probs = []
    for x, y in loader:
        y = y.to(device)
        logits = model(x.to(device))
        total_loss += nn.functional.cross_entropy(logits, y).item() * len(y)
        right += (logits.argmax(1) == y).sum().item()
        count += len(y)
        if collect:
            probs.append(logits.softmax(1).cpu().numpy())
    return total_loss / count, right / count, np.concatenate(probs) if collect else None


def train(group, root, runs):
    if not torch.cuda.is_available():
        raise RuntimeError("训练需要 CUDA 版 PyTorch 和 NVIDIA GPU。")
    train_ds = dataset(root, GROUPS[group][0])
    val_ds = dataset(root)
    ti, vi = split(train_ds.targets)
    torch.manual_seed(SEED)
    model = model_for(group, initialize=True).cuda()
    head = model[-1] if group == "R0" else model.fc
    head_ids = {id(p) for p in head.parameters()}
    body = [p for p in model.parameters() if p.requires_grad and id(p) not in head_ids]
    opt = torch.optim.AdamW([{"params": body, "lr": .0001}, {"params": head.parameters(), "lr": .001}],
                            weight_decay=.0001)
    scaler = torch.amp.GradScaler("cuda")
    loader = DataLoader(Subset(train_ds, ti), BATCH, shuffle=True, pin_memory=True,
                        generator=torch.Generator().manual_seed(SEED))
    val = DataLoader(Subset(val_ds, vi), BATCH, pin_memory=True)
    dest = runs / group
    dest.mkdir(parents=True, exist_ok=False)
    best = (-1., -float("inf"))
    with (dest / "history.csv").open("w", newline="", encoding="utf-8") as f:
        log = csv.writer(f)
        log.writerow(["epoch", "train_loss", "train_accuracy", "val_loss", "val_accuracy",
                      "lr_body", "lr_head", "epoch_seconds"])
        for epoch in range(1, EPOCHS + 1):
            start = time.perf_counter()
            factor = (1 + math.cos(math.pi * (epoch - 1) / EPOCHS)) / 2 if GROUPS[group][1] else 1.
            for params, rate in zip(opt.param_groups, (.0001, .001)):
                params["lr"] = rate * factor
            tl, ta = train_epoch(model, loader, opt, scaler, group)
            vl, va, _ = evaluate(model, val, "cuda")
            elapsed = time.perf_counter() - start
            if (va, -vl) > best:
                best = va, -vl
                tmp = dest / "best.tmp"
                torch.save({"epoch": epoch, "val_accuracy": va, "val_loss": vl,
                            "model_state_dict": model.state_dict()}, tmp)
                tmp.replace(dest / "best.pt")
            log.writerow([epoch, tl, ta, vl, va, .0001 * factor, .001 * factor, elapsed])
            f.flush()
            print(f"{group} {epoch:02d}/{EPOCHS}  val={va:.2%}", flush=True)


def confusion(labels, probs):
    return np.bincount(10 * labels + probs.argmax(1), minlength=100).reshape(10, 10)


def load_best(group, runs, device):
    checkpoint = torch.load(runs / group / "best.pt", map_location="cpu", weights_only=True)
    model = model_for(group)
    model.load_state_dict(checkpoint["model_state_dict"])
    return model.to(device).eval(), checkpoint["epoch"]


def grad_cam(model, group, image, label):
    layer = model[2] if group == "R0" else model.layer4[-1]
    features = []
    hook = layer.register_forward_hook(lambda module, inputs, output: features.append(output))
    try:
        score = model(image)[0, label]
    finally:
        hook.remove()
    activation = features[0]
    grad, = torch.autograd.grad(score, activation)
    heat = (grad.mean((2, 3), keepdim=True) * activation).sum(1, keepdim=True).relu()
    heat = nn.functional.interpolate(heat, (224, 224), mode="bilinear", align_corners=False)
    return (heat / heat.max().clamp_min(1e-12)).detach().cpu().numpy()[0, 0]


def compare_figure(pdf, a, b, index, ds, position, probs, matrices, runs, device):
    fig = plt.figure(figsize=(15, 4.5), constrained_layout=True)
    grid = fig.add_gridspec(2, 5)
    acc_ax = fig.add_subplot(grid[0, 0])
    loss_ax = fig.add_subplot(grid[1, 0])
    axes = [acc_ax] + [fig.add_subplot(grid[:, j]) for j in range(1, 5)]
    for group in (a, b):
        with (runs / group / "history.csv").open(encoding="utf-8-sig") as f:
            rows = list(csv.DictReader(f))
        epochs = [int(r["epoch"]) for r in rows]
        for k, name, ls in [("train_accuracy", "train", "--"), ("val_accuracy", "val", "-")]:
            axes[0].plot(epochs, [100 * float(r[k]) for r in rows], ls, label=f"{group} {name}")
        loss_ax.plot(epochs, [float(r["val_loss"]) for r in rows], label=group)
    loss_ax.set(xlabel="Epoch", ylabel="Validation CE")
    loss_ax.legend(fontsize=7)
    axes[0].set(ylabel="Accuracy (%)")
    axes[0].legend(fontsize=7)
    delta = matrices[b] - matrices[a]
    bound = max(1, abs(delta).max())
    display = axes[1].imshow(delta, cmap="PRGn", vmin=-bound, vmax=bound)
    axes[1].set(title=f"{b} minus {a}", xlabel="Prediction", ylabel="True class")
    fig.colorbar(display, ax=axes[1], shrink=.6)
    x, label = ds[index]
    axes[2].imshow(ds.data[index])
    axes[2].set_title(f"#{index}: {ds.classes[label]}")
    for axis, group in zip(axes[3:], (a, b)):
        model, _ = load_best(group, runs, device)
        heat = grad_cam(model, group, x[None].to(device), label)
        axis.imshow(ds.data[index], extent=(0, 224, 224, 0))
        axis.imshow(heat, cmap="jet", vmin=0, vmax=1, alpha=.45, extent=(0, 224, 224, 0))
        scores = probs[group][position]
        axis.set_title(f"{group}: {ds.classes[scores.argmax()]} {scores.max():.2%}", fontsize=10)
    for axis in axes[2:]:
        axis.axis("off")
    pdf.savefig(fig)
    plt.close(fig)



def save_confusion_png(matrix, classes, group, test, path):
    """绘制绝对张数矩阵；行是真实类别，列是预测类别。"""
    from matplotlib import font_manager
    from matplotlib.colors import PowerNorm

    installed = {face.name for face in font_manager.fontManager.ttflist}
    chinese = next((name for name in ("Microsoft YaHei", "Noto Sans CJK SC", "SimHei",
                                     "PingFang SC") if name in installed), None)
    labels = list("飞机 汽车 鸟 猫 鹿 狗 蛙 马 船 卡车".split()) if chinese else classes
    if chinese:
        split_name = "官方测试集" if test else "验证集"
        title = f"{group} ｜ {split_name}混淆矩阵"
        xlabel, ylabel, units = "预测类别", "真实类别", "张数"
        sample_label, score_label = "判对", "总体准确率"
    else:
        title = f"{group} | " + ("Official test" if test else "Validation") + " confusion matrix"
        xlabel, ylabel, units = "Predicted class", "True class", "Count"
        sample_label, score_label = "Correct", "Accuracy"
    font = {"font.family": chinese} if chinese else {}
    total, correct = int(matrix.sum()), int(matrix.trace())
    with plt.rc_context(font):
        fig, ax = plt.subplots(figsize=(8.1, 7.2))
        fig.subplots_adjust(left=.14, right=.90, bottom=.12, top=.85)
        fig.text(.12, .952, title, fontsize=20, fontweight="bold", color="#41245c")
        fig.text(.12, .90, f"{sample_label}  {correct:,} / {total:,}       "
                 f"{score_label}  {correct / total:.2%}", fontsize=12, color="#50495a")
        # 每张图固定同一划分的色阶，突出较少见的误判方向。
        norm = PowerNorm(.55, vmin=0, vmax=int(matrix.sum(axis=1).max()))
        image = ax.imshow(matrix, cmap="Purples", norm=norm, interpolation="nearest")
        ax.set(xticks=range(10), yticks=range(10), xticklabels=labels, yticklabels=labels,
               xlabel=xlabel, ylabel=ylabel)
        if not chinese:
            ax.tick_params(axis="x", labelrotation=40)
        ax.set_xticks(np.arange(11) - .5, minor=True)
        ax.set_yticks(np.arange(11) - .5, minor=True)
        ax.grid(which="minor", color="white", linewidth=.85)
        ax.tick_params(which="both", length=0, pad=6)
        ax.xaxis.labelpad = ax.yaxis.labelpad = 9
        for spine in ax.spines.values():
            spine.set_visible(False)
        for (row, col), value in np.ndenumerate(matrix):
            shade = image.cmap(norm(value))
            luminance = .2126 * shade[0] + .7152 * shade[1] + .0722 * shade[2]
            ax.text(col, row, str(value), ha="center", va="center", fontsize=10,
                    color="white" if luminance < .53 else "#33283c")
        bar = fig.colorbar(image, ax=ax, fraction=.039, pad=.04)
        bar.set_label(units)
        bar.outline.set_visible(False)
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=190, facecolor="white",
                    metadata={"Group": group, "Split": "test" if test else "validation",
                              "ClassOrder": json.dumps(list(classes)),
                              "ConfusionMatrix": json.dumps(matrix.tolist())})
        plt.close(fig)


def report(root, runs, plots, output):
    output.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    val = dataset(root)
    _, ids = split(val.targets)
    labels = np.asarray(val.targets)[ids]
    loader = DataLoader(Subset(val, ids), BATCH)
    validation, probabilities, matrices = {}, {}, {}
    for group in GROUPS:
        model, epoch = load_best(group, runs, device)
        loss, acc, p = evaluate(model, loader, device, collect=True)
        probabilities[group] = p
        matrices[group] = confusion(labels, p)
        validation[group] = {"epoch": int(epoch), "correct": int(matrices[group].trace()),
                             "accuracy_pct": round(100 * acc, 2), "cross_entropy": round(loss, 4)}
    pairs = {}
    for a, b, _ in COMPARISONS:
        old = probabilities[a].argmax(1) == labels
        new = probabilities[b].argmax(1) == labels
        pairs[f"{a}->{b}"] = {"fixed": int((~old & new).sum()), "new_errors": int((old & ~new).sum())}
    g3, g4 = probabilities["G3"], probabilities["G4"]
    high = (g3.argmax(1) != labels) & (g3.max(1) >= .99)
    high4 = (g4.argmax(1) != labels) & (g4.max(1) >= .99)
    pos = ids.index(1958)
    confidence = {"threshold": .99, "G3_errors_at_threshold": int(high.sum()),
                  "G4_errors_at_threshold": int(high4.sum()),
                  "G3_high_errors_fixed_by_G4": int((high & (g4.argmax(1) == labels)).sum()),
                  "sample_index": 1958, "true": val.classes[labels[pos]],
                  "G3_prediction": val.classes[g3[pos].argmax()], "G3_confidence": round(float(g3[pos].max()), 6),
                  "G4_prediction": val.classes[g4[pos].argmax()], "G4_confidence": round(float(g4[pos].max()), 6)}
    test = dataset(root, test=True)
    final, _ = load_best("G4", runs, device)
    _, acc, p = evaluate(final, DataLoader(test, BATCH), device, collect=True)
    matrix = confusion(np.asarray(test.targets), p)
    test_result = {"group": "G4", "samples": len(test), "correct": int(matrix.trace()),
                   "accuracy_pct": round(100 * acc, 2), "class_order": test.classes,
                   "class_accuracy_pct": (100 * matrix.diagonal() / matrix.sum(1)).round(2).tolist(),
                   "confusion_true_by_predicted": matrix.tolist(),
                   "sample_61": {"true": test.classes[test.targets[61]],
                                 "prediction": test.classes[p[61].argmax()],
                                 "confidence": round(float(p[61].max()), 6)}}
    result = {"epochs_per_group": EPOCHS, "seed": SEED, "validation_samples": len(ids),
              "validation": validation, "validation_pairs": pairs,
              "validation_confidence": confidence, "official_test": test_result}
    path = output / "results.json"
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"G4 test {matrix.trace()}/{len(test)} = {acc:.2%}; {path}")
    if plots:
        for group, counts in matrices.items():
            save_confusion_png(counts, val.classes, group, False,
                               output / "runs" / group / "val_confusion_matrix.png")
        save_confusion_png(matrix, test.classes, "G4", True,
                           output / "final_test" / "G4_test_confusion_matrix.png")
        with PdfPages(output / "figures.pdf") as pdf:
            for a, b, index in COMPARISONS:
                compare_figure(pdf, a, b, index, val, ids.index(index), probabilities, matrices, runs, device)
            fig, (ax, sample_ax) = plt.subplots(1, 2, figsize=(10, 5), constrained_layout=True)
            ax.imshow(matrix, cmap="Purples")
            ax.set(xticks=range(10), yticks=range(10), xticklabels=test.classes,
                   yticklabels=test.classes, xlabel="Prediction", ylabel="True class",
                   title=f"G4 test accuracy: {acc:.2%}")
            ax.tick_params(axis="x", labelrotation=45)
            for (row, col), value in np.ndenumerate(matrix):
                ax.text(col, row, str(value), ha="center", va="center", fontsize=7,
                        color="white" if value > 500 else "black")
            sample_ax.imshow(test.data[61])
            sample_ax.set_title(f"Test #61: {test.classes[test.targets[61]]} / "
                                f"{test.classes[p[61].argmax()]} {p[61].max():.2%}")
            sample_ax.axis("off")
            pdf.savefig(fig)
            plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["train", "report"])
    parser.add_argument("--groups", nargs="+", choices=list(GROUPS))
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--plots", action="store_true", help="评估时输出各对照的曲线、差值矩阵和 Grad-CAM")
    parser.add_argument("--output", type=Path, default=Path("evaluation"),
                        help="复核结果及图表的输出目录")
    args = parser.parse_args()
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if args.action == "train":
        if args.plots:
            parser.error("--plots 用于 report")
        for group in args.groups or GROUPS:
            train(group, args.data, args.runs)
    else:
        if args.groups:
            parser.error("report 比较全部八组，无需指定 --groups")
        report(args.data, args.runs, args.plots, args.output)


if __name__ == "__main__":
    main()

