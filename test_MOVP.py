import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
import matplotlib.pyplot as plt
import os
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
import numpy as np
import time
import matplotlib.pyplot as plt
import numpy as np

from model.data_processing import TrainDataset, TestDataset
from model.initial_parameter import parse_args
from model.digital_classify import classifier_MOVP
from model.function import make_path, set_seed

args = parse_args()

set_seed(0)

# environment setting
args.device = torch.device('cpu')
torch.set_num_threads(1)
torch.set_num_interop_threads(1)
print(f"torch num_threads={torch.get_num_threads()}")

saving_path = r'E:\xdl\meta_ONN\MOVP_MNIST\major_revision\save_results'
# path for saving result
save_model_dir = os.path.join(saving_path, 'result_MOVP_sim')
make_path(save_model_dir)
best_model_path = os.path.join(save_model_dir, "MNIST_sim_best_model.pth")

# 加载MNIST实验数据集
train_dataset = TrainDataset(r'E:\xdl\meta_ONN\MOVP_MNIST\dataset\train_hybrid.pt')
test_dataset = TestDataset(r'E:\xdl\meta_ONN\MOVP_MNIST\dataset\test_hybrid.pt')

# 划分数据集进行训练验证
total_len = len(train_dataset)
train_len = int(total_len * 0.9)
val_len = total_len - train_len
train_set, val_set = random_split(train_dataset, [train_len, val_len])

# 原始 test_dataset
test_len = len(test_dataset)
subset_len = 1000
rest_len = test_len - subset_len
test_subset, _ = random_split(test_dataset, [subset_len, rest_len])

#DataLoader
train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True, drop_last=True)
val_loader = DataLoader(val_set, batch_size=args.batch_size, shuffle=False, drop_last=False)
test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False, drop_last=False)

#define model
size_encode = 14*14*9
meta_decode = classifier_MOVP(size_img=size_encode, num_class=10).to(device=args.device)
# ==========================================================
# 计算电子参数 / digital parameters
# ==========================================================
total_params = sum(p.numel() for p in meta_decode.parameters())
print("\n[Electronic / Digital Parameters]")
print(f"  Total parameters:         {total_params:,}")


#loss function
loss_function = nn.CrossEntropyLoss().to(device=args.device)

##optimizer
optimizer = torch.optim.Adam(meta_decode.parameters(), lr=0.0001)

# scheduler
# lr_scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=args.lr_decay_epoch, gamma=args.lr_decay_rate)

# save data
save_train_loss = {'train_loss': [], 'train_acc': []}
save_val_loss = {'val_loss': [], 'val_acc': []}
save_test_loss = {'test_loss': [], 'test_acc': []}

# 测试集评估
meta_decode.load_state_dict(torch.load(best_model_path))

# ========== measurement settings ==========
warmup = 50
measure_frames = len(test_loader)  # 你也可以改成固定 N，比如 500

forward_times_ms = []
all_preds, all_labels = [], []
test_correct = 0

# ========== warmup ==========
with torch.no_grad():
    for i, data in enumerate(test_loader):
        if i >= warmup:
            break
        test_sim_encode = data['exp_encode'].to(args.device)
        _ = meta_decode(test_sim_encode)

with torch.no_grad():
    meta_decode.eval()
    test_totalLoss, test_correct, test_totalSamples = 0.0, 0, 0
    all_preds, all_labels = [], []

    for data in test_loader:
        t0 = time.perf_counter()
        test_labels = data['label'].to(device=args.device).view(-1)
        test_sim_encode = data['sim_encode'].to(device=args.device)
        test_outputs = meta_decode(test_sim_encode)
        t1 = time.perf_counter()
        forward_times_ms.append((t1 - t0) * 1000.0)

        test_predictions = torch.argmax(test_outputs, dim=1)
        testloss = loss_function(test_outputs, test_labels)

        batch_size = test_labels.size(0)
        test_totalSamples += batch_size
        test_totalLoss += testloss.item() * batch_size
        test_correct += (test_predictions == test_labels).sum().item()

        all_preds.extend(test_predictions.cpu().numpy())
        all_labels.extend(test_labels.cpu().numpy())

    ave_testloss = test_totalLoss / test_totalSamples
    testAccuracy = test_correct / test_totalSamples

    save_test_loss['test_loss'].append(ave_testloss)
    save_test_loss['test_acc'].append(testAccuracy)

    print("Test Loss: %.4f, Test Acc: %.4f" % (ave_testloss, testAccuracy))

    ft = np.array(forward_times_ms, dtype=np.float64)
    print("\n[CPU Forward-only Latency]")
    print(f"  Mean: {ft.mean():.3f} ms/frame")

    # === Confusion Matrix ===
    cm = confusion_matrix(all_labels, all_preds)
    fig, ax = plt.subplots(figsize=(8, 8))  # 这里改大小
    # === 设置 Arial ===
    plt.rcParams.update({
        'font.family': 'sans-serif',
        'font.sans-serif': ['Arial']
    })
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=np.arange(10))
    disp.plot(cmap=plt.cm.Blues, ax=ax, colorbar=False)
    # plt.title("Confusion Matrix on Test Set")
    for spine in ax.spines.values():
        spine.set_linewidth(2.5)

    size1 = 26

    for text in disp.text_.ravel():
        text.set_fontsize(size1)
    ax.tick_params(axis='both', which='major', labelsize=size1)
    ax.set_xlabel("Prediction", fontsize=size1)
    ax.set_ylabel("Ground truth", fontsize=size1)
    ax.tick_params(direction='out', width=2.5, length=8, labelsize=size1)
    plt.grid(False)
    plt.tight_layout()
    plt.show()

    # === Per-class accuracy ===
    cm_diag = cm.diagonal()
    cm_sum = cm.sum(axis=1)

    print("\nPer-class Accuracy:")
    for i in range(len(cm_diag)):
        acc_i = cm_diag[i] / cm_sum[i] if cm_sum[i] > 0 else 0.0
        print(f"  Class {i}: {acc_i:.4f} ({cm_diag[i]}/{cm_sum[i]})")

    print(f"\nOverall Accuracy: {testAccuracy:.4f}")

    from scipy.io import savemat

    cm = confusion_matrix(all_labels, all_preds)
    savemat("cm_mnist_sim.mat", {"cm": cm})
