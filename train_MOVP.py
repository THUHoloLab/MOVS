import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
import matplotlib.pyplot as plt
import os
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
import numpy as np
import time

from model.data_processing import TrainDataset, TestDataset
from model.initial_parameter import parse_args
from model.digital_classify import classifier_MOVP
from model.function import make_path, set_seed

args = parse_args()

set_seed(0)

# environment setting
if torch.cuda.is_available():
    print("GPU is available")
    print(f"GPU name: {torch.cuda.get_device_name(0)}")
else:
    print("GPU is not available")
# args.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
args.device = torch.device('cpu')

saving_path = r'E:\xdl\meta_ONN\MOVP_MNIST\major_revision\save_results'
# path for saving result
save_model_dir = os.path.join(saving_path, 'result_MOVP_sim')
make_path(save_model_dir)
best_model_path = os.path.join(save_model_dir, "best_model.pth")

# 加载MNIST实验数据集
train_dataset = TrainDataset(r'E:\xdl\meta_ONN\MOVP_MNIST\dataset\train_hybrid.pt')
test_dataset = TestDataset(r'E:\xdl\meta_ONN\MOVP_MNIST\dataset\test_hybrid.pt')

# 划分数据集进行训练验证
total_len = len(train_dataset)
train_len = int(total_len * 0.9)
val_len = total_len - train_len
train_set, val_set = random_split(train_dataset, [train_len, val_len])

#DataLoader
train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True, drop_last=True)
val_loader = DataLoader(val_set, batch_size=args.batch_size, shuffle=False, drop_last=False)
test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False, drop_last=False)

#define model
size_encode = 14*14*9
meta_decode = classifier_MOVP(size_img=size_encode, num_class=10).to(device=args.device)

#loss function
loss_function = nn.CrossEntropyLoss(label_smoothing=0.05).to(device=args.device)

##optimizer
optimizer = torch.optim.Adam(meta_decode.parameters(), lr=args.learning_rate)

# scheduler
lr_scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=args.lr_decay_epoch, gamma=args.lr_decay_rate)

# save data
save_train_loss = {'train_loss': [], 'train_acc': []}
save_val_loss = {'val_loss': [], 'val_acc': []}
save_test_loss = {'test_loss': [], 'test_acc': []}

best_val_accuracy = 0.0
epoch_times = []

for epoch in range(1, args.num_epochs+1):
    meta_decode.train(True)
    train_totalLoss, train_correct = 0.0, 0
    seen_samples = 0

    # 仅 GPU 训练需要同步
    if torch.cuda.is_available() and args.device.type == "cuda":
        torch.cuda.synchronize(args.device)

    epoch_start_time = time.perf_counter()

    for data in train_loader:
        labels = data['label'].to(device=args.device).view(-1)
        train_sim_encode = data['sim_encode'].to(device=args.device)

        train_outputs = meta_decode(train_sim_encode)
        trainloss = loss_function(train_outputs, labels)
        train_predictions = torch.argmax(train_outputs, dim=1)

        optimizer.zero_grad()
        trainloss.backward()
        optimizer.step()

        batch_size = labels.size(0)
        seen_samples += batch_size
        train_correct += (train_predictions == labels).sum().item()
        train_totalLoss += trainloss.item() * batch_size

    # 仅 GPU 训练需要同步
    if torch.cuda.is_available() and args.device.type == "cuda":
        torch.cuda.synchronize(args.device)

    epoch_time = time.perf_counter() - epoch_start_time
    epoch_times.append(epoch_time)

    ave_trainloss = train_totalLoss / seen_samples
    trainAccuracy = train_correct / seen_samples

    save_train_loss['train_loss'].append(ave_trainloss)
    save_train_loss['train_acc'].append(trainAccuracy)

    current_lr = optimizer.param_groups[0]['lr']
    print("[Epoch %d/%d] Train Loss: %.4f, Train Acc: %.4f, LR: %.6f, Train Time: %.2fs" %
          (epoch, args.num_epochs, ave_trainloss, trainAccuracy, current_lr, epoch_time))

    # ===== validation =====
    with torch.no_grad():
        meta_decode.eval()
        val_totalLoss, val_correct, val_totalSamples = 0.0, 0, 0

        for data in val_loader:

            val_labels = data['label'].to(device=args.device).view(-1)
            val_sim_encode = data['sim_encode'].to(device=args.device)

            val_outputs = meta_decode(val_sim_encode)
            valloss = loss_function(val_outputs, val_labels)
            val_predictions = torch.argmax(val_outputs, dim=1)

            batch_size = val_labels.size(0)
            val_totalLoss += valloss.item() * batch_size
            val_totalSamples += batch_size
            val_correct += (val_predictions == val_labels).sum().item()

        ave_valloss = val_totalLoss / val_totalSamples
        valAccuracy = val_correct / val_totalSamples

        save_val_loss['val_loss'].append(ave_valloss)
        save_val_loss['val_acc'].append(valAccuracy)

        print("[Epoch %d/%d] Val Loss: %.4f, Val Acc: %.4f" %
              (epoch, args.num_epochs, ave_valloss, valAccuracy))

    lr_scheduler.step()

    ## 筛选出最佳模型
    if valAccuracy > best_val_accuracy:
        best_val_accuracy = valAccuracy
        torch.save(meta_decode.state_dict(), best_model_path)
        print(f"Best model: {epoch}")

    save_data = {
        'iteration': epoch,
        'model_state_dict': meta_decode.state_dict(),
        'train_loss': save_train_loss,
        'valloss': save_val_loss,
        'epoch_train_times': epoch_times,
    }

    filepath = os.path.join(save_model_dir, f"{epoch}.pth")
    torch.save(save_data, filepath)

# 测试集评估
meta_decode.load_state_dict(torch.load(best_model_path))

with torch.no_grad():
    meta_decode.eval()
    test_totalLoss, test_correct, test_totalSamples = 0.0, 0, 0
    all_preds, all_labels = [], []

    for data in test_loader:

        test_labels = data['label'].to(device=args.device).view(-1)
        test_sim_encode = data['sim_encode'].to(device=args.device)

        test_outputs = meta_decode(test_sim_encode)
        testloss = loss_function(test_outputs, test_labels)
        test_predictions = torch.argmax(test_outputs, dim=1)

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


    # === Confusion Matrix ===
    cm = confusion_matrix(all_labels, all_preds)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=np.arange(10))
    disp.plot(cmap=plt.cm.Blues)
    plt.title("Confusion Matrix on Test Set")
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


