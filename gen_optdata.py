import torch
from torch.utils.data import DataLoader
import torch.nn.functional as F
from scipy.io import loadmat
import os

from model.data_processing import MatDataset
from model.initial_parameter import parse_args
from model.meta_ONN import conv_ONN, pre_process
from model.function import make_path, set_seed

args = parse_args()
set_seed(0)

# environment setting
if torch.cuda.is_available():
    print("GPU is available")
    print(f"GPU name: {torch.cuda.get_device_name(0)}")
else:
    print("GPU is not available")
args.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# 原始 MNIST 实验数据集（光学那一套）
train_dataset = MatDataset(r'E:\xdl\meta_ONN\ONN_exp\dataset\train_data')
test_dataset  = MatDataset(r'E:\xdl\meta_ONN\ONN_exp\dataset\test_data')

# DataLoader（这里只是为了方便遍历，不需要大 batch）
train_loader = DataLoader(train_dataset, batch_size=1, shuffle=False)
test_loader  = DataLoader(test_dataset,  batch_size=1, shuffle=False)

# load metaphase
meta_data = loadmat('fab_pha.mat')
meta_pha = meta_data['fab_pha']
meta_pha = torch.tensor(meta_pha, dtype=torch.float32, device=args.device)

# define model（编码器）
sim_encode = conv_ONN(args, meta_pha, batch=1).to(device=args.device)
exp_encode = pre_process(batch=1).to(device=args.device)

# 保存目录（这次直接存成一个 .pt，而不是一堆 .mat）
hybrid_root = r'E:\xdl\meta_ONN\MOVP_MNIST\dataset'
make_path(hybrid_root)
train_save_path = os.path.join(hybrid_root, 'train_noise_0_0.1.pt')
test_save_path  = os.path.join(hybrid_root, 'test_noise_0_0.1.pt')

################################
#        生成 train 数据        #
################################
print("===== Generating train_hybrid.pt =====")

all_train_obj = []
all_train_labels = []
all_train_sim = []
all_train_exp = []

sim_encode.eval()
exp_encode.eval()

with torch.no_grad():
    for idx, data in enumerate(train_loader, 1):
        obj = data['obj'].to(device=args.device)          # [1, 1, H, W]
        label = data['label'].to(device=args.device)      # [1] 或 [1,1]
        exp_conv = data['opt_conv'].to(device=args.device)

        labels = label.view(-1)                           # [1]

        # 光学编码
        input_obj = F.interpolate(
            obj, size=(args.neareat_size, args.neareat_size), mode='nearest'
        )                                                 # [1,1,h,w]
        train_sim = sim_encode(input_obj.squeeze(1))      # [1, D_sim]
        train_exp = exp_encode(exp_conv.squeeze(1))       # [1, D_exp]

        # 存到 list 里，后面一起 stack
        all_train_obj.append(obj.squeeze(0).squeeze(0).cpu())        # [H, W]
        all_train_labels.append(labels.cpu())                         # [1]
        all_train_sim.append(train_sim.squeeze(0).cpu())              # [D_sim]
        all_train_exp.append(train_exp.squeeze(0).cpu())              # [D_exp]

        if idx % 1000 == 0:
            print(f"  processed {idx} train samples")

# 堆成大 tensor
all_train_obj    = torch.stack(all_train_obj)            # [N, H, W]
all_train_labels = torch.cat(all_train_labels)           # [N]
all_train_sim    = torch.stack(all_train_sim)            # [N, D_sim]
all_train_exp    = torch.stack(all_train_exp)            # [N, D_exp]

torch.save(
    {
        'obj': all_train_obj,          # 如果后面不用原始 obj，也可以不存
        'label': all_train_labels,
        'sim_encode': all_train_sim,
        'exp_encode': all_train_exp,
    },
    train_save_path
)

print(f"Saved train hybrid data to: {train_save_path}")
print(f"  N_train = {all_train_labels.shape[0]}")

################################
#        生成 test 数据         #
################################
print("===== Generating test_hybrid.pt =====")

all_test_obj = []
all_test_labels = []
all_test_sim = []
all_test_exp = []

with torch.no_grad():
    for idx, tdata in enumerate(test_loader, 1):
        t_obj = tdata['obj'].to(device=args.device)
        t_label = tdata['label'].to(device=args.device)
        texp_conv = tdata['opt_conv'].to(device=args.device)

        t_labels = t_label.view(-1)

        tinput_obj = F.interpolate(
            t_obj, size=(args.neareat_size, args.neareat_size), mode='nearest'
        )
        test_sim = sim_encode(tinput_obj.squeeze(1))
        test_exp = exp_encode(texp_conv.squeeze(1))

        all_test_obj.append(t_obj.squeeze(0).squeeze(0).cpu())
        all_test_labels.append(t_labels.cpu())
        all_test_sim.append(test_sim.squeeze(0).cpu())
        all_test_exp.append(test_exp.squeeze(0).cpu())

        if idx % 1000 == 0:
            print(f"  processed {idx} test samples")

all_test_obj    = torch.stack(all_test_obj)
all_test_labels = torch.cat(all_test_labels)
all_test_sim    = torch.stack(all_test_sim)
all_test_exp    = torch.stack(all_test_exp)

torch.save(
    {
        'obj': all_test_obj,
        'label': all_test_labels,
        'sim_encode': all_test_sim,
        'exp_encode': all_test_exp,
    },
    test_save_path
)

print(f"Saved test hybrid data to: {test_save_path}")
print(f"  N_test = {all_test_labels.shape[0]}")
print("===== Done. =====")
