import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, Subset, DataLoader
from tqdm import tqdm
from sklearn.metrics import mean_squared_error
from sklearn.metrics import mean_absolute_error
from sklearn.metrics import r2_score
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
import time


# ====================== #
#      配置参数 (Config)  #
# ====================== #
class Config:
    Original_data_path = './dataset/XXXXX.csv'

    input_steps = 8    # 输入时间步长
    output_steps = 3   # 预测未来时间步长
    height = 5         # 风力涡轮机位置
    width = 5          # 风力涡轮机位置
    step_size = 1      # 构建数据集的滑动窗口步长
    in_channels = 1    # 单特征为1

    train_ratio = 0.8  # 训练集比例
    val_ratio = 0.1    # 验证集比例

    dropout_ratio = 0.1    # dropout率
    expanded_dim = 32    # CNN 扩展通道数
    ff_dim = 128         # att前馈层升维通道数
    hidden_dim = 64      # GRU/LSTM 隐藏层维度
    num_GRU_layers = 3   # GRU/LSTM 层数

    best_loss = 10000       # 记录损失
    batch_size = 128        # 批次大小
    learning_rate = 0.0003  # 学习率
    epochs = 200            # 训练轮数

    model_name = f'ESTFN({input_steps},{output_steps},{height},{width})({num_GRU_layers},{expanded_dim},{hidden_dim},{ff_dim})'
    save_path = './train_file_pth/{}.pth'.format(model_name)

    forecastingdata_save_path = "./result/forecasting result/ESTFN.csv"
    origindata_save_path = "./result/forecasting result/original_test_output.csv"

# ====================== #
#      数据集处理          #
# ====================== #
class WindPowerDataset(Dataset):
    def __init__(self, data, config):
        self.input_steps = config.input_steps
        self.output_steps = config.output_steps
        self.height = config.height
        self.width = config.width
        self.stride = config.step_size

        # **(N, 25) -> (N, 5, 5)**
        data = data.reshape(-1, self.height, self.width)

        self.samples = []
        for i in range(0, len(data) - self.input_steps - self.output_steps + 1, self.stride):
            X = data[i: i + self.input_steps]  # (72, 5, 5)
            Y = data[i + self.input_steps: i + self.input_steps + self.output_steps, int((self.height - 1)/2), int((self.width - 1)/2)]  # 中心点 (2,2)

            X = np.expand_dims(X, axis=1)  # (input_steps, 1, height, width)
            self.samples.append((X, Y))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        X, Y = self.samples[index]
        return torch.tensor(X, dtype=torch.float32), torch.tensor(Y, dtype=torch.float32)


# ====================== #
#   LCNN+SAFFN-GRU+TAFFN(C) #
# ====================== #
class LocalCNN(nn.Module):
    def __init__(self, in_channels, expanded_channels):
        super(LocalCNN, self).__init__()
        self.w_expand = nn.Conv2d(in_channels, expanded_channels, kernel_size=1)

        self.w_inn1 = nn.Sequential(
            nn.Conv2d(expanded_channels // 2, expanded_channels // 2, kernel_size=3, padding=1, groups=expanded_channels // 2),
            nn.ReLU(),
            nn.Conv2d(expanded_channels // 2, expanded_channels // 2, kernel_size=1),
            nn.ReLU(),
            nn.Conv2d(expanded_channels // 2, expanded_channels // 2, kernel_size=1)
        )

        self.w_inn2 = nn.Sequential(
            nn.Conv2d(expanded_channels // 2, expanded_channels // 2, kernel_size=3, padding=1, groups=expanded_channels // 2),
            nn.ReLU(),
            nn.Conv2d(expanded_channels // 2, expanded_channels // 2, kernel_size=1),
            nn.ReLU(),
            nn.Conv2d(expanded_channels // 2, expanded_channels // 2, kernel_size=1)
        )

        self.w_press = nn.Conv2d(expanded_channels, expanded_channels, kernel_size=1)

    def forward(self, x):
        B, T, C, H, W = x.shape
        x = x.view(B * T, C, H, W)
        x = self.w_expand(x)
        BT, C1, H, W = x.shape
        F1, F2 = torch.chunk(x, 2, dim=1)
        F3 = F2 + self.w_inn1(F1)
        F4 = F1 + self.w_inn2(F3)
        F_concat = torch.cat([F3, F4], dim=1)
        F_final = self.w_press(F_concat)

        return F_final.view(B, T, C1, H, W)       # C1 = expanded_channels


class SpatialAttention(nn.Module):
    def __init__(self, in_channels, expanded_channels, ff_channels, dropout):
        super().__init__()
        self.w_expand = nn.Conv2d(in_channels, expanded_channels, kernel_size=1)

        self.W_q = nn.Conv2d(expanded_channels, expanded_channels, kernel_size=1)
        self.W_k = nn.Conv2d(expanded_channels, expanded_channels, kernel_size=1)
        self.W_v = nn.Conv2d(expanded_channels, expanded_channels, kernel_size=1)

        self.ff1 = nn.Conv2d(expanded_channels, ff_channels, kernel_size=1)
        self.ff2 = nn.Conv2d(ff_channels, expanded_channels, kernel_size=1)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout2d(dropout)

    def forward(self, x):
        B, T, C, H, W = x.shape
        x = x.view(B * T, C, H, W)
        x = self.w_expand(x)
        BT, C1, H, W = x.shape
        Q = self.W_q(x).view(B * T, C1, H * W)
        K = self.W_k(x).view(B * T, C1, H * W)
        V = self.W_v(x).view(B * T, C1, H * W)
        attn_scores = torch.matmul(Q.transpose(1, 2), K) / (C1 ** 0.5)
        attn_weights = torch.softmax(attn_scores, dim=-1)
        output = torch.matmul(attn_weights, V.transpose(1, 2)).transpose(1, 2)
        output = output.view(B * T, C1, H, W)
        final1 = x + output
        final2 = self.ff2(self.dropout(self.relu(self.ff1(final1))))
        S_final = final2 + final1

        return S_final.view(B, T, C1, H, W)       # C1 = expanded_channels


class TemporalGRU(nn.Module):
    def __init__(self, input_dim, hidden_dim, num_layers):
        super().__init__()
        self.lstm = nn.LSTM(input_dim, hidden_dim, num_layers, batch_first=True)
        self.gru = nn.GRU(input_dim, hidden_dim, num_layers, batch_first=True)

    def forward(self, x):
        # x: (B, T, C)
        out, _ = self.gru(x)

        return out


class TemporalAttention(nn.Module):
    def __init__(self, input_dim, ff_channels, hidden_dim, dropout):
        super().__init__()
        self.W_q = nn.Linear(input_dim, input_dim)
        self.W_k = nn.Linear(input_dim, input_dim)
        self.W_v = nn.Linear(input_dim, input_dim)

        self.fc1 = nn.Linear(input_dim, ff_channels)  # 第一层升维
        self.fc2 = nn.Linear(ff_channels, input_dim)  # 第二层降维
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout)

        self.fc3 = nn.Linear(input_dim, hidden_dim)  # 第三层升维（和gru输出维度一致）

    def forward(self, x):
        # x: (B, T, C)
        Q = self.W_q(x)  # (B, T, C)
        K = self.W_k(x)  # (B, T, C)
        V = self.W_v(x)  # (B, T, C)

        attn_scores = torch.matmul(Q, K.transpose(-2, -1)) / (x.shape[-1] ** 0.5)  # (B, T, T)
        attn_weights = torch.softmax(attn_scores, dim=-1)  # (B, T, T)
        output = torch.matmul(attn_weights, V)  # (B, T, C)
        final1 = x + output
        final2 = self.fc2(self.dropout(self.relu(self.fc1(final1))))
        T_final = final2 + final1
        T_final = self.relu(self.fc3(T_final))

        return T_final


class WindPredictionModel(nn.Module):
    def __init__(self, in_channels=1, input_steps=24, expanded_channels=64, ff_channels=128, dropout=0.1, hidden_dim=128, output_dim=3, num_GRU_layers=1):
        super().__init__()
        self.local_cnn = LocalCNN(in_channels, expanded_channels)
        self.spatial_attn = SpatialAttention(in_channels, expanded_channels, ff_channels, dropout)
        self.temporal_GRU = TemporalGRU(expanded_channels, hidden_dim, num_GRU_layers)
        self.temporal_attn = TemporalAttention(expanded_channels, ff_channels, hidden_dim, dropout)
        # 可学习融合权重参数，初始化为 0.0（sigmoid(0.0)=0.5）
        self.alpha_spatial = nn.Parameter(torch.tensor(0.0))
        self.alpha_temporal = nn.Parameter(torch.tensor(0.0))

        self.fc = nn.Linear(input_steps * hidden_dim, output_dim)
        self.fc1 = nn.Linear(hidden_dim, output_dim)
        self.relu = nn.ReLU()

    def forward(self, x):
        F_final = self.local_cnn(x)
        S_final = self.spatial_attn(x)

        a = torch.sigmoid(self.alpha_spatial)  # a is between 0 and 1
        b = 1 - a
        S_x = a * F_final + b * S_final

        B, T, C1, H, W = S_x.shape
        S_x = S_x[:, :, :, H//2, W//2]
        L_final = self.temporal_GRU(S_x)
        T_final = self.temporal_attn(S_x)

        c = torch.sigmoid(self.alpha_temporal)  # c is between 0 and 1
        d = 1 - c
        ST_x = c * L_final + d * T_final

        context = torch.sum(ST_x, dim=1)
        final_final = self.relu(self.fc1(context))

        return final_final


def _r2_score(y_true, y_pred):
    R2_each_step = []
    for i in range(y_true.shape[1]):
        R2_each_step.append(r2_score(y_true[:, i], y_pred[:, i]))
    R2 = np.mean(R2_each_step)
    return R2, R2_each_step


def Index_of_agreement(y_true, y_pred):
    IA_each_step = []
    for i in range(y_true.shape[1]):
        IA_each_step.append(1 - (sum((y_true[:, i] - y_pred[:, i])**2)/sum((abs(y_pred[:, i] - np.mean(y_true[:, i])) + abs(y_true[:, i] - np.mean(y_true[:, i])))**2)))
    IA = np.mean(IA_each_step)
    return IA, IA_each_step


def compute_derivative_loss(preds, targets): # 将目标和预测的时间一阶差值（也就是变化速度）加入损失函数中，强化模型对“变化趋势”的学习
    pred_diff = preds[:, 1:] - preds[:, :-1]
    target_diff = targets[:, 1:] - targets[:, :-1]
    return pred_diff, target_diff


# ====================== #
#   训练和验证函数      #
# ====================== #
def train_and_evaluate(model, train_loader, val_loader, config):
    start_time = time.time()
    print("cuda.is_available:", torch.cuda.is_available())
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    criterion1 = nn.SmoothL1Loss(beta=0.2)
    criterion2 = nn.MSELoss()


    optimizer = optim.AdamW(model.parameters(), lr=config.learning_rate)

    best_loss = config.best_loss
    for epoch in range(config.epochs):
        model.train()
        train_loss = 0
        train_bar = tqdm(train_loader)  # 形成进度条
        for X, Y in train_bar:
            X, Y = X.to(device), Y.to(device)
            optimizer.zero_grad()
            preds = model(X)
            pred_diff, target_diff = compute_derivative_loss(preds, Y)
            loss = criterion1(preds, Y) + criterion2(pred_diff, target_diff)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()
        train_loss /= len(train_bar)

        # 评估验证集
        model.eval()
        val_loss = 0
        with torch.no_grad():
            val_bar = tqdm(val_loader)
            for X, Y in val_bar:
                X, Y = X.to(device), Y.to(device)
                preds = model(X)
                pred_diff, target_diff = compute_derivative_loss(preds, Y)
                val_loss += (criterion1(preds, Y) + criterion2(pred_diff, target_diff)).item()
        val_loss /= len(val_bar)

        if val_loss < best_loss:
            best_loss = val_loss
            torch.save(model.state_dict(), config.save_path)

        print(f"Epoch {epoch + 1}/{config.epochs}, Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}")

    process_time = time.time() - start_time
    print(f"Data processing took {process_time:.2f} seconds")
    print('Finished Training')


def model_test(model, test_loader, config):
    start_time = time.time()
    print("cuda.is_available:", torch.cuda.is_available())
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 载入pth训练文件，在测试集上进行预测
    model_char = torch.load(config.save_path)
    model.load_state_dict(model_char)
    model.to(device)

    all_predictions = []  # 保存所有预测结果
    all_targets = []  # 保存所有真实值
    # 测试
    model.eval()
    with torch.no_grad():
        test_bar = tqdm(test_loader)
        for X, Y in test_bar:
            X, Y = X.to(device), Y.to(device)
            preds = model(X)
            all_predictions.append(preds.cpu())  # 转到 CPU  # 保存每批次结果
            all_targets.append(Y.cpu())

    process_time = time.time() - start_time
    print(f"Data processing took {process_time:.2f} seconds")
    # 将所有批次拼接成一个大张量
    all_predictions = torch.cat(all_predictions, dim=0)  # [num_samples, num_outputs]
    all_targets = torch.cat(all_targets, dim=0)          # [num_samples, num_outputs]

    # 预测值及真实值
    y_test_pred = all_predictions.cpu().detach().numpy()   # .cpu() GPU上的tensor张量无法转为numpy格式，那我们把它转到CPU上即可
    y1 = all_targets.cpu().detach().numpy()
    print("y_test_pred.shape:", y_test_pred.shape)
    print("y_test.shape", y1.shape)

    # 保存数据
    # forecastingdata = pd.DataFrame(data=y_test_pred)
    # forecastingdata.to_csv(config.forecastingdata_save_path)
    # origindata = pd.DataFrame(data=y1)
    # origindata.to_csv(config.origindata_save_path)

    # 评价指标
    RMSE = pow(mean_squared_error(y1[:, :], y_test_pred[:, :]), 0.5)
    MAE = mean_absolute_error(y1[:, :], y_test_pred[:, :])
    IA, IA_each_step = Index_of_agreement(y1, y_test_pred)
    R2, R2_each_step = _r2_score(y1, y_test_pred)


    return RMSE, MAE, IA, R2


if __name__ == "__main__":

    config = Config()

    # ====================== #
    #   加载数据 & 训练模型     #
    # ====================== #
    df_data = pd.read_table(config.Original_data_path, encoding='gb2312', sep=',')
    del df_data["Time"]

    dummy_data = np.array(df_data)
    dataset = WindPowerDataset(dummy_data, config)

    # **按时间顺序划分数据**
    total_samples = len(dataset)
    train_size = int(config.train_ratio * total_samples)
    val_size = int(config.val_ratio * total_samples)
    test_size = total_samples - train_size - val_size

    train_dataset = Subset(dataset, range(train_size))
    val_dataset = Subset(dataset, range(train_size, train_size + val_size))
    test_dataset = Subset(dataset, range(train_size + val_size, len(dataset)))
    print(f"训练集大小: {len(train_dataset)}, 验证集大小: {len(val_dataset)}, 测试集大小: {len(test_dataset)}")

    train_loader = DataLoader(train_dataset, batch_size=config.batch_size, shuffle=False)
    val_loader = DataLoader(val_dataset, batch_size=config.batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=config.batch_size, shuffle=False)

    # **初始化模型并训练**
    model = WindPredictionModel(in_channels=config.in_channels, input_steps=config.input_steps, expanded_channels=config.expanded_dim,
                                hidden_dim=config.hidden_dim, num_GRU_layers=config.num_GRU_layers, output_dim=config.output_steps,
                                ff_channels=config.ff_dim, dropout=config.dropout_ratio)

    print(f"参数量: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")

    train_and_evaluate(model, train_loader, val_loader, config)
    model_test(model, test_loader, config)




