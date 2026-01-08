import os
import glob
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
import torchvision.transforms as transforms
from PIL import Image
import numpy as np
import pandas as pd
from vtmae_model import VisionTouchMAE
from torch.utils.tensorboard import SummaryWriter
from torchvision.utils import make_grid
import matplotlib.pyplot as plt

# random seed
torch.manual_seed(42)
np.random.seed(42)

def _sorted_sensor_cols(cols):
    def _num_key(name):
        digits = "".join(ch for ch in str(name) if ch.isdigit())
        return int(digits) if digits else 0
    return sorted(cols, key=_num_key)


class CustomMultiModalDataset(Dataset):
    def __init__(self, img_root="data/video_data", touch_root="data/glove_data",
                 touch_seq_len=8, pressure_dim=5, bend_dim=6, transform=None):
        """
        img_root: 图片数据根目录，示例：
                  data/video_data/video_data_<timestamp>/color_frames/
        touch_root: 触觉数据所在目录，示例：
                  data/glove_data/filtered_glove_data_<timestamp>.csv
        说明：每个时间戳文件夹下的图片数为 N，触觉 CSV 中有 N*touch_seq_len 行数据，
              每张图片对应 touch_seq_len 组触觉数据，每组由压力与弯曲度两部分组成。
        """
        self.pairs = []  
        self.touch_seq_len = touch_seq_len
        self.pressure_dim = pressure_dim
        self.bend_dim = bend_dim
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
        ]) if transform is None else transform

        timestamp_folders = glob.glob(os.path.join(img_root, "video_data_*"))
        for folder in timestamp_folders:
            if not os.path.isdir(folder):
                continue
            color_dir = os.path.join(folder, "color_frames")
            if not os.path.isdir(color_dir):
                continue
            timestamp = os.path.basename(folder).split("video_data_")[-1]
            csv_path = os.path.join(touch_root, f"filtered_glove_data_{timestamp}.csv")
            if not os.path.exists(csv_path):
                print(f"未找到触觉数据文件: {csv_path}")
                continue

            df = pd.read_csv(csv_path)
            pressure_cols = _sorted_sensor_cols([c for c in df.columns if str(c).startswith("P")])
            bend_cols = _sorted_sensor_cols([c for c in df.columns if str(c).startswith("B")])
            if pressure_cols and bend_cols:
                if len(pressure_cols) < pressure_dim or len(bend_cols) < bend_dim:
                    print(f"警告：时间戳 {timestamp} 传感器列数不足，pressure={len(pressure_cols)} bend={len(bend_cols)}，"
                          f"期望 pressure={pressure_dim} bend={bend_dim}，将跳过该序列。")
                    continue
                pressure_data = df[pressure_cols[:pressure_dim]].values
                bend_data = df[bend_cols[:bend_dim]].values
            else:
                sensor_data = df.iloc[:, 1:].values
                need_dim = pressure_dim + bend_dim
                if sensor_data.shape[1] < need_dim:
                    print(f"警告：时间戳 {timestamp} 触觉维度不足，实际 {sensor_data.shape[1]}，期望 {need_dim}，将跳过该序列。")
                    continue
                pressure_data = sensor_data[:, :pressure_dim]
                bend_data = sensor_data[:, pressure_dim:pressure_dim + bend_dim]
            img_paths = sorted(glob.glob(os.path.join(color_dir, "*")))
            num_img = len(img_paths)
            expected = num_img * touch_seq_len
            data_rows = min(pressure_data.shape[0], bend_data.shape[0])
            sample_count = num_img if data_rows == expected else min(num_img, data_rows // touch_seq_len)
            if data_rows != expected:
                print(f"警告：时间戳 {timestamp} 下图片数 ({num_img}) 与触觉数据数 ({data_rows}) 不匹配，"
                      f"期望触觉数据行为图片数的 {touch_seq_len} 倍。将取前 {sample_count} 张图片。")
            for i in range(sample_count):
                start = i * touch_seq_len
                end = (i + 1) * touch_seq_len
                pressure_group = pressure_data[start:end]
                bend_group = bend_data[start:end]
                self.pairs.append((img_paths[i], pressure_group, bend_group))
    
    def __len__(self):
        return len(self.pairs)
    
    def __getitem__(self, idx):
        img_path, pressure_group, bend_group = self.pairs[idx]
        image = Image.open(img_path).convert("RGB")
        if self.transform:
            image = self.transform(image)
        pressure_tensor = torch.tensor(pressure_group, dtype=torch.float32) / 1000
        bend_tensor = torch.tensor(bend_group, dtype=torch.float32) / 1000
        return image, pressure_tensor, bend_tensor

if __name__ == "__main__":
    # dataset and dataLoader
    dataset = CustomMultiModalDataset(img_root="data/video_data", touch_root="data/glove_data",
                                      touch_seq_len=8, pressure_dim=5, bend_dim=6)
    test_loader = DataLoader(dataset, batch_size=8, shuffle=True, num_workers=4)
    for batch_idx, (images, pressure_data, bend_data) in enumerate(test_loader):
        print(f"Test Batch {batch_idx}: images {images.shape}, pressure {pressure_data.shape}, bend {bend_data.shape}")
        break

    # setting
    num_epochs = 500
    batch_size = 32
    learning_rate = 1e-4
    # learning_rate = 1e-5
    
    train_loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=4)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    log_dir = "logs/visiontouch_mae06"
    writer = SummaryWriter(log_dir=log_dir)

    model = VisionTouchMAE(
        img_size=224, patch_size=16, in_chans=3,
        embed_dim=1024, depth=24, num_heads=16,
        decoder_embed_dim=512, decoder_depth=8, decoder_num_heads=16,
        mlp_ratio=4., norm_layer=nn.LayerNorm, norm_pix_loss=False,
        touch_seq_len=8, pressure_dim=5, bend_dim=6
    )
    model = model.to(device)
    model = nn.DataParallel(model, device_ids=[0, 1, 2, 3])
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)

    global_step = 0

    # train
    for epoch in range(num_epochs):
        model.train()
        epoch_loss = 0.0
        for batch_idx, (img, pressure, bend) in enumerate(train_loader):

            img = img.to(device)
            pressure = pressure.to(device)  # pressure: [N, 8, 5]
            bend = bend.to(device)          # bend: [N, 8, 6]

            optimizer.zero_grad()
            loss, pred_v, pred_p, pred_b, mask_v, mask_p, mask_b = model(
                img, pressure, bend, mask_ratio_v=0.75, mask_ratio_p=0.5, mask_ratio_b=0.5
            )
            loss = loss.mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            epoch_loss += loss.item()
            global_step += 1

            # tensorboard loss
            if (batch_idx + 1) % 10 == 0:
                writer.add_scalar("Train/Loss", loss.item(), global_step)
                print(f"Epoch [{epoch+1}/{num_epochs}], Batch [{batch_idx+1}/{len(train_loader)}], Loss: {loss.item():.4f}")

            # write img, touch, recon_img, recon_touch to tensorboard
            if batch_idx == 0:
                if hasattr(model, "module"):
                    recon_img, recon_pressure, recon_bend = model.module.reconstruct(img, pressure, bend)
                else:
                    recon_img, recon_pressure, recon_bend = model.reconstruct(img, pressure, bend)
                # img tensor -->grid
                img_grid = make_grid(img.cpu(), nrow=4, normalize=True, scale_each=True)
                recon_grid = make_grid(recon_img.cpu(), nrow=4, normalize=True, scale_each=True)
                writer.add_image("Train/InputImages", img_grid, global_step)
                writer.add_image("Train/ReconstructedImages", recon_grid, global_step)
                # touch
                original_pressure = pressure[0].detach().cpu().numpy()
                original_bend = bend[0].detach().cpu().numpy()
                recon_pressure = recon_pressure.detach().cpu().numpy()
                recon_bend = recon_bend.detach().cpu().numpy()
                original_touch = np.concatenate([original_pressure, original_bend], axis=1)
                recon_touch = np.concatenate([recon_pressure, recon_bend], axis=1)
                # plot touch
                touch_seq_len, touch_dim = original_touch.shape
                ncols = 5
                nrows = int(np.ceil(touch_dim / ncols))
                fig, axs = plt.subplots(nrows, ncols, figsize=(ncols * 3, nrows * 3))
                axs = axs.flatten()
                x = np.arange(touch_seq_len)
                for i in range(touch_dim):
                    label = f"P{i+1}" if i < original_pressure.shape[1] else f"B{i - original_pressure.shape[1] + 1}"
                    axs[i].plot(x, original_touch[:, i], 'o--', label='Original')
                    axs[i].plot(x, recon_touch[:, i], 's-', label='Reconstructed')
                    axs[i].set_title(label)
                    axs[i].set_xlabel('Sequence Index')
                    axs[i].set_ylabel('Value')
                    axs[i].legend()
                # hide unused figure
                for i in range(touch_dim, len(axs)):
                    axs[i].axis('off')
                fig.suptitle("Touch Reconstruction (first sample)", fontsize=16)
                writer.add_figure("Train/TouchReconstruction", fig, global_step)
                plt.close(fig)
        
        avg_loss = epoch_loss / len(train_loader)
        print(f"Epoch [{epoch+1}/{num_epochs}] 平均 Loss: {avg_loss:.4f}")
        writer.add_scalar("Train/EpochLoss", avg_loss, epoch+1)
    
    writer.close()
    torch.save(model.state_dict(), "visiontouch_mae06.pth")
