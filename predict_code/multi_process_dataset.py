import torch
import argparse
import torch.backends.cudnn as cudnn
import os
from architecture import *
from utils import save_matv73
import cv2
import numpy as np
import itertools
import math
from torch.multiprocessing import Process, set_start_method
from torch.utils.data import Dataset, DataLoader
import glob

parser = argparse.ArgumentParser(description="SSR Multi-GPU Batch Inference")
parser.add_argument('--method', type=str, default='mst_plus_plus')
parser.add_argument('--pretrained_model_path', type=str, default='predict_code/model_zoo/mst_plus_plus.pth')
parser.add_argument('--dataset_path', type=str, default='/mnt/sdb/Test_dataset/UAVDark135/data_seq')
parser.add_argument('--outf', type=str, default='/mnt/sdb/Test_dataset/UAVDark135_hsi/data_seq')
parser.add_argument('--ensemble_mode', type=str, default='mean')
parser.add_argument('--batch_size', type=int, default=4, help='Image batch size for each GPU')
parser.add_argument('--num_workers', type=int, default=2, help='Dataloader num_workers per GPU')
parser.add_argument('--gpus', type=str, default=None, help='GPU ids, e.g. "0,1,2,3". Default: use all available')
opt = parser.parse_args()

# 保证多进程安全
try:
    set_start_method('spawn')
except RuntimeError:
    pass


def get_sequences(dataset_path):
    """
    返回所有sequence路径（所有一级子文件夹）。
    """
    seqs = [os.path.join(dataset_path, name) for name in os.listdir(dataset_path)
            if os.path.isdir(os.path.join(dataset_path, name))]
    seqs.sort()  # 保证顺序
    return seqs

class ImageListDataset(Dataset):
    def __init__(self, image_files):
        self.image_files = sorted(image_files)

    def __len__(self):
        return len(self.image_files)

    def __getitem__(self, idx):
        img_path = self.image_files[idx]
        bgr = cv2.imread(img_path)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        rgb = np.float32(rgb)
        rgb = (rgb - rgb.min()) / (rgb.max() - rgb.min() + 1e-8)
        rgb = np.transpose(rgb, [2, 0, 1])  # C,H,W
        return rgb, img_path


def worker(gpu_idx, gpu_id, seq_paths, opt):
    """
    每个进程/每块 GPU 执行本函数。
    """
    print(f"[GPU {gpu_id}] 负责的sequence数量: {len(seq_paths)}")
    torch.cuda.set_device(gpu_id)
    cudnn.benchmark = True
    model = model_generator(opt.method, opt.pretrained_model_path).cuda(gpu_id)
    model.eval()

    for seq_path in seq_paths:
        all_imgs = [os.path.join(seq_path, x)
                    for x in os.listdir(seq_path)
                        if x.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.gif'))]
        all_imgs.sort()  # 保证顺序
        if not all_imgs:
            continue
        # 目标保存文件夹
        rel_seq = os.path.relpath(seq_path, opt.dataset_path)
        save_dir = os.path.join(opt.outf, rel_seq)
        os.makedirs(save_dir, exist_ok=True)
        # dataloader分batch
        dataset = ImageListDataset(all_imgs)
        loader = DataLoader(dataset, batch_size=opt.batch_size, shuffle=False, num_workers=opt.num_workers,
                           pin_memory=True, drop_last=False)
        for batch_imgs, batch_paths in loader:
            batch_imgs = batch_imgs.float().cuda(gpu_id)
            with torch.no_grad():
                results = forward_ensemble(batch_imgs, model, opt.ensemble_mode)
            # 逐图保存
            for i in range(batch_imgs.size(0)):
                img_path = batch_paths[i]
                result = results[i].cpu().numpy() * 1.0
                result = np.transpose(result, [1, 2, 0])
                result = np.minimum(result, 1.0)
                result = np.maximum(result, 0)
                mat_name = os.path.basename(img_path)[:-4] + '.mat'
                mat_dir = os.path.join(save_dir, mat_name)
                save_matv73(mat_dir, 'cube', result)
                print(f'[GPU {gpu_id}] Saved {mat_dir}')

def forward_ensemble(x, model, ensemble_mode='mean'):
    def _transform(data, xflip, yflip, transpose, reverse=False):
        if not reverse:
            if xflip:
                data = torch.flip(data, [3])
            if yflip:
                data = torch.flip(data, [2])
            if transpose:
                data = torch.transpose(data, 2, 3)
        else:
            if transpose:
                data = torch.transpose(data, 2, 3)
            if yflip:
                data = torch.flip(data, [2])
            if xflip:
                data = torch.flip(data, [3])
        return data
    outputs = []
    opts = list(itertools.product((False, True), (False, True), (False, True)))
    for xflip, yflip, transpose in opts:
        data = x.clone()
        data = _transform(data, xflip, yflip, transpose)
        result = model(data)
        outputs.append(_transform(result, xflip, yflip, transpose, reverse=True))
    outputs = torch.stack(outputs, 0)
    if ensemble_mode == 'mean':
        return outputs.mean(0)
    elif ensemble_mode == 'median':
        return outputs.median(0)[0]
    else:
        return outputs.mean(0)  # fallback


def main():
    # 自动分配GPU
    if opt.gpus is not None:
        gpus = [int(x) for x in opt.gpus.split(',')]
    else:
        gpus = list(range(torch.cuda.device_count()))
    ngpus = len(gpus)
    print(f"检测到 {ngpus} 块GPU: {gpus}")

    # 按sequence分配
    seqs = get_sequences(opt.dataset_path)
    if len(seqs) == 0:
        print('未找到任何sequence子文件夹！')
        return
    seq_split = [[] for _ in range(ngpus)]
    for idx, seq_path in enumerate(seqs):
        seq_split[idx % ngpus].append(seq_path)

    processes = []
    for gpu_idx, gpu_id in enumerate(gpus):
        p = Process(target=worker, args=(gpu_idx, gpu_id, seq_split[gpu_idx], opt))
        p.start()
        processes.append(p)
    for p in processes:
        p.join()

if __name__ == '__main__':
    main()
