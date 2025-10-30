
# env

# python 3.8 torch 2.4.1 torchvision 0.19.1

# Download the pretrained model zoo from (Google Drive(https://drive.google.com/drive/folders/1G1GOA0FthtmOERJIJ0pALOSgXc6XOfoY?usp=sharing) / Baidu Disk(https://pan.baidu.com/s/14L6T5SsUejepsc63XS9Xsw), code: mst1) and place them to /MST-plus-plus/predict_code/model_zoo/.

# reconstruct by MST++
python predict_code/process_dataset.py --dataset_path data/NAT2021/data_seq  --method mst_plus_plus --pretrained_model_path predict_code/model_zoo/mst_plus_plus.pth --outf data/NAT2021/data_seq_mst  --gpu_id 0

# need to process UAVDark135, DarkTrack2021, NAT2021-test