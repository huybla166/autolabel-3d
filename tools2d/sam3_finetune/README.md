# Fine-tune SAM 3 / 3.1 trên nuImages bằng bộ train của Meta (Windows, 1 GPU)

Thí nghiệm 16/10 (REPORT mục 3g): dùng "thủ thuật" đã có kết quả với YOLOE — 4.000 / 8.000 frame nhắm lớp yếu
(`results/al_sim/sets/weak-r3.txt`, mục 3b), tăng cường scale — để fine-tune detector của SAM 3.1 (848M tham số; trunk ViT
và bộ mã hoá chữ đóng băng, train 38M tham số của encoder / decoder) rồi chấm cùng 1.000 ảnh nuImages val với
`tools2d/zeroshot_compare.py`. Không thuộc luồng sản phẩm.

## Cài

```powershell
git clone --depth 1 https://github.com/facebookresearch/sam3.git ..\sam3repo
.venv-train\Scripts\pip install --no-deps -e ..\sam3repo
.venv-train\Scripts\pip install ftfy==6.1.1 iopath hydra-core submitit tensorboard zstandard scipy torchmetrics fvcore fairscale scikit-image scikit-learn pycocotools
.venv-train\Scripts\python tools2d\sam3_finetune\patch_sam3.py ..\sam3repo
```

`patch_sam3.py` vá (idempotent) những chỗ bộ train của Meta không chạy trên Windows / 1 GPU: `triton` không có → focal
loss và EDT bản PyTorch; `addmm_act` (op chỉ suy luận) → dùng `fc1 → act` khi cần gradient; gloo không `all_reduce` được
tensor CUDA → không bọc DDP và không all_reduce số box khi `world_size == 1`.

## Dữ liệu và config

```powershell
# YOLO (nuimages_yolo) -> COCO json, tên lớp = cụm từ prompt của configs/autolabel.yaml
python tools2d\sam3_finetune\make_coco.py --list results\al_sim\sets\weak-r3.txt --limit 4000 --seed 0 --out ..\sam3ft\coco_weak4k
python tools2d\sam3_finetune\make_coco.py --val E:\Data\nuimages_yolo\images\val --limit 20 --out ..\sam3ft\coco_val20
# config hydra từ roboflow_v100_full_ft_100_images.yaml: batch 1, bf16, AdamW, lr 0.1x, resize ngẫu nhiên 480-1008, gloo
python tools2d\sam3_finetune\make_config.py --repo ..\sam3repo --name ft1 --train-coco ..\sam3ft\coco_weak4k --val-coco ..\sam3ft\coco_val20 ^
  --ckpt weights\sam3.1_multiplex.pt --log-dir ..\sam3ft\logs_ft1 --epochs 1 --workers 2 --warmup 200 --freeze-trunk 1
```

`build_frozen.py` là `_target_` của model trong config: dựng `build_sam3_image_model`, nạp checkpoint, đóng băng trunk
(và tắt activation checkpoint của trunk vì chạy `no_grad`). Phải có trong `PYTHONPATH` khi train.

## Train và chấm

```powershell
set PYTHONPATH=tools2d\sam3_finetune;%PYTHONPATH%
cd ..\sam3repo
python sam3\train\train.py -c configs/nuimages/ft1.yaml --use-cluster 0 --num-gpus 1
```

RTX 3090: 7 GB VRAM, 1,9 s / ảnh (1008 px), 4.000 ảnh ≈ 2 giờ; checkpoint `logs_ft1/checkpoints/checkpoint.pt` (3,6 GB,
`{"model": state_dict}` không có tiền tố `detector.`).

```powershell
# chấm base và fine-tune trên cùng 1.000 ảnh val (API Sam3Processor của Meta, cùng cách chấm với zeroshot_compare.py)
python tools2d\sam3_finetune\eval_sam3.py --repo . --data E:\Data\nuimages_yolo\data.yaml --ckpt weights\sam3.1_multiplex.pt --tag base --n 1000 --out eval\results\sam3ft
python tools2d\sam3_finetune\eval_sam3.py --repo . --data E:\Data\nuimages_yolo\data.yaml --ckpt ..\sam3ft\logs_ft1\checkpoints\checkpoint.pt --tag ft1 --n 1000 --out eval\results\sam3ft --fill-from weights\sam3.1_multiplex.pt
```

`train_example.cmd` là script đã chạy trên PC (đường dẫn của máy đó).

## Miền chưa thấy và nhãn máy

```powershell
# SAM 3.1 trên BDD val (ngày / đêm / mưa) và KITTI val, cùng tập con với YOLOE v2 / gốc (dự đoán cache của generalize.py)
python tools2d\sam3_finetune\eval_domains.py --repo . --gen results\generalize --set bdd --n 1000 --ckpt weights\sam3.1_multiplex.pt --tag base --out eval\results\sam3ft_domains
# SAM 3.1 gán nhãn máy cho một danh sách ảnh (JSON box chuẩn hoá, 10 lớp) — dùng trong tools2d/da_more.py (lượt sam3label)
python tools2d\sam3_finetune\label_sam3.py --list picked.txt --ckpt weights\sam3.1_multiplex.pt --out sam3.json
```
