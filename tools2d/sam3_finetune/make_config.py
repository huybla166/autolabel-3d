"""Sinh config hydra fine-tune SAM 3 trên nuImages từ config roboflow của Meta (đổi dataset, checkpoint, backend, epoch)."""
import argparse
import re
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True, help="thư mục sam3 repo (có sam3/train/configs)")
    ap.add_argument("--name", required=True, help="tên config, ghi vào configs/nuimages/<name>.yaml")
    ap.add_argument("--train-coco", required=True, help="thư mục có _annotations.coco.json + img_folder.txt")
    ap.add_argument("--val-coco", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--log-dir", required=True)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--lr-scale", type=float, default=0.1)
    ap.add_argument("--freeze-trunk", type=int, default=1)
    ap.add_argument("--min-size", type=int, default=480, help="cạnh ngắn nhỏ nhất khi resize ngẫu nhiên (tăng cường scale)")
    ap.add_argument("--max-ann", type=int, default=200)
    ap.add_argument("--warmup", type=int, default=20, help="bước warmup / cooldown của scheduler (phải < tổng bước)")
    a = ap.parse_args()
    repo = Path(a.repo)
    src = repo / "sam3" / "train" / "configs" / "roboflow_v100" / "roboflow_v100_full_ft_100_images.yaml"
    s = src.read_text(encoding="utf-8")
    train_dir, val_dir = Path(a.train_coco), Path(a.val_coco)
    train_img = (train_dir / "img_folder.txt").read_text(encoding="utf-8").strip().replace("\\", "/")
    val_img = (val_dir / "img_folder.txt").read_text(encoding="utf-8").strip().replace("\\", "/")
    rep = {
        "roboflow_vl_100_root: <YOUR_DATASET_DIR>": "roboflow_vl_100_root: unused",
        "experiment_log_dir: <YOUR EXPERIMENET LOG_DIR>": "experiment_log_dir: " + a.log_dir.replace("\\", "/"),
        "bpe_path: <BPE_PATH>": "bpe_path: " + str(repo / "sam3" / "assets" / "bpe_simple_vocab_16e6.txt.gz").replace("\\", "/"),
        "num_images: 100 #": "num_images: null #",
        "supercategory: ${all_roboflow_supercategories.${string:${submitit.job_array.task_index}}}": "supercategory: nuimages",
        "min_size: 480": f"min_size: {a.min_size}",
        "max_ann_per_img: 200": f"max_ann_per_img: {a.max_ann}",
        "num_train_workers: 10": f"num_train_workers: {a.workers}",
        "lr_scale: 0.1": f"lr_scale: {a.lr_scale}",
        "scheduler_warmup: 20": f"scheduler_warmup: {a.warmup}",
        "scheduler_cooldown: 20": f"scheduler_cooldown: {a.warmup}",
        "skip_saving_ckpts: true": "skip_saving_ckpts: false",
        "max_epochs: 20": f"max_epochs: {a.epochs}",
        "val_epoch_freq: 10": "val_epoch_freq: 1000",
        "backend: nccl": "backend: gloo",
        "img_folder: ${paths.roboflow_vl_100_root}/${roboflow_train.supercategory}/train/": f"img_folder: {train_img}/",
        "ann_file: ${paths.roboflow_vl_100_root}/${roboflow_train.supercategory}/train/_annotations.coco.json": f"ann_file: {str(train_dir / '_annotations.coco.json').replace(chr(92), '/')}",
        "img_folder: ${paths.roboflow_vl_100_root}/${roboflow_train.supercategory}/test/": f"img_folder: {val_img}/",
        "ann_file: ${paths.roboflow_vl_100_root}/${roboflow_train.supercategory}/test/_annotations.coco.json": f"ann_file: {str(val_dir / '_annotations.coco.json').replace(chr(92), '/')}",
        "gt_path: ${paths.roboflow_vl_100_root}/${roboflow_train.supercategory}/test/_annotations.coco.json": f"gt_path: {str(val_dir / '_annotations.coco.json').replace(chr(92), '/')}",
        "_target_: sam3.model_builder.build_sam3_image_model\n    bpe_path: ${paths.bpe_path}":
            "_target_: build_frozen.build\n    freeze_trunk: " + ("true" if a.freeze_trunk else "false") + "\n    checkpoint_path: " + a.ckpt.replace("\\", "/") + "\n    load_from_HF: false\n    bpe_path: ${paths.bpe_path}",
        "gpus_per_node: 2": "gpus_per_node: 1",
        "multiprocessing_context: forkserver": "multiprocessing_context: spawn",
    }
    for k, v in rep.items():
        if k not in s:
            raise SystemExit(f"không thấy trong config gốc: {k!r}")
        s = s.replace(k, v, 1)
    # bỏ job_array / submitit cũ nếu còn (interpolation không tồn tại)
    s = re.sub(r"\n\s*supercategory: \$\{all_roboflow.*", "", s)
    dst = repo / "sam3" / "train" / "configs" / "nuimages" / f"{a.name}.yaml"
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(s, encoding="utf-8")
    print("ghi", dst, flush=True)


if __name__ == "__main__":
    main()
