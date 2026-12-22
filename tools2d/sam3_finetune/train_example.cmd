@echo off
rem Fine-tune SAM 3.1 tren 4.000 / 8.000 frame lop yeu (weak-r3, thu thuat AL cua YOLOE; ~1,9 s/anh), trunk dong bang, 1 epoch,
rem roi cham base va fine-tune tren cung 1.000 anh nuImages val (API Meta). Log: logs\sam3_train.log
chcp 65001 >nul
set PYTHONIOENCODING=utf-8
set PYTHONUTF8=1
set "ROOT=%~dp0"
set "PY=%ROOT%P-130\.venv-train\Scripts\python.exe"
set "EV=%ROOT%P-130-eval"
set "LOG=%ROOT%logs\sam3_train.log"
set "FT=%ROOT%sam3ft"
set "REPO=%ROOT%sam3repo"
set "PYTHONPATH=%FT%;%ROOT%privacy_pkgs"
set "HF_HUB_OFFLINE=1"
set "PYTHONUNBUFFERED=1"
set "PYTHONFAULTHANDLER=1"
title sam3_train
> "%LOG%" echo ===== %date% %time% sam3_train =====
"%PY%" "%FT%\patch_sam3.py" "%REPO%" >> "%LOG%" 2>&1 || goto fail
if not exist "%FT%\coco_weak4k\_annotations.coco.json" "%PY%" "%FT%\make_coco.py" --list "%ROOT%results\al_sim\sets\weak-r3.txt" --remap D:=E: --limit 4000 --seed 0 --out "%FT%\coco_weak4k" >> "%LOG%" 2>&1
"%PY%" "%FT%\make_config.py" --repo "%REPO%" --name ft1 --train-coco "%FT%\coco_weak4k" --val-coco "%FT%\coco_val20" --ckpt "%ROOT%P-130-kien\weights\sam3.1_multiplex.pt" --log-dir "%FT%\logs_ft1" --epochs 1 --workers 2 --warmup 200 --lr-scale 0.1 --freeze-trunk 1 >> "%LOG%" 2>&1 || goto fail
cd /d "%REPO%" || goto fail
>> "%LOG%" echo --- train ft1 (4.000 anh, 1 epoch)
start "" /b /wait /belownormal "%PY%" -X faulthandler sam3\train\train.py -c configs/nuimages/ft1.yaml --use-cluster 0 --num-gpus 1 >> "%LOG%" 2>&1
>> "%LOG%" echo ===== train ft1 ket thuc (ma %errorlevel%) =====
dir "%FT%\logs_ft1\checkpoints" >> "%LOG%" 2>&1
cd /d "%EV%" || goto fail
>> "%LOG%" echo --- eval base 1000 anh
start "" /b /wait /belownormal "%PY%" "%FT%\eval_sam3.py" --repo "%EV%" --data E:/Data/nuimages_yolo/data.yaml --ckpt "%ROOT%P-130-kien\weights\sam3.1_multiplex.pt" --tag base --n 1000 --out "%ROOT%results\sam3ft" >> "%LOG%" 2>&1
>> "%LOG%" echo ===== eval base ket thuc (ma %errorlevel%) =====
>> "%LOG%" echo --- eval ft1 1000 anh
start "" /b /wait /belownormal "%PY%" "%FT%\eval_sam3.py" --repo "%EV%" --data E:/Data/nuimages_yolo/data.yaml --ckpt "%FT%\logs_ft1\checkpoints\checkpoint.pt" --tag ft1 --n 1000 --out "%ROOT%results\sam3ft" >> "%LOG%" 2>&1
>> "%LOG%" echo ===== eval ft1 ket thuc (ma %errorlevel%) =====
>> "%LOG%" echo ===== HOAN TAT =====
exit /b 0
:fail
>> "%LOG%" echo ===== LOI =====
exit /b 1
