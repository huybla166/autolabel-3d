# SAM nắn box và bấm chọn — nuImages val 1000 ảnh (YOLOE conf ≥ 0.3, chặn IoU ≥ 0.5)

## Nắn box của YOLOE bằng box prompt

Box YOLOE ghép được nhãn gốc: 6326 / 7999 vật. "IoU < 0.7" = tỉ lệ box bị tính là một thao tác chỉnh box trong metric WR.

| SAM | IoU TB trước → sau | IoU < 0.7 trước → sau | tốt lên | xấu đi | IoU < 0.5 sau | s / ảnh | s / box |
|---|---|---|---|---|---|---|---|
| sam2.1_t | 0.856 → 0.802 (không chặn 0.796) | 9.5% → 21.7% (không chặn 22.7%) | 14.7% | 61.6% | 1.8% | 0.112 | 0.0178 |
| sam2.1_l | 0.856 → 0.798 (không chặn 0.792) | 9.5% → 23.4% (không chặn 24.6%) | 14.8% | 61.3% | 2.2% | 0.318 | 0.0506 |
| sam3.1_multiplex | 0.856 → 0.784 (không chặn 0.780) | 9.5% → 25.8% (không chặn 26.8%) | 11.3% | 69.0% | 2.4% | 1.256 | 0.1998 |

Theo lớp (sam2.1_t, có chặn): barrier 0.844→0.807 (IoU<0.7 13%→20%, n=831); bicycle 0.862→0.793 (IoU<0.7 10%→21%, n=173); bus 0.879→0.841 (IoU<0.7 6%→20%, n=85); car 0.877→0.829 (IoU<0.7 6%→17%, n=2416); construction vehicle 0.848→0.816 (IoU<0.7 15%→21%, n=47); motorcycle 0.872→0.833 (IoU<0.7 7%→12%, n=147); pedestrian 0.831→0.766 (IoU<0.7 12%→28%, n=1495); traffic cone 0.832→0.751 (IoU<0.7 12%→31%, n=813); trailer 0.744→0.709 (IoU<0.7 40%→60%, n=10); truck 0.892→0.864 (IoU<0.7 6%→11%, n=273)

Theo lớp (sam2.1_l, có chặn): barrier 0.844→0.801 (IoU<0.7 13%→22%, n=831); bicycle 0.862→0.799 (IoU<0.7 10%→20%, n=173); bus 0.879→0.845 (IoU<0.7 6%→19%, n=85); car 0.877→0.827 (IoU<0.7 6%→18%, n=2416); construction vehicle 0.848→0.802 (IoU<0.7 15%→19%, n=47); motorcycle 0.872→0.840 (IoU<0.7 7%→13%, n=147); pedestrian 0.831→0.767 (IoU<0.7 12%→29%, n=1495); traffic cone 0.832→0.731 (IoU<0.7 12%→39%, n=813); trailer 0.744→0.710 (IoU<0.7 40%→60%, n=10); truck 0.892→0.867 (IoU<0.7 6%→11%, n=273)

Theo lớp (sam3.1_multiplex, có chặn): barrier 0.844→0.786 (IoU<0.7 13%→27%, n=831); bicycle 0.862→0.803 (IoU<0.7 10%→21%, n=173); bus 0.879→0.822 (IoU<0.7 6%→15%, n=85); car 0.877→0.806 (IoU<0.7 6%→21%, n=2416); construction vehicle 0.848→0.824 (IoU<0.7 15%→17%, n=47); motorcycle 0.872→0.829 (IoU<0.7 7%→10%, n=147); pedestrian 0.831→0.763 (IoU<0.7 12%→29%, n=1495); traffic cone 0.832→0.718 (IoU<0.7 12%→44%, n=813); trailer 0.744→0.716 (IoU<0.7 40%→60%, n=10); truck 0.892→0.849 (IoU<0.7 6%→14%, n=273)

## Bấm một điểm ở tâm vật (chọn vật)

| SAM | IoU TB | IoU ≥ 0.5 | IoU ≥ 0.7 | s / vật |
|---|---|---|---|---|
| sam2.1_t | 0.453 | 47.8% | 30.1% | 0.0155 |
| sam2.1_l | 0.504 | 54.5% | 35.4% | 0.0386 |
| sam3.1_multiplex | 0.514 | 58.8% | 34.0% | 0.1532 |

Chưa có trọng số: sam3.1_multiplex, sam3.
