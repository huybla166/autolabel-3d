Bản thay rất nhỏ cho gói `vot` (vot-toolkit) mà DAM4SAM import: chỉ `Mask`, `Rectangle`, `RegionType`,
`calculate_overlaps` theo đúng cách `dam4sam_tracker.py` / `utils/utils.py` dùng. src/services/dam4sam.py thêm thư mục
này vào cuối sys.path khi máy chưa cài vot-toolkit (vot-toolkit kéo theo nhiều gói, khó cài trên Windows).
