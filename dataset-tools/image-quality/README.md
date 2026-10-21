# 图像质检与批量概览

两个命令行工具：逐图质量指标 CSV，以及自动计算行数的带标签联系表。

从仓库根目录执行：

```bash
python dataset-tools/image-quality/quality_report.py \
  --input examples/sample-data/pairs/clean --output output/quality.csv

python dataset-tools/image-quality/contact_sheet.py \
  --input examples/sample-data/pairs/clean --output output/contact-sheet.jpg \
  --columns 4 --tile 128
```

## 指标含义

- `width,height`：原图大小。
- `brightness,contrast`：归一化灰度的均值和标准差。
- `sharpness`：绝对离散 Laplacian 的方差，数值越大通常表示局部变化越多，也可能包含噪声。
- `water_fraction`：依据蓝色优势、亮度和饱和度的**启发式估计**，不是语义分割结果；蓝色屋顶、阴影等可能误判。

指标图像按最长边缩放到 `--metric-size`，默认 1024，并保持比例。只有在相同缩放配置下比较指标才有一致口径；阈值应按自己的数据校准。

损坏图片会在 CSV 中标为 `status=error`，其余图片继续处理，最终返回非零退出码。该工具输出指标，不自动删除或移动图片。

两者支持 `--recursive`。联系表默认包含所有图片，可用 `--limit` 限制数量；很大的图像集合建议分批生成。图片保留比例，行数不绑定城市数量，长标签按单元格宽度截断。

输出路径须未存在。依赖：NumPy、Pillow。

![联系表示例](../../examples/previews/contact-sheet.jpg)
