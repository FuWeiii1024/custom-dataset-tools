# 定位结果可视化

把提供的真值、一个或多个预测点、误差连线画在同一底图上，输出图片和逐预测误差 CSV。它负责展示输入结果，不运行定位模型。

从仓库根目录执行：

```bash
python geo-tools/localization-visualization/plot_localization.py \
  --config examples/sample-data/localization.json \
  --output output/localization.jpg --connect-predictions
```

## 输入格式

```json
{
  "map": "map.png",
  "meters_per_pixel": 1.25,
  "gt_xy": [260, 230],
  "gt_yaw_deg": 10,
  "predictions": [
    {"name": "initial", "xy": [340, 310], "yaw_deg": 40},
    {"name": "refined", "xy": [270, 235], "yaw_deg": 12}
  ]
}
```

图片和可选的 `heatmap`（二维 `.npy`）路径相对 JSON 所在目录解析。`title`、`gt_yaw_deg`、预测的 `yaw_deg` 均可省略。热力图按有效值归一化，非有限位置映射为最低值。

所有位置均为原图像素坐标，x 向右、y 向下；误差为像素欧氏距离乘 `meters_per_pixel`。航向误差按 360° 周期计算最短角差。同一次比较使用一个固定真值位置。

绿色标记是真值，不同颜色为预测，彩线连接真值和各预测。`--connect-predictions` 额外按输入顺序连接预测点，适用于展示多步修正。输入位置不做边界裁剪；越界点仍参与误差统计，但可能在图片外不可见。

输出旁生成 `图片名.扩展名.csv`，包含 `error_px`、`error_m` 和可选的 `yaw_error_deg`。标注在原图上绘制，顶部新增说明区；输出路径须未存在。

依赖：NumPy、Pillow、OpenCV。绘图辅助函数从原项目抽出，已解除 PyTorch 的强制依赖。

![合成定位示例](../../examples/previews/localization.jpg)
