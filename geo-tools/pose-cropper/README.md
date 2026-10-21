# 按位姿裁切卫星参考图

从一张方形、北朝上的卫星图，根据像素中心、航向和地面覆盖范围生成参考图，并保存几何参数和有效像素比例。

从仓库根目录执行：

```bash
python geo-tools/pose-cropper/crop_reference.py \
  --image examples/sample-data/map.png --center 260 230 --yaw 35 \
  --footprint-m 160 --map-extent-m 640 --size 256 \
  --output output/pose-crop.png
```

## 坐标约定

- 输入地图为方形、北朝上图像；像素坐标 `x` 向右、`y` 向下，原点为左上角。
- `--center X Y` 是输入地图的像素坐标。
- `--yaw` 为从正北开始顺时针的角度，0° 朝北、90° 朝东。输出图像顶部对应指定航向。
- `--map-extent-m` 是整幅地图横向覆盖的米数；`--footprint-m` 为裁切区域的边长米数。
- 裁切边长像素数为 `footprint_m × 地图像素宽 / map_extent_m`。

越界中心不会被拉回地图内部；缺失区域以黑色填充，并通过最近邻有效掩码计算 `valid_pixel_fraction`。该比例描述地图覆盖，不代表定位置信度。

输出图片旁生成 `图片名.扩展名.json`，记录位置、航向、覆盖范围、输出尺寸和有效像素比例。输出图片和元数据路径均须未存在。

`satellite_renderer.py` 保留原项目实现，可通过 Python 直接调用 `render_satellite_reference`。依赖仅为 Pillow。

![裁切示例](../../examples/previews/pose-crop.png)
