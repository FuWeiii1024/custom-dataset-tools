# Custom Dataset Tools

数据集准备、图片筛查、几何裁图与定位可视化的小工具集合。各工具提供独立说明、通用参数和小样例。

## 工具分类

| 分类 | 工具 | 主要功能 |
| --- | --- | --- |
| 数据集划分 | [成对样本与分组划分](dataset-tools/paired-split/README.md) | 多目录样本对齐、固定种子、组内不跨集合、划分清单 |
| 图片筛查 | [双图对照筛查器](dataset-tools/pair-reviewer/README.md) | 并排查看、缩放、通过/淘汰、备注 CSV、无界面导出 |
| 图片质检 | [质量指标与批量概览](dataset-tools/image-quality/README.md) | 清晰度、亮度、水域启发式估计、带标签联系表 |
| 几何裁图 | [按位置与航向裁图](geo-tools/pose-cropper/README.md) | 卫星参考图裁切、地面覆盖范围、有效像素比例 |
| 定位可视化 | [定位结果对比](geo-tools/localization-visualization/README.md) | 真值与预测、误差连线、热力图、多步修正及误差 CSV |
| 天气模拟 | [Weather Simulation](weather-simulation/README.md) | 雨、雾、雪、暗光四类天气，每类轻/中/重三档及效果图 |

目录索引：[数据集工具](dataset-tools/README.md) · [几何与定位工具](geo-tools/README.md) · [演示数据](examples/README.md)

## 安装与快速体验

新增五类工具验证环境为 Python 3.10：

```bash
python -m pip install -r requirements.txt
```

下面命令均在仓库根目录执行，使用自带的合成小样例：

```bash
# 按组划分成对图片
python dataset-tools/paired-split/split_pairs.py \
  --root examples/sample-data/pairs --variants clean processed \
  --groups examples/sample-data/groups.csv --ratios 0.5 0.25 0.25 \
  --output output/paired-split

# 无界面双图对照；桌面筛查可将 --export 换成 --interactive
python dataset-tools/pair-reviewer/review_pairs.py \
  --left examples/sample-data/pairs/clean \
  --right examples/sample-data/pairs/processed --right-suffix=-processed \
  --labels Clean Processed --output output/pair-review --export

# 图像质量 CSV 与批量概览
python dataset-tools/image-quality/quality_report.py \
  --input examples/sample-data/pairs/clean --output output/quality.csv
python dataset-tools/image-quality/contact_sheet.py \
  --input examples/sample-data/pairs/clean --output output/contact-sheet.jpg \
  --columns 4 --tile 128

# 按位姿裁图
python geo-tools/pose-cropper/crop_reference.py \
  --image examples/sample-data/map.png --center 260 230 --yaw 35 \
  --footprint-m 160 --map-extent-m 640 --size 256 \
  --output output/pose-crop.png

# 定位绘图与误差 CSV
python geo-tools/localization-visualization/plot_localization.py \
  --config examples/sample-data/localization.json \
  --output output/localization.jpg --connect-predictions
```

输出使用新路径；重复运行时换用新的输出目录或文件名。交互筛查需要系统 tkinter 和桌面显示，其他示例命令可在无界面服务器运行。天气模拟的额外依赖和命令见其单独 README。

## 效果示例

下图为合成示意地图上的定位演示，数值仅用于展示坐标计算与绘图：

![定位结果演示](examples/previews/localization.jpg)

[双图对照](examples/previews/pair.jpg) · [批量联系表](examples/previews/contact-sheet.jpg) · [位姿裁图](examples/previews/pose-crop.png)

天气总览：行依次为雨、雾、雪、暗光；列依次为原图、轻度、中度、重度。

新增 [R2 参数与 13 档效果图](weather-simulation/README.md#r2-参数版本与-13-档效果图)：包含晴朗原图及四类天气各三档，并保留原 CityRSI 参数版本。

![天气模拟效果总览](weather-simulation/examples/rendered/overview_all_weather_levels.jpg)

## 原有脚本

| 文件 | 功能 |
| --- | --- |
| [judge.py](judge.py) | 手工筛查图片并记录到 Excel，支持 `.tif` 等格式 |
| [move.py](move.py) | 读取筛查 Excel，将选中图片从原数据集中抽离 |
| [Get_img_name.py](Get_img_name.py) | 获取文件夹中的图片文件名 |

原有脚本使用各自的桌面与 Excel 依赖，具体入口见源码。

## 校验与来源

```bash
python -m unittest discover -s tests -v
```

校验覆盖配对与分组、缺失样本处理、输出模式、筛查记录读写、裁图几何、误差计算和质检。来源与改动见 [工具说明](docs/tool-origins.md)，验证结果见 [verification.json](docs/verification.json)。
