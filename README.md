# 各类数据集划分脚本
## judge.py
```python
# 支持的图片格式（新增.tif，适配影像文件）
SUPPORT_FORMATS = ('.png', '.jpg', '.jpeg', '.gif', '.bmp', '.tiff', '.tif')
```
挺好用的一个手动评估脚本，可以手动选择数据图片文件夹，将不合格的图片筛选进入excel，便于下一步处理
## move.py
配合`judge.py`可以实现读取指定的excel，将筛选下来的图片从原有数据集中抽离出来
## Get_img_name.py
快速获取文件夹中图片的名字

## 天气模拟（Weather Simulation）

[天气模拟代码、安装和运行说明](weather-simulation/README.md)：雨、雾、雪、暗光四类天气，每类轻、中、重三档；附 8 个场景共 96 张模拟结果的对比图，可运行代码生成单张结果。

![天气模拟效果总览](weather-simulation/examples/rendered/overview_all_weather_levels.jpg)
