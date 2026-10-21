# 工具示例

`sample-data/` 为 `make_examples.py` 生成的小型合成数据：12 对图片、6 个分组、一张 512×512 示意地图及定位 JSON。它们不是真实定位实验，图中误差仅用于演示坐标计算与绘图。

`previews/` 是用仓库中的命令行工具生成的筛查图、联系表、位姿裁图及定位对比图。

重新生成输入到一个新目录：

```bash
python examples/make_examples.py --output output/new-examples
```

生成器、各工具的输出均使用新路径，避免覆盖已有输出。工具使用命令见各自 README；默认安装见根目录 README。
