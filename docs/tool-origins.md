# 工具来源与发布改动

这些工具从 Andrew 的无人机—卫星定位研究工作区整理，公开副本使用参数化路径、小型合成样例和独立入口。

| 公开工具 | 原始实现 | 主要发布改动 |
| --- | --- | --- |
| 成对划分 | `WeatherSim/split_weather_dataset.py`、`WeatherSim/prepare_restormer_deraining.py` | 自定义目录、后缀、CSV 分组，记录实际计数，复制为默认模式 |
| 双图筛查 | `Datasets/CityRSI/scripts/view_pairs.py` | 去掉城市及 2d/25d 命名限制，指定后缀，自动保存与会话校验 |
| 图片质检 | `Datasets/CityRSI/scripts/quant_screen.py` | 文件夹输入、CSV 输出、解码失败记录、保持比例缩放 |
| 图片概览 | `Datasets/CityRSI/scripts/make_overview.py` | 通用文件名、可配置行列与缩略图、保留比例 |
| 位姿裁图 | `Agent/tools/satellite_renderer.py` | 核心文件按原样复制，新增 CLI 和坐标说明 |
| 定位可视化 | `Agent/tools/visualization.py` | 去掉强制 PyTorch 导入，处理非有限热力图值，新增通用 JSON/CSV 入口 |

来源文件及发布文件的 SHA-256 见 `source_snapshot.json`。示例生成器、CLI 包装和验收测试随本次整理新增。

样例图由 `examples/make_examples.py` 生成。质检中的水域比例是颜色启发式，合成图上的坐标误差是演示数值。
