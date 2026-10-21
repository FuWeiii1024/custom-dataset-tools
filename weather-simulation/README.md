# Weather Simulation / 天气模拟

当前 CityRSI 天气模拟代码和效果图，包含雨、雾、雪、暗光四种条件，每种条件分为 `mild`、`moderate`、`heavy` 三档。

使用锁定配置 [`weather_levels_v2_final_20260917`](configs/weather_levels_v2_final_20260917.json)，与 CityRSI-Trajectory-v5 使用的天气参数一致。参数指纹为：

```text
70bf12d7ba06aea8e3334063fbf567d3fe0864f2e4207173158f38a403d0f6b6
```

## 模拟效果

下图从上到下为雨、雾、雪、暗光，从左到右为原图、轻度、中度、重度。

![四种天气与三档强度对比](examples/rendered/overview_all_weather_levels.jpg)

八个场景的完整对比：

| 天气 | 模拟方式 | 效果图 |
| --- | --- | --- |
| 雨 | 镜头水膜、流痕、折射、局部模糊及雨丝 | [八场景对比](examples/rendered/overview_rain_levels.jpg) |
| 雾 | 非均匀透射、大气光及模糊 | [八场景对比](examples/rendered/overview_fog_levels.jpg) |
| 雪 | 基于 RGB 启发式表面权重的积雪和少量飘雪 | [八场景对比](examples/rendered/overview_snow_levels.jpg) |
| 暗光 | Gamma、亮度衰减、非均匀照明及噪声 | [八场景对比](examples/rendered/overview_dark_levels.jpg) |

雪的表面权重由颜色和纹理估计，属于启发式近似；[权重可视化](examples/rendered/overview_snow_surface_weights.jpg)中屋顶为红色、道路为蓝色、植被为绿色。效果图是合成天气示例。

仓库保留 8 张干净样例、覆盖全部 96 张模拟结果的对比图，以及逐图参数和 SHA-256。单张模拟结果可用下方命令重新生成。发布效果图使用当前锁定参数重新生成；PNG 示例与正式数据集 JPEG 的编码方式不同，详见 manifest。

## 快速运行

在当前目录执行，已验证环境为 Python 3.10：

```bash
python -m pip install -r requirements.txt
python generate_examples.py --output output/preview
```

运行自带的 8 张干净图，生成全部 12 种天气与强度组合，以及对比图和 `manifest.json`。输出目录须为新目录。

处理自己的单张图片或图片目录：

```bash
python generate_examples.py --input path/to/image.jpg --output output/single
python generate_examples.py --input path/to/images --output output/custom
```

核心参数按 256×256 UAV 图像设计；批量目录递归读取图片。自定义输入的对比图只标注文件名。

## 代码入口

| 文件 | 用途 |
| --- | --- |
| `calibrate_weather_levels_v2.py` | 四类天气实现、稳定随机种子、SSIM 和对比图绘制 |
| `generate_examples.py` | 独立演示入口，显式加载锁定配置并记录逐图校验信息 |
| `generate_cityrsi_for_loc_weather_v2.py` | CityRSI 路线级天气分配和成对数据生成，也提供公共参数与保存函数 |
| `generate_cityrsi_allweather.py` | 按路线分配强度，生成四类天气；测试集生成完整 12 组合 |
| `generate_cityrsi_test_weather_grid.py` | 生成测试集的天气与强度组合 |
| `apply_route_weather_cityrsi_v2.py` | 对轨迹数据应用锁定配置，保留干净图及路线条件 |

CityRSI 专用入口需要外部数据集及其 `manifest.csv`、`manifest.jsonl`、`trajectories.jsonl` 等元数据。数据路径通过 `--source`、`--dataset` 或 `--root` 指定，例如：

```bash
python generate_cityrsi_for_loc_weather_v2.py \
  --source /path/to/CityRSI_for_loc-Trajectory-v1 \
  --output /path/to/CityRSI_for_loc-Trajectory-v2 --workers 8

python generate_cityrsi_test_weather_grid.py \
  --dataset /path/to/CityRSI_for_loc-Trajectory-v2 \
  --preset configs/weather_levels_v2_final_20260917.json --workers 8
```

`apply_route_weather_cityrsi_v2.py` 会在指定数据根目录生成天气图并将干净图归档到 `uav_clean/`；运行前应确认目标数据目录。

## 来源与复现

代码从项目当前 `AGL/WeatherSim` 独立复制。原有模块将默认的服务器绝对路径改成相对的 `data/`、`output/` 路径；对比图支持省略未知高度，天气算法保持原样。新增演示入口负责显式加载锁定配置。原始模块与发布模块 SHA-256 见 [`source_snapshot.json`](source_snapshot.json)。锁定配置按原文件复制。

自带干净样例取自现有 CityRSI 校准场景，样例信息见 [`examples/inputs.json`](examples/inputs.json)。沿用相同样例 ID 和默认种子 `20260917`，同一样例同一天气的三个强度重置为相同随机流。依赖版本记录在生成 manifest 中。

这里只包含天气模拟代码、配置和少量演示图片；完整数据集及恢复模型权重需另行准备。示例源图的使用及再分发应遵循原始 CityRSI 数据来源的条款。
