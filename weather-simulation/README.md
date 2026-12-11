# Weather Simulation / 天气模拟

当前 CityRSI 天气模拟代码和效果图，包含雨、雾、雪、暗光四种条件，每种条件分为 `mild`、`moderate`、`heavy` 三档。

使用锁定配置 [`weather_levels_v2_final_20260917`](configs/weather_levels_v2_final_20260917.json)，与 CityRSI-Trajectory-v5 使用的天气参数一致。参数指纹为：

```text
70bf12d7ba06aea8e3334063fbf567d3fe0864f2e4207173158f38a403d0f6b6
```

## R2 参数版本与 13 档效果图

新增 [`r2_weather_preview_final_20261209`](configs/r2_weather_preview_final_20261209.json)，按 R2-Weather 正式生成记录原样保存。旧 CityRSI 配置和默认行为保持不变，通过 `--preset` 显式选择 R2 版本。

| 重度暗光参数 | 旧 CityRSI 默认配置 | R2 配置 |
| --- | --- | --- |
| gamma | 2.70–3.35 | 2.20–2.60 |
| gain | 0.27–0.39 | 0.45–0.60 |

其余天气及轻、中度暗光参数一致。R2 中、重度暗光的参数范围有重叠，单个样本的平均亮度可能不严格递减；这里保留正式集实际使用的参数和算法。

新图覆盖 **13 种条件**：Clear 原图，以及 Rain、Snow、Fog、Low-light 各三档。每行使用同一张原图，列顺序为原图、雨三档、雪三档、雾三档、暗光三档。

![R2 参数：八场景十三档总览](examples/r2_20261209/overview_13_conditions.jpg)

[查看八张逐场景大图及复现记录](examples/r2_20261209/README.md) · [暗光八场景对比](examples/r2_20261209/overview_dark_levels.jpg)

在 `weather-simulation/` 目录生成这组新图：

```bash
python generate_examples.py \
  --preset configs/r2_weather_preview_final_20261209.json \
  --seed 20260917 --output output/r2-preview
```

下方旧效果图使用旧 CityRSI 配置，作为原版本保留。两组示例均使用仓库自带的 8 张原图；演示随机种子与 R2 正式集逐样本种子不同，因此示例不是正式样本的逐像素副本。

### 复现一条 R2 正式样本

读取该正式记录的 `weather_seed`、`weather_intensity`、`clean_uav_path`，按记录的根目录解析原图路径；Low-light 对应工具名 `dark`。下例中的 `clean_path`、`weather_seed`、`severity` 由正式清单提供。所有天气表均显式加载 R2 配置：

```python
import json
import numpy as np
from PIL import Image
import calibrate_weather_levels_v2 as weather

preset = json.load(open("configs/r2_weather_preview_final_20261209.json"))
for name in ("rain", "snow", "fog", "dark"):
    table = getattr(weather, name.upper())
    table.clear()
    table.update(preset[name])
clean = np.asarray(Image.open(clean_path).convert("RGB"), dtype=np.uint8)
pixels, actual_params = weather.DEGRADE["dark"](
    clean, severity.lower(), np.random.default_rng(weather_seed)
)
Image.fromarray(pixels).save("reproduced.png", optimize=False, compress_level=6)
```

逐像素复现还需使用相同原图、记录种子及依赖版本；新示例目录的验证记录同时列出三条正式暗光样本的只读复现结果。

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
