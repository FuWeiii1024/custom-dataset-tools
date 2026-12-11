# R2：十三档天气示例

每张大图包含 Clear 原图一张，以及 Rain、Snow、Fog、Low-light 各三档，共 13 种条件。八场景总览中，每行依次为 Clear、Rain Mild/Moderate/Heavy、Snow Mild/Moderate/Heavy、Fog Mild/Moderate/Heavy、Low-light Mild/Moderate/Heavy。

配置：[`r2_weather_preview_final_20261209`](../../configs/r2_weather_preview_final_20261209.json)。旧版效果图位于 [`../rendered/`](../rendered/)，保持原样。

![八场景十三档总览](overview_13_conditions.jpg)

| 场景 | 13 档大图 |
| --- | --- |
| 025_Curitiba_r01_t00_w007 | [查看大图](sample_00_13_conditions.jpg) |
| 003_Hangzhou_r11_t02_w003 | [查看大图](sample_01_13_conditions.jpg) |
| 004_Karachi_r11_t01_w002 | [查看大图](sample_02_13_conditions.jpg) |
| 015_Birmingham_r11_t02_w001 | [查看大图](sample_03_13_conditions.jpg) |
| 020_LasVegas_r00_t00_w005 | [查看大图](sample_04_13_conditions.jpg) |
| 026_Algiers_r01_t02_w003 | [查看大图](sample_05_13_conditions.jpg) |
| 021_SanDiego_r00_t00_w001 | [查看大图](sample_06_13_conditions.jpg) |
| 030_Darwin_r10_t02_w004 | [查看大图](sample_07_13_conditions.jpg) |

![暗光三档详细对比](overview_dark_levels.jpg)

## 复现

在 `weather-simulation/` 目录运行：

```bash
python generate_examples.py --preset configs/r2_weather_preview_final_20261209.json --seed 20260917 --output output/r2-preview
```

`manifest.json` 保存 96 个合成结果的种子、实际参数和原始 PNG 哈希。仓库保存汇总图，逐张 PNG 及 manifest 中对应的 `clean/`、`weather/`、`diagnostics/` 路径由上述命令重新生成；JPG 汇总图经过缩放和压缩，不用于逐像素哈希对照。

`verification.json` 记录全部 96 张输出的独立复现校验，以及三条 R2 正式暗光记录的只读复现。演示使用原有 8 张自带样例，遵循原仓库相同的数据来源条款；未加入正式数据集原图。
