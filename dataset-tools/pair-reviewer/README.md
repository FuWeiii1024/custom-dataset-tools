# 双图对照筛查

并排查看两个目录中的对应图像，适合双源影像、恢复前后、预测与参考图对比。支持保留长宽比的图片导出，以及桌面交互筛查。

从仓库根目录执行，无界面导出：

```bash
python dataset-tools/pair-reviewer/review_pairs.py \
  --left examples/sample-data/pairs/clean \
  --right examples/sample-data/pairs/processed --right-suffix=-processed \
  --labels Clean Processed --output output/pair-review --export
```

桌面交互模式：

```bash
python dataset-tools/pair-reviewer/review_pairs.py \
  --left examples/sample-data/pairs/clean \
  --right examples/sample-data/pairs/processed --right-suffix=-processed \
  --output output/review-session --interactive
```

## 配对与交互

默认按文件名 stem 配对，扩展名可以不同。`--left-suffix`、`--right-suffix` 可去掉指定结尾，例如 `--left-suffix=_2d_4096 --right-suffix=_25d_4096`。`--recursive` 使用包含相对目录的 ID。重复 ID 会报错；未配对文件记录在 `missing.json`，匹配成功的样本仍可查看。

| 按键 | 功能 |
| --- | --- |
| 左右键 / PageUp、PageDown | 上一对、下一对 |
| 1 / 2 | 通过、淘汰，并自动保存 |
| r | 清除状态 |
| n | 修改备注并保存 |
| + / - / 滚轮 | 缩放；滚动条用于平移 |
| s | 保存 |
| q / Esc / 关闭窗口 | 保存并退出 |

`reviews.csv` 使用 `sample_id,status,note`，状态为 `ok`、`fail` 或空。重新打开同一输出目录可续标；`session.json` 校验输入目录和配对规则，避免把一个会话的标记用于另一套输入。

导出模式要求新输出目录，生成逐对 JPG、空白筛查 CSV 和缺失清单。仅导出模式可在无桌面服务器上运行；交互模式需要系统 tkinter 和可用桌面显示。

依赖：Pillow；交互时额外需要系统 tkinter。改编自原双源影像目视筛查工具。

![导出示例](../../examples/previews/pair.jpg)
