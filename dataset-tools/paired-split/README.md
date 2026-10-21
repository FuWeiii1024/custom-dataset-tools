# 成对数据集划分

对多个目录中的同一样本进行一致的 train/val/test 划分。支持普通样本划分，以及通过 CSV 指定城市、地块、路线等分组，确保同一组只进入一个集合。

从仓库根目录执行：

```bash
python dataset-tools/paired-split/split_pairs.py \
  --root examples/sample-data/pairs --variants clean processed \
  --groups examples/sample-data/groups.csv --ratios 0.5 0.25 0.25 \
  --output output/paired-split
```

## 配对规则

- 每个 variant 是 `--root` 下的一个子目录，名称由 `--variants` 指定。
- 默认按不含扩展名的文件名配对，并去掉结尾的 `-variant` 或 `_variant`。例如 `clean/a.png` 与 `processed/a-processed.jpg` 配成样本 `a`。
- `--keep-suffix` 禁用后缀处理；`--recursive` 递归读取，以相对目录加文件名作为 ID。
- 所有目录的样本 ID 必须完全一致；缺失、额外或重复样本会在创建输出前报错。

## 分组、比例与输出

分组 CSV 必须包含 `sample_id,group`，且完整覆盖样本。提供 `--groups` 时按**组数**分配比例，组大小不同会使实际图片比例不同。未提供时按样本分配。固定种子和排序确保相同输入、参数得到相同分配。

分组只约束给定的组 ID；如果相邻地块图像有重叠，还需要在分组设计中考虑空间缓冲。

输出为 `variant/split/原相对路径`，同时生成逐图 `manifest.csv` 和实际计数 `split.json`。输出目录必须为新目录。

`--mode copy` 为默认模式；也支持 `hardlink`、`symlink`。硬链接共享文件内容，编辑其中一份会影响另一份。`--dry-run` 只校验和打印划分统计，不创建文件。

依赖：NumPy。来源为原天气配对划分脚本和按地块划分流程，已去掉数据集固定路径。
