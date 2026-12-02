# HTTP 告警三分类

模型读取一对 HTTP 请求和响应，给出「攻击成功」「攻击失败」「误报」中的一个以及对应置信度。模型由字符 n-gram TF-IDF、报文结构特征和多项逻辑回归组成，置信度取预测类别经温度缩放后的概率。

## 运行

安装依赖后执行以下批量测试命令。发布在 Python 3.13 上验证。

```sh
python -m pip install -r requirements.txt
python evaluate_csv.py --csv examples/test100.csv --output test100_results.csv
```

结果文件包含预期结果、预测结果、置信度以及各类别概率，终端同时显示准确率和混淆矩阵。可以换成自己的 UTF-8 CSV，表头为 `请求内容,响应内容,预期结果`。预期结果仅用于评分比对。

单条打分时，把两个 HTTP 字符串分别放入 JSON 的 `request` 和 `response` 字段。

```sh
python predict.py --input pair.json
```

`model.npz` 是模型参数，由上述脚本默认加载。两个脚本也都支持 `--model` 指定模型路径。

## 样例和评估

`examples/test100.csv` 包含 100 条合成报文，覆盖三类结果。所有主机名都使用 `triage-demo.invalid`，样例用于验证 CSV 格式与打分流程。脚本仅解析本地字符串。

原实验共纳入 10,000 条标注 HTTP 告警，其中 7,008 条用于模型拟合。模型在原 1,498 条分组留出样本上的三选一准确率为 89.9%，Macro-F1 为 0.864，攻击成功召回率为 66.5%。这些指标使用原有投票标签计算。
