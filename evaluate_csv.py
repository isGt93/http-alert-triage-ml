import argparse
import csv
from pathlib import Path
import sys

import numpy as np
from sklearn.metrics import confusion_matrix, f1_score

from predict import DEFAULT_MODEL, LABELS, http_features, model_probabilities


INPUT_COLUMNS = ('请求内容', '响应内容', '预期结果')
OUTPUT_COLUMNS = ('序号', '预期结果', '预测结果', '置信度', '是否正确', *(f'{label}概率' for label in LABELS))


# 读取三列评估样本，保留报文原有引号、空格和换行。
def read_cases(path):
    csv.field_size_limit(64 * 1024 * 1024)
    with path.open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream, strict=True)
        header = reader.fieldnames or []
        if len(header) != len(INPUT_COLUMNS) or set(header) != set(INPUT_COLUMNS):
            raise ValueError('CSV 表头必须包含且仅包含 请求内容、响应内容、预期结果')
        cases = []
        for index, row in enumerate(reader, start=1):
            if None in row or any(value is None for value in row.values()):
                raise ValueError(f'第 {index} 条记录的列数与表头不一致')
            expected = row['预期结果'].strip()
            if expected not in LABELS:
                raise ValueError(f'第 {index} 条记录预期结果无效，请使用攻击成功、攻击失败或误报')
            cases.append((row['请求内容'], row['响应内容'], expected))
    if not cases:
        raise ValueError('CSV 中没有测试数据')
    return cases


# 批量加载模型并输出逐条预测，用预期结果计算三分类指标。
def evaluate(csv_path, model_path, output_path):
    cases = read_cases(csv_path)
    features = http_features((request, response) for request, response, _ in cases)
    probabilities = model_probabilities(features, model_path)
    chosen = probabilities.argmax(axis=1)
    expected = np.asarray([LABELS.index(label) for _, _, label in cases])
    correct = chosen == expected
    rows = ((i + 1, LABELS[expected[i]], LABELS[label], f'{row[label]:.8f}',
             '是' if correct[i] else '否', *(f'{value:.8f}' for value in row))
            for i, (label, row) in enumerate(zip(chosen, probabilities, strict=True)))
    with output_path.open('x', encoding='utf-8-sig', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(OUTPUT_COLUMNS)
        writer.writerows(rows)
    indices = list(range(len(LABELS)))
    matrix = confusion_matrix(expected, chosen, labels=indices)
    print(f'测试 {len(cases)} 条，正确 {correct.sum()} 条，准确率 {correct.mean():.2%}，'
          f'Macro-F1 {f1_score(expected, chosen, labels=indices, average="macro", zero_division=0):.4f}')
    print('混淆矩阵｜实际结果（行）→ 预测结果（列）')
    print('\t'.join(('实际/预测', *LABELS)))
    for label, counts in zip(LABELS, matrix, strict=True):
        print('\t'.join((label, *(str(count) for count in counts))))
    print(f'逐条结果：{output_path.resolve()}')


# 解析本地测试参数，默认使用已经训练好的单一三分类模型。
def main():
    parser = argparse.ArgumentParser(description='用三列 CSV 测试 HTTP 告警三分类模型')
    parser.add_argument('--csv', required=True, type=Path, help='测试 CSV 文件')
    parser.add_argument('--model', type=Path, default=DEFAULT_MODEL, help='三分类模型 model.npz')
    parser.add_argument('--output', type=Path, help='新的结果 CSV 路径')
    args = parser.parse_args()
    output = args.output or args.csv.with_name(args.csv.stem + '_results.csv')
    if output.exists():
        parser.error('结果文件已存在，请用 --output 指定新文件')
    try:
        evaluate(args.csv, args.model, output)
    except (OSError, ValueError, csv.Error) as error:
        parser.error(str(error))


if __name__ == '__main__':
    sys.stdout.reconfigure(encoding='utf-8')
    sys.stderr.reconfigure(encoding='utf-8')
    main()
