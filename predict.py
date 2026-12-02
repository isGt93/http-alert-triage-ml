import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.sparse import hstack
from scipy.special import softmax
from sklearn.feature_extraction import FeatureHasher
from sklearn.feature_extraction.text import HashingVectorizer, TfidfTransformer

from http_features import TEXT_FIELDS, extract_features


LABELS = ('攻击成功', '攻击失败', '误报')
DEFAULT_MODEL = Path(__file__).resolve().parent / 'model.npz'


# 从请求与响应统一提取训练时使用的特征。
def http_features(pairs):
    return pd.DataFrame.from_records(
        extract_features({'请求内容': request, '响应内容': response}) for request, response in pairs
    ).drop(columns=['subtype', 'severity'])


# 重建三路文本 TF-IDF 和报文结构特征，计算校准概率。
def model_probabilities(features, model_path):
    vectorizer = HashingVectorizer(analyzer='char', ngram_range=(3, 5), n_features=2**16,
                                   alternate_sign=False, norm=None, dtype=np.float32)
    records = features.drop(columns=list(TEXT_FIELDS)).to_dict(orient='records')
    scaled = ({key: value if isinstance(value, str) else float(np.log1p(value)) / 4
               for key, value in record.items()} for record in records)
    structure = FeatureHasher(n_features=2048, input_type='dict', dtype=np.float32,
                              alternate_sign=False).transform(scaled)
    with np.load(model_path, allow_pickle=False) as model:
        if model['format_version'].item() != 1:
            raise ValueError('模型格式版本不受支持')
        channels = []
        for field in TEXT_FIELDS:
            transformer = TfidfTransformer(sublinear_tf=True)
            transformer.idf_ = model[field]
            channels.append(transformer.transform(vectorizer.transform(features[field])))
        encoded = hstack([*channels, structure], format='csr')
        logits = encoded @ model['coef'].T + model['intercept']
        return softmax(logits / model['temperature'].item(), axis=1)


# 对单组 HTTP 请求和响应返回三选一结果。
def classify(request, response, model_path=DEFAULT_MODEL):
    if not isinstance(request, str) or not isinstance(response, str):
        raise ValueError('request 和 response 必须为字符串')
    probabilities = model_probabilities(http_features([(request, response)]), model_path)[0]
    chosen = probabilities.argmax()
    return {'label': LABELS[chosen], 'confidence': float(probabilities[chosen]),
            'probabilities': dict(zip(LABELS, probabilities.tolist(), strict=True))}


# 从 JSON 文件或标准输入评分，结果使用 JSON 输出。
def main():
    parser = argparse.ArgumentParser(description='HTTP 告警三分类模型')
    parser.add_argument('--model', type=Path, default=DEFAULT_MODEL)
    parser.add_argument('--input', type=Path, help='包含 request、response 的 JSON 文件')
    args = parser.parse_args()
    try:
        payload = json.loads(args.input.read_text(encoding='utf-8-sig') if args.input else sys.stdin.read())
        if not isinstance(payload, dict) or set(payload) != {'request', 'response'}:
            raise ValueError('输入 JSON 应包含 request 和 response 两个字段')
        result = classify(payload['request'], payload['response'], args.model)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(json.dumps(result, ensure_ascii=True))


if __name__ == '__main__':
    main()
