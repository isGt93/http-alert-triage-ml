import json
import re
from urllib.parse import unquote, urlsplit


METHOD = re.compile(r'([A-Z]{1,20})\s+(\S+)\s+HTTP/\d(?:\.\d)?$', re.I)
STATUS = re.compile(r'HTTP/\d(?:\.\d)?\s+([1-5]\d{2})(?:\s|$)', re.I)
SEPARATOR = re.compile(r'\r?\n\r?\n')
DYNAMIC_SEGMENT = re.compile(r'/((?:\d{3,}|[0-9a-f]{16,}|[0-9a-f-]{36}))(?=/|$)', re.I)
SENSITIVE_FIELD = re.compile(
    r'(?i)(["\']?(?:access[_-]?token|refresh[_-]?token|api[_-]?key|authorization|password|passwd|'
    r'secret|session(?:id)?|token|cookie)["\']?\s*[:=]\s*)'
    r'("[^"\r\n]*"|\'[^\'\r\n]*\'|[^\s,;&}]+)'
)
SENSITIVE_HEADER = re.compile(r'(?im)^\s*(?:set-cookie|cookie|authorization|proxy-authorization)\s*:[^\r\n]*')
BEARER = re.compile(r'(?i)\bBearer\s+[a-z0-9._~+/=-]+')
PATH_SUFFIX = re.compile(r'\.([a-z0-9]{1,10})$', re.I)
TEXT_LIMIT = 2048
MISSING_VALUE = '<missing>'
TEXT_FIELDS = ('text_target', 'text_req', 'text_res')
CATEGORY_FIELDS = {
    'subtype', 'severity', 'req_method', 'req_suffix', 'req_type', 'req_shape', 'req_state',
    'res_status', 'res_status_family', 'res_type', 'res_shape', 'res_state', 'type_pair',
}


# 解析报文头、请求行和正文，保留缺失、空正文、解析异常等不同状态。
def parse_message(message, response=False, head_method=False):
    if not message.strip():
        return '', {}, '', 'missing'
    separator = SEPARATOR.search(message, 0, min(len(message), 131072))
    header_text = message[:separator.start()] if separator else message[:131072]
    lines = header_text.splitlines()
    first_line = lines[0].strip() if lines else ''
    match = STATUS.match(first_line) if response else METHOD.fullmatch(first_line)
    if not match:
        return '', {}, message, 'parse_error'
    headers = {}
    for line in lines[1:]:
        name, found, value = line.partition(':')
        if found and name.strip():
            headers[name.strip().lower()] = value.strip()
    body = message[separator.end():] if separator else ''
    state = 'body' if body else ('empty_body' if separator else 'headers_only')
    encoding = headers.get('content-encoding', 'identity').lower()
    bodyless = response and (head_method or match[1][0] == '1' or match[1] in {'204', '304'})
    declared = headers.get('content-length', '')
    if (separator and not bodyless and encoding == 'identity' and 'transfer-encoding' not in headers
            and declared.isascii() and declared.isdecimal() and len(declared) <= 12
            and len(body.encode('utf-8', errors='replace')) < int(declared)):
        state = 'short_body'
    return first_line, headers, body, state


# 读取请求目标的路径和查询串，绝对形式只保留路径部分。
def split_target(target):
    if target.lower().startswith(('http://', 'https://')):
        try:
            url = urlsplit(target)
        except ValueError:
            return '', ''
        return url.path, url.query
    path, _, query = target.partition('?')
    return path, query


# 截取正文并清理常见凭据字段，以不可逆的特征索引交给文本模型。
def redacted_text(body, headers):
    content_type = headers.get('content-type', '').lower()
    if content_type.startswith(('image/', 'video/', 'audio/', 'application/octet-stream')) or '\x00' in body[:TEXT_LIMIT]:
        return ''
    if len(body) > TEXT_LIMIT:
        top = body[:TEXT_LIMIT // 2]
        bottom = body[-TEXT_LIMIT // 2:]
        body = top + '\n' + bottom.partition('\n')[2] if '\n' in bottom else top + '\n' + bottom
    body = SENSITIVE_HEADER.sub('', body)
    body = SENSITIVE_FIELD.sub(r'\1<redacted>', body)
    return BEARER.sub('Bearer <redacted>', body)


# 提取可见报文的格式和 JSON 顶层形状。
def body_shape(body, content_type):
    if not body:
        return 'empty', 0
    start = body.lstrip()[:20].lower()
    if 'json' in content_type or start.startswith(('{', '[')):
        if len(body) <= 32768:
            try:
                parsed = json.loads(body)
            except (ValueError, RecursionError):
                return 'json_unparsed', 0
            if isinstance(parsed, dict):
                return 'json_object', len(parsed)
            if isinstance(parsed, list):
                return 'json_array', len(parsed)
            return 'json_scalar', 0
        return 'json_large', 0
    if 'form' in content_type:
        return 'form', body.count('&') + 1
    if 'html' in content_type or start.startswith(('<!doctype html', '<html')):
        return 'html', 0
    if content_type.startswith(('image/', 'video/', 'audio/', 'application/octet-stream')):
        return 'binary', 0
    return 'text', 0


# 只使用线上告警元数据与原始请求响应构造模型输入。
def extract_features(row):
    request, response = row.get('请求内容', '') or '', row.get('响应内容', '') or ''
    req_line, req_headers, req_body, req_state = parse_message(request)
    request_match = METHOD.fullmatch(req_line)
    method, target = (request_match[1].upper(), request_match[2]) if request_match else (MISSING_VALUE, '')
    res_line, res_headers, res_body, res_state = parse_message(response, response=True, head_method=method == 'HEAD')
    status_match = STATUS.match(res_line)
    status = status_match[1] if status_match else MISSING_VALUE
    path, query = split_target(target)
    query_names = [unquote(part.partition('=')[0])[:64] for part in query.split('&')[:64] if part]
    normalized_path = DYNAMIC_SEGMENT.sub('/<id>', path)[:2048]
    suffix = PATH_SUFFIX.search(normalized_path.rsplit('/', 1)[-1])
    req_type = req_headers.get('content-type', '').partition(';')[0].strip().lower()[:80] or MISSING_VALUE
    res_type = res_headers.get('content-type', '').partition(';')[0].strip().lower()[:80] or MISSING_VALUE
    req_shape, req_items = body_shape(req_body, req_type)
    res_shape, res_items = body_shape(res_body, res_type)
    return {
        'subtype': (row.get('告警子类型') or '').strip() or MISSING_VALUE,
        'severity': (row.get('告警级别') or '').strip() or MISSING_VALUE,
        'req_method': method,
        'req_suffix': suffix[1].lower() if suffix else MISSING_VALUE,
        'req_depth': len([part for part in path.split('/') if part]),
        'req_target_length': len(target),
        'req_query_count': query.count('&') + 1 if query else 0,
        'req_header_count': len(req_headers),
        'req_message_length': len(request),
        'req_body_length': len(req_body),
        'req_type': req_type,
        'req_shape': req_shape,
        'req_items': req_items,
        'req_state': req_state,
        'res_status': status,
        'res_status_family': status[0] if status_match else MISSING_VALUE,
        'res_header_count': len(res_headers),
        'res_message_length': len(response),
        'res_body_length': len(res_body),
        'res_type': res_type,
        'res_shape': res_shape,
        'res_items': res_items,
        'res_state': res_state,
        'res_redirect': int(bool(status_match and status[0] == '3' and 'location' in res_headers)),
        'type_pair': req_type + ' | ' + res_type,
        'body_size_ratio': min(10_000, len(res_body) / max(1, len(req_body))),
        'text_target': normalized_path + ' ' + ' '.join(query_names),
        'text_req': redacted_text(req_body, req_headers),
        'text_res': redacted_text(res_body, res_headers),
    }
