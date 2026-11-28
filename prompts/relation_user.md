## 可用的关系类型（必须严格使用这些名称和domain/range约束）

{relation_descriptions}

注意: subject的类型必须匹配上面的"subject类型"，object的类型必须匹配"object类型"。
例如: 如果关系的subject类型=WellSection，则subject必须是一个WellSection实体，不能用Well实体。

## 已抽取的实体（含类型）

{entities_json}

## 文本 ({chunk_id})

{chunk_text}

## 输出要求

只返回JSON，格式如下:
```json
{{"relations": [{{"subject": "主语实体名", "predicate": "关系中文名", "predicate_en": "关系英文名", "object": "宾语实体名", "evidence": "原文片段"}}]}}
```

如果文本中没有可抽取的关系，返回: {{"relations": []}}
