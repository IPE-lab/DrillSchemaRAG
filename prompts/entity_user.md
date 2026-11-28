## 可抽取的实体类型（严格按Schema定义）

{type_descriptions}

{constraint_rules}

## 文本 ({chunk_id})

{chunk_text}

## 输出要求

只返回JSON，格式如下:
```json
{{"entities": [{{"name": "实体名", "type": "类型英文名", "properties": {{"属性名": "值（含单位）"}}, "evidence": "原文片段"}}]}}
```

注意:
- name必须是具体名词，不能是属性名、数字、深度区间
- properties的数值必须保留原文单位
- 地层名的type是Formation，不是WellSection
- 如果文本中没有可抽取的实体，返回: {{"entities": []}}
