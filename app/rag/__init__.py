"""RAG：Retrieval-Augmented Generation（检索增强生成）。

一句话：模型不知道你的私有资料 -> 先把相关资料检索出来，塞进 Prompt -> 再让它回答。

本包按数据流拆成 5 个文件，正好对应第 7 周的 5 个知识点：
    loader.py      文档加载：把文件变成 Document（含 metadata）
    splitter.py    文本切分：长文 -> 带重叠的小块（chunk）
    embeddings.py  向量化：文本 -> 数字数组，语义相近则距离近
    store.py       向量库：存 + 按相似度检索（这里是内存版，可换 Chroma/pgvector）
    pipeline.py    组装：检索结果 -> 带引用的上下文 -> 交给模型
"""
