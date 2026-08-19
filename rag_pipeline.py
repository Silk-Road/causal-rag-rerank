# -*- coding: utf-8 -*-
"""
Causal-attention re-ranking for RAG terminal retrieval — local pipeline
======================================================================

Fully local RAG pipeline accompanying the paper
"From Association to Causation: Improving Retrieval Precision of
Retrieval-Augmented Generation via Causal Relations and an Attention Mechanism"
(preprint; method disclosed in Chinese Invention Patent No. 202410791744.3).

Pipeline: document parsing/cleaning -> chunking -> BGE-M3 embedding ->
similarity retrieval with threshold -> causal-attention re-ranking hook ->
on-the-fly local translation of foreign-language chunks -> prompt-based
generation with a local LLM (default Qwen3-4B, which also serves as the
translation module; no external API is used).

Configuration via environment variables (all optional):
    LLM_PATH        base LLM, a local path or a HuggingFace id
                    (default "Qwen/Qwen3-4B", auto-download)
    EMBEDDING_PATH  embedding model, local path or HF id
                    (default "BAAI/bge-m3")
    RAG_DATA_DIR    knowledge-base document directory (default ./data)
    RAG_CACHE_DIR   embedding cache directory (default ./cache)

Tested with: python 3.11 / torch 2.7 (mps) / transformers 5.6 /
sentence-transformers 2.7. Note: on Apple Silicon with torch 2.7, long
prompts (>~5K tokens) blow up MPS memory; MAX_CONTEXT_CHARS caps the
single-turn input (~3K tokens) and longer contexts are answered in slices
and fused (see multi_agent_response).
"""

import os
import re
import json
import time
import pickle
from typing import List

import torch
import numpy as np
from tqdm import tqdm
from langdetect import detect

from transformers import AutoTokenizer, AutoModelForCausalLM
from sentence_transformers import SentenceTransformer

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyMuPDFLoader, Docx2txtLoader, TextLoader

# ============================================================
# 0. 路径与超参数（均可通过环境变量覆盖，见文件头说明）
# ============================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
LLM_PATH = os.environ.get("LLM_PATH", "Qwen/Qwen3-4B")            # 基座大模型（同时承担翻译）
EMBEDDING_PATH = os.environ.get("EMBEDDING_PATH", "BAAI/bge-m3")  # 向量化模型
REPORT_PATH = os.environ.get("RAG_DATA_DIR", os.path.join(BASE_DIR, "data"))   # 知识库文档目录
CACHE_DIR = os.environ.get("RAG_CACHE_DIR", os.path.join(BASE_DIR, "cache"))   # 向量库缓存目录
os.makedirs(CACHE_DIR, exist_ok=True)

knowledge_embeddings_path = os.path.join(CACHE_DIR, "knowledge_embeddings_np.npy")
paper_dir_path = os.path.join(CACHE_DIR, "paper_dir.npy")
documents_path = os.path.join(CACHE_DIR, "documents.pkl")

DEVICE = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")

# 检索相关
SIM_THRESHOLD = 0.6        # 文档相似度主阈值
SIM_THRESHOLD_FALLBACK = 0.45  # 无文档过主阈值时的兜底阈值
TOP_N_CHUNK = 3            # 单文档内取最相关的 chunk 数

# 生成相关（Qwen3-4B 原生上下文 32K，但 torch 2.7 的 MPS 后端在长序列注意力时会物化 L×L 注意力矩阵，
# 实测 >5K tokens 后内存暴涨至几十甚至上百GB并触发swap，生成速度骤降；因此将单轮输入限制在 ~3K tokens 以内，
# 更长的知识库由 multi_agent_response 分片多轮回答再融合）
MAX_CONTEXT_CHARS = 4000   # 单轮输入给 LLM 的知识库最大字符数（约3.4K tokens）
MAX_NEW_TOKENS = 1024      # 单轮最大生成 token 数

# ============================================================
# 1. 加载基座大模型 Qwen3-4B 与向量化模型 bge-m3
# ============================================================
tokenizer = AutoTokenizer.from_pretrained(LLM_PATH, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(
    LLM_PATH,
    torch_dtype=torch.bfloat16,
    low_cpu_mem_usage=True,
    trust_remote_code=True,
).to(DEVICE).eval()

# bge-m3，dense 向量 1024 维；normalize_embeddings=True 后点积即余弦相似度。
# 注意：bge-m3 与 Qwen3-4B 同时放在 MPS 上会导致统一内存膨胀（>100GB，触发swap，生成速度骤降），
# 因此embedding固定在CPU上运行（检索时的encode量很小，CPU足够；知识库构建为一次性开销）。
EMBEDDING_DEVICE = "cpu"
embedding_model = SentenceTransformer(EMBEDDING_PATH, device=EMBEDDING_DEVICE)
embedding_model.max_seq_length = 8192  # 与原 FlagEmbedding 调用的 max_length=8192 保持一致
print("=" * 40, "Loading Model Complete", "=" * 40)


def qwen_chat(prompt: str,
              system: str = "假设你是一位严谨的智能助理",
              temperature: float = 0.1,
              top_k: int = 20,
              max_new_tokens: int = MAX_NEW_TOKENS) -> str:
    """
    Qwen3-4B 单轮对话生成，替代原 GLM 的 model.chat(tokenizer, ...)。
    enable_thinking=False 关闭思考模式，避免 RAG 流程中输出 <think> 内容。
    """
    inputs = tokenizer.apply_chat_template(
        [{"role": "system", "content": system},
         {"role": "user", "content": prompt}],
        add_generation_prompt=True,
        tokenize=True,
        return_tensors="pt",
        return_dict=True,
        enable_thinking=False,
    )
    inputs = inputs.to(DEVICE)
    n_in = inputs["input_ids"].shape[1]
    gen_kwargs = dict(
        max_new_tokens=max_new_tokens,
        do_sample=temperature > 0,
        temperature=temperature if temperature > 0 else None,
        top_k=top_k if temperature > 0 else None,
        top_p=0.95 if temperature > 0 else None,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=tokenizer.eos_token_id,
    )
    gen_kwargs = {k: v for k, v in gen_kwargs.items() if v is not None}
    if DEVICE == "mps":
        torch.mps.empty_cache()  # 生成前释放未用的MPS缓存块，避免显存累积触发swap
    t0 = time.time()
    with torch.no_grad():
        outputs = model.generate(**inputs, **gen_kwargs)
    dt = time.time() - t0
    n_out = outputs.shape[1] - n_in
    print("[qwen_chat] 输入{} tok，生成{} tok，耗时{:.1f}s（{:.1f} tok/s）".format(
        n_in, n_out, dt, n_out / max(dt, 1e-6)))
    outputs = outputs[:, inputs["input_ids"].shape[1]:]
    text = tokenizer.decode(outputs[0], skip_special_tokens=True)
    # 兜底去除可能残留的 <think>...</think>
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
    return text


# ============================================================
# 2. 提示词模版
# ============================================================
PROMPT_TEMPLATE = """已知信息：
{context} 

根据上述已知信息，简洁和专业的来回答用户的问题。答案请使用中文。 问题是：{question}"""

STRICT_PROMPT_TEMPLATE = """已知信息：
{context} 

根据上述已知信息，严格地根据文档回答用户的问题，要符合原文内容。如果无法从中得到答案，
请说 “根据已知信息无法回答该问题” 或 “没有提供足够的相关信息”，不允许在答案中添加编造成分，答案请使用中文。 
问题是：{question}"""


def generate_prompt(question: str, related_chunks: List[str], prompt_template=PROMPT_TEMPLATE) -> str:
    context = "".join([chunk for chunk in related_chunks])
    prompt = prompt_template.replace("{question}", question).replace("{context}", context)
    return prompt


def strict_generate_prompt(question: str, related_chunks: List[str],
                           prompt_template=STRICT_PROMPT_TEMPLATE) -> str:
    context = "".join([chunk for chunk in related_chunks])
    prompt = prompt_template.replace("{question}", question).replace("{context}", context)
    return prompt


# ============================================================
# 3. 文档解析与清洗
# ============================================================
def extract_pdf_data(data):
    # 将pdf文本解析的数据转为单一的字符串列表
    page_contents = []
    for i in range(len(data)):
        # 输出为字符串列表
        tmp = list(filter(None, data[i].page_content.replace('一', '').replace('-', '').replace('�', '').replace('　', '').replace('\xa0', '').split('\n')))  # 过滤空''这类空字符
        # 合并多个字符串为一个字符，如'前', '言', 合并为“前言”
        tmp = ''.join(s for s in tmp)
        page_contents.append(tmp)
    # 再转为一个字符串, 以便下步使用chunk_split来对整个文档进行切分
    page_contents = ''.join(page_content for page_content in page_contents)
    return page_contents


def remove_useless_string(input_str):
    # 去除目录中连续点号、页码和URL这类无用字符
    pattern = r'[\. ]{2,}[\s\w\.]+'
    url_pattern = r'http[s]?://(?:[a-zA-Z]|[0-9]|[$-_@.&+]|[!*\\(\\),]|(?:%[0-9a-fA-F][0-9a-fA-F]))+'
    url_pattern2 = r'http[s]? : / /(?:[a-zA-Z]|[0-9]|[$-_@.&+]|[!*\\(\\),]|(?:%[0-9a-fA-F][0-9a-fA-F]))+'
    url_pattern3 = r'www[.](?:[a-zA-Z]|[0-9]|[$-_@.&+]|[!*\\(\\),]|(?:%[0-9a-fA-F][0-9a-fA-F]))+'
    result = re.sub(pattern, '', input_str)
    result = re.sub(url_pattern, '', result)
    result = re.sub(url_pattern2, '', result)
    result = re.sub(url_pattern3, '', result)
    result = result.replace('•', '')
    return result


def delete_duplicate_string(str_list):
    """去掉重复字符串，这种方法能保持之前的字符串顺序"""
    unique_strings = []
    seen = set()
    for string in str_list:
        if string not in seen:
            unique_strings.append(string)
            seen.add(string)
    return unique_strings


text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=4096,   # chunk_size越大，后期embedding的时间会相应增加
    chunk_overlap=512,
    length_function=len,
    add_start_index=True,
)


# ============================================================
# 4. 本地翻译（替代翻译API）
# ============================================================
def translate(sentence: str, src_lan: str, tgt_lan: str = "zh") -> str:
    """
    基于本地 Qwen3-4B 的翻译，替换原小牛翻译API。
    src_lan 为 langdetect 检测的语种代码，tgt_lan 默认 'zh'（中文）。
    """
    lang_map = {'en': '英文', 'ru': '俄文', 'ar': '阿拉伯文', 'fr': '法文', 'de': '德文',
                'ja': '日文', 'zh-cn': '中文', 'zh-tw': '中文', 'zh': '中文'}
    source_lang = lang_map.get(src_lan, '外文')
    target_lang = '中文' if tgt_lan == 'zh' else tgt_lan
    # 单次翻译输入过长时按 3000 字符切分（远小于 Qwen3-4B 的 32K 上下文）
    if len(sentence) > 3000:
        sub_chunks = [sentence[i:i + 3000] for i in range(0, len(sentence), 3000)]
        return "".join(translate(sub, src_lan, tgt_lan) for sub in sub_chunks)
    system_message = f"你是一位语言专家，专长于将{source_lang}翻译为{target_lang}。把事情做好，不要被篇幅限制，\
务必将整个段落翻译完整。"
    translation_prompt = f"""这是一个将{source_lang}翻译为{target_lang}的任务，请提供以下文字翻译为{target_lang}，并输出翻译文本。\
不要对翻译提供任何额外的解释，也不要输出除翻译文本外任何其它额外内容。\
专业术语、机构名称、人名等在翻译后的括号内标注原文。
{source_lang}: {sentence}
{target_lang}:"""
    return qwen_chat(translation_prompt, system=system_message, temperature=0.1)


def split_knowledge(text):
    # 解决解析的文档出现多个单词相连的情况
    split_text = re.split(r'(?<=[a-z])(?=[A-Z])|(?<=[A-Z][a-z])(?=[A-Z])|(?<=[a-z])(?=\d)|(?<=[A-Z])(?=\d)|\s+', text)
    processed_text = ''
    for word in split_text:
        processed_text += word + ' '
    return processed_text


def translate_knowledge(knowledge):
    # 判断知识库语种，如果是外文，则进行翻译
    knowledge_tmp2 = ''
    for i in range(len(knowledge[0])):
        tmp = knowledge[0][i]
        # 如果tmp的数据类型为list，则抽取里面第1个数据，因为detect的输入必须是字符串
        if tmp.__class__ == list:
            tmp_ = tmp[0]
        else:
            tmp_ = tmp
        try:
            chunk_knowledge_language = detect(tmp_)
        except Exception:
            chunk_knowledge_language = 'zh-cn'  # 检测失败时按中文处理，不翻译
        if chunk_knowledge_language != 'zh-cn' and chunk_knowledge_language != 'ko':
            # 出现将汉文检测为韩文的'ko'的情况
            print("正对检索的第{}部分外文知识库进行翻译".format(i + 1), "\n", tmp_[:200])
            tmp_ = translate(split_knowledge(tmp_), chunk_knowledge_language, 'zh')
            if tmp_.__class__ == list:
                tmp_ = tmp_[0]
        knowledge_tmp2 += tmp_  # 给strict_generate_prompt的输入必须是一整个字符串
    # knowledge_tmp为字符串
    return knowledge_tmp2


# ============================================================
# 5. 知识库构建（有缓存则直接读取）
# ============================================================
if os.path.exists(documents_path):
    # 以文件为单位加载其embedding
    embeddings_knowledges = np.load(knowledge_embeddings_path)
    # 加载文件路径
    paper_dir = np.load(paper_dir_path, allow_pickle=True)
    # 加载文件chunk
    with open(documents_path, 'rb') as file:
        documents = pickle.load(file)
    print("===> 已加载缓存向量库，共{}份文档".format(len(paper_dir)))
else:
    # 读取本地文档
    paper_dir = []
    sentences = []
    failed_pdf_dir = []  # 存储解析失败的pdf文档路径

    filelist = []
    for root, dirs, files in os.walk(REPORT_PATH):
        for file in files:
            filelist.append(root + '/' + file)
    for file in tqdm(filelist, desc="Processing", postfix="Complete"):
        try:
            if file.endswith(".pdf") or file.endswith(".PDF"):
                print("目前读取文件为 ===>", file)
                loader = PyMuPDFLoader(file)
                data = loader.load()
                page_content = extract_pdf_data(data)
                # 说明pdf解析失败，出现乱码，则解析下一个pdf文件
                if "cid:" in page_content:
                    failed_pdf_dir.append(file)
                    continue
                # 说明pdf解析失败，出现生僻字，则解析下一个pdf文件
                if any(strange_str in page_content for strange_str in ['犾', '犿', '狅', '狉', '犲', '犻', '狊', '狏', '犱', '狋', '狔', '犺', '犪', '犞', '犌', '犅', '犐', '犆', '犛']):
                    failed_pdf_dir.append(file)
                    continue
                # 说明pdf是以图片形式，也没有保存成功
                if page_content == '':
                    failed_pdf_dir.append(file)
                    continue
                paper_dir.append(file)
                # 移除解析时无用的字符
                page_content = remove_useless_string(page_content)
                sentences.append(page_content)  # 每个sentence对应一整篇文章
            if file.endswith('.docx'):
                loader = Docx2txtLoader(file)
                data = loader.load()
                page_content = extract_pdf_data(data)
                if page_content == '':
                    failed_pdf_dir.append(file)
                    continue
                paper_dir.append(file)
                page_content = remove_useless_string(page_content)
                if page_content == '':
                    failed_pdf_dir.append(file)
                    continue
                sentences.append(page_content)
            if file.endswith('.txt'):
                loader = TextLoader(file, autodetect_encoding=True)
                data = loader.load()
                page_content = extract_pdf_data(data)
                paper_dir.append(file)
                page_content = remove_useless_string(page_content)
                sentences.append(page_content)
        except Exception as e:
            print("解析失败，跳过 {}: {}".format(file, e))
            continue
    # documents与sentences序号对齐
    documents = []
    for i in range(len(sentences)):
        tmp_texts = text_splitter.split_text(sentences[i])
        documents.append(tmp_texts)
    # 对读取的所有文本进行向量化
    embeddings_knowledges = []
    keep_index = []  # 记录成功向量化的文档序号，保证paper_dir/documents/embeddings三者对齐
    for i in range(len(documents)):
        try:
            print("===> Current embedding documents is {}".format(i))
            print("===> Current embedding documents dir is {}".format(paper_dir[i]))
            tmp_embeddings_knowledge = embedding_model.encode(
                documents[i],            # embedding的输入是list
                batch_size=12,
                normalize_embeddings=True,
                show_progress_bar=False,
            )
            embeddings_knowledges.append(np.mean(tmp_embeddings_knowledge, axis=0))
            keep_index.append(i)
        except Exception as e:
            # 无法向量化的文件，删除相应的paper_dir和documents，保证序号对齐
            print("向量化失败，剔除 {}: {}".format(paper_dir[i], e))
            continue
    paper_dir = [paper_dir[i] for i in keep_index]
    documents = [documents[i] for i in keep_index]
    # 对文件级均值向量再做一次归一化，保证点积即余弦相似度
    embeddings_knowledges = np.array(embeddings_knowledges)
    embeddings_knowledges = embeddings_knowledges / np.linalg.norm(embeddings_knowledges, axis=1, keepdims=True)
    print("===> Knowledges Embedding complete, shape:", embeddings_knowledges.shape)
    # 保存向量化的知识库
    np.save(knowledge_embeddings_path, embeddings_knowledges)
    # 保存文件的路径
    np.save(paper_dir_path, np.array(paper_dir))
    # 保存documents/chunk
    with open(documents_path, 'wb') as file:
        pickle.dump(documents, file)
    print("===> 向量库初始化已完成")

if len(documents) == 0:
    raise SystemExit(
        "知识库为空：未在 {} 中找到可解析的 .pdf/.docx/.txt 文档。\n"
        "请将文档放入该目录（或用环境变量 RAG_DATA_DIR 指定），再重新运行。".format(REPORT_PATH))


# ============================================================
# 6. 检索与chunk策略
# ============================================================
def readfile_embedding_chunk(file_dir):
    """读取单文件，并进行embedding，切分为chunk/document"""
    file_name = file_dir.split('/')[-1]
    if file_name.endswith(".pdf") or file_name.endswith(".PDF"):
        loader = PyMuPDFLoader(file_dir)
        data = loader.load()
        page_content = extract_pdf_data(data)
        if "cid:" in page_content:
            return "文件{}解析失败".format(file_name), '', ''
        if any(strange_str in page_content for strange_str in ['犾', '犿', '狅', '狉', '犲', '犻', '狊', '狏', '犱', '狋', '狔', '犺', '犪', '犞', '犌', '犅', '犐', '犆', '犛']):
            return "文件{}解析失败".format(file_name), '', ''
        if page_content == '':
            return "文件{}解析失败".format(file_name), '', ''
        page_content = remove_useless_string(page_content)
    if file_name.endswith('.docx'):
        loader = Docx2txtLoader(file_dir)
        data = loader.load()
        page_content = extract_pdf_data(data)
        page_content = remove_useless_string(page_content)
        if page_content == '':
            return "文件{}解析失败".format(file_name), '', ''
    if file_name.endswith('.txt'):
        loader = TextLoader(file_dir, autodetect_encoding=True)
        data = loader.load()
        page_content = extract_pdf_data(data)
        page_content = remove_useless_string(page_content)
    print("file_dir in readfile_embedding_chunk function is:\n", file_dir)
    chunks = text_splitter.split_text(page_content)
    chunks_embeddings_knowledge = embedding_model.encode(
        chunks,
        batch_size=12,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    file_embedding = np.mean(chunks_embeddings_knowledge, axis=0)
    return page_content, chunks, file_embedding


def compute_token_number(document):
    # document为字符串列表
    num = 0
    for i in range(len(document)):
        num += len([''.join(s) for s in document[i]])
    return num


def embed_texts(texts):
    """对字符串列表进行bge-m3向量化并归一化，替代原FlagEmbedding调用"""
    vecs = embedding_model.encode(texts, batch_size=12, normalize_embeddings=True, show_progress_bar=False)
    return np.array(vecs)


def document_chunk_strategy_single_document_multi_chunk(documents, paper_dir, max_n_document_index_with_threshold, query_embeddings):
    # 策略一：如果只有一个最相关文档，且该文档长度小于LLM输入上限，则将整个文档作为chunk，保证prompt信息完整性
    chunks = []
    document_chunk = {}  # 数据结构为文档路径或文件名作为key，相关chunk作为value
    if len(max_n_document_index_with_threshold) == 1:
        document_dir = paper_dir[max_n_document_index_with_threshold[0]]
        document_name = document_dir.split('/')[-1].split('.')[0]
        # Qwen3-4B 支持32K上下文，这里以字符数近似限制输入规模
        if compute_token_number(documents[max_n_document_index_with_threshold[0]]) < MAX_CONTEXT_CHARS:
            tmp_chunk = []
            for i in range(len(documents[max_n_document_index_with_threshold[0]])):
                tmp_chunk.append(documents[max_n_document_index_with_threshold[0]][i])
            document_chunk[document_name] = tmp_chunk
            return document_dir, document_chunk
        else:
            # 如果大文档超过LLM输入限制，将大文档按常规流程切分为chunk再检索
            # 注意：所有chunk一次性批量encode，避免逐个encode在MPS上造成显存累积（交换内存导致生成极慢）
            document_chunk_embeding = embed_texts(documents[max_n_document_index_with_threshold[0]])
            if DEVICE == "mps":
                torch.mps.empty_cache()  # 及时释放embedding占用的MPS缓存，为后续生成腾内存
            similarity = query_embeddings @ document_chunk_embeding.T
            max_chunk_num = len(np.unique(similarity))
            if max_chunk_num >= TOP_N_CHUNK:
                max_n_chunk_index = np.argpartition(similarity, -TOP_N_CHUNK)[0][-TOP_N_CHUNK:]
            else:
                max_n_chunk_index = np.argpartition(similarity, -max_chunk_num)[0][-max_chunk_num:]
            tmp_chunk = []
            for k in max_n_chunk_index:
                tmp_chunk.append(documents[max_n_document_index_with_threshold[0]][k])
            document_chunk[document_name] = tmp_chunk
            return document_dir, document_chunk
    else:
        raise ValueError("The length `max_n_document_index_with_threshold` must be 1")


def document_chunk_strategy_cross_documents(documents, paper_dir, max_n_document_index_with_threshold, query_embeddings):
    # 策略二：跨文档
    if len(max_n_document_index_with_threshold) > 1:
        document_chunk = {}
        document_dir = []
        for i in max_n_document_index_with_threshold:
            document_dir_tmp, document_chunk_tmp = document_chunk_strategy_single_document_multi_chunk(
                documents, paper_dir, [i], query_embeddings)
            document_chunk.update(document_chunk_tmp)
            document_dir.append(document_dir_tmp)
        return document_dir, document_chunk
    else:
        raise ValueError("The length of `max_n_document_index_with_threshold` must larger than 1")


def embeddings_query(query):
    # query示例：['反虚假信息的方法有哪些？']
    query_embeddings = embed_texts(query)
    return query_embeddings


# ============================================================
# 7. 生成（含多智能体分布式分析）
# ============================================================
def RAG_Agent(knowledge_tmp, query, top_k, temperature, max_len=MAX_CONTEXT_CHARS):
    if knowledge_tmp != '':
        print("正在生成")
        prompt = generate_prompt(query[0], knowledge_tmp[:max_len])
        response = qwen_chat(prompt, temperature=temperature, top_k=top_k)
    else:
        # 没有检索到相关知识库
        print("没有检索到相关知识库，以下直接基于大模型生成：")
        response = qwen_chat(query[0], temperature=temperature, top_k=top_k)
    return response


def multi_agent_response(knowledge_tmp, query, top_k, temperature, max_len=MAX_CONTEXT_CHARS):
    # 知识库未超上限时直接生成；否则分片由多个“智能体”分别回答，最后一个智能体综合
    if len(knowledge_tmp) < max_len:
        final_response = RAG_Agent(knowledge_tmp, query, top_k, temperature)
    else:
        response = ''
        for i in range(len(knowledge_tmp) // max_len):
            response_tmp = RAG_Agent(knowledge_tmp[i * max_len:(i + 1) * max_len], query, top_k, temperature)
            # 去掉'根据已知信息，'这类无需的开头字符
            response_tmp = re.sub(r'^根据已知信息[，,]?\s*', '', response_tmp)
            response += response_tmp + '。'
        # 融合智能体
        final_response = RAG_Agent(response, query, top_k, temperature)
    return final_response


# ============================================================
# 8. 主流程
# ============================================================
def main():
    # 测试问题（可按需修改）；test-data内含中医方剂等文档，疑问句会触发知识库检索
    query_info = {
        "type": "chatting",
        "file-id": "123.pdf",
        "chat-session-id": "456",
        "query": {
            "question": "按照中医的理论，如果不停的咳嗽，如何治疗，该吃什么药呢？",
            "temperature": 0.1,
            "top-k": 3
        }
    }

    print("Query的类型是： \n", query_info['type'])
    print("embeddings_knowledges 维度是： \n", embeddings_knowledges.shape)

    # query保留列表数据类型，因为embedding模型的输入必须是列表
    query = [query_info['query']['question']]
    temperature = query_info['query']['temperature']
    top_k = query_info['query']['top-k']  # 最相关的k个文档
    print("问题是：\n", query)

    # 问题分解（思维链前置，打印供参考）
    decomposed = qwen_chat('要回答以下问题，需要分解为哪几个问题：' + query[0],
                           temperature=temperature, top_k=top_k)
    print("问题分解结果：\n", decomposed)

    # 增加策略：如果提的问题是疑问句，根据知识库进行检索，否则直接丢给基座模型LLM
    try:
        if query[0].strip().endswith('?') or query[0].strip().endswith('？'):
            query_embeddings = embeddings_query(query)
            knowledge_similarity = query_embeddings @ embeddings_knowledges.T
            # documents与sentences序号对齐, 因而根据max_n_document_index来索引paper_dir得到文件路径
            max_n_document_index = np.argsort(knowledge_similarity)[0][-top_k:]  # 最相关的k个文档
            max_n_document_index_with_threshold = []
            # 设定阈值筛选最相关的文档，否则仅基于max_n_document_index可能会得到不相关的文档
            for i in max_n_document_index:
                if knowledge_similarity[0][i] >= SIM_THRESHOLD:
                    max_n_document_index_with_threshold.append(i)
            # 如果没有大于阈值的，则取排序最高的文档，但要求大于兜底阈值
            if len(max_n_document_index_with_threshold) == 0 and \
                    knowledge_similarity[0][max_n_document_index[-1]] > SIM_THRESHOLD_FALLBACK:
                max_n_document_index_with_threshold.append(max_n_document_index[-1])
            print("the value of max_n_document_index_with_threshold is : ", '=' * 20, '>\n',
                  max_n_document_index_with_threshold)
            if len(max_n_document_index_with_threshold) > 0:
                # 打印最相关文档路径
                file_id = []
                for i in max_n_document_index_with_threshold:
                    file_id.append(paper_dir[i])
                if len(max_n_document_index_with_threshold) == 1:
                    document_dir, document_chunk = document_chunk_strategy_single_document_multi_chunk(
                        documents, paper_dir, max_n_document_index_with_threshold, query_embeddings)
                else:
                    document_dir, document_chunk = document_chunk_strategy_cross_documents(
                        documents, paper_dir, max_n_document_index_with_threshold, query_embeddings)
                # 知识库中最相关内容，作为构建prompt的输入
                knowledge = list(document_chunk.values())
                if knowledge[0].__class__ == str:
                    knowledge = [knowledge]  # 保持数据结构的一致性
                print("参考文件路径为：", document_dir)
                knowledge_tmp = translate_knowledge(knowledge)
                print("The knowledge to LLM are : ", knowledge_tmp[:500])
                final_result = multi_agent_response(knowledge_tmp, query, top_k, temperature)
                # 根据后端需要，只保留document_dir中加后缀的文件名
                document_name = []
                if document_dir.__class__ == list:  # 字符串文档列表（跨文档）
                    for d_d in document_dir:
                        document_name.append(d_d.split('/')[-1])
                else:
                    document_name.append(document_dir.split('/')[-1])
                print({"reply":
                           {
                               "role": "assistant1",
                               "content": final_result,
                               "relavant": {
                                   "file-id": document_name,
                                   "text": document_chunk
                               }
                           }
                       })
            else:
                print("没有检索到相关知识库，以下直接基于大模型生成：")
                final_result = qwen_chat(query[0], temperature=temperature, top_k=top_k)
                print({"reply":
                           {
                               "role": "assistant2",
                               "content": final_result,
                               "relavant": {}
                           }
                       })
        # 如果query不是疑问句，则不需知识库进行回答，直接由基座LLM进行回答
        else:
            final_result = qwen_chat(query[0], temperature=temperature, top_k=top_k)
            print({"reply":
                       {
                           "role": "assistant3",
                           "content": final_result,
                           "relavant": {}
                       }
                   })
    except Exception as e:
        print("检索流程异常，直接基于大模型生成。异常信息：", e)
        final_result = qwen_chat(query[0], temperature=temperature, top_k=top_k)
        print({"reply":
                   {
                       "role": "assistant4",
                       "content": final_result,
                       "relavant": {}
                   }
               })


if __name__ == "__main__":
    main()
