import os
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

import streamlit as st
import requests
import base64
import io
from dotenv import load_dotenv
from pypdf import PdfReader
from docx import Document
from openai import OpenAI

# ===== LangChain 相关导入 =====
from langchain.agents import create_agent
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter


load_dotenv()

st.set_page_config(page_title="全能 AI 助手", page_icon="🍑")
st.title("🍑 peach全能助手 (视觉 + RAG + Agent)")

# ===== 1. 缓存与初始化 =====
@st.cache_resource
def init_models():
    embeddings = HuggingFaceEmbeddings(model_name="BAAI/bge-small-zh-v1.5")

    llm = ChatOpenAI(
        model="deepseek-chat",
        api_key=os.getenv("DEEPSEEK_API_KEY"),
        base_url="https://api.deepseek.com",
        streaming=True  # 流式输出
    )

    # 视觉模型 (智谱)
    vision_client = OpenAI(
        api_key=os.getenv("ZHIPU_API_KEY"),
        base_url="https://open.bigmodel.cn/api/paas/v4/"
    )
    return embeddings, llm, vision_client

embeddings, llm, vision_client = init_models()

# ===== 2. 视觉解析函数 =====
def extract_text_from_image(image_bytes, mime_type="image/png"):
    """调用智谱视觉模型，提取图片中的文字"""
    try:
        base64_image = base64.b64encode(image_bytes).decode('utf-8')
        response = vision_client.chat.completions.create(
            model="glm-4v",
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "请提取这张图片里的所有文字信息。保留原有的段落结构，不要添加任何额外的解释。"},
                        {"type": "image_url", "image_url": {"url": f"data:{mime_type};base64,{base64_image}"}}
                    ]
                }
            ]
        )
        return response.choices[0].message.content
    except Exception as e:
        return f"视觉识别失败：{e}"

def clean_pdf_text(text):
    import re
    text = re.sub(r'(?<!\n)\n(?!\n)', '', text)
    text = re.sub(r'\n{3,}', '\n\n', text)
    return text

# ===== 3. 文件解析核心逻辑 =====
def parse_file(uploaded_file, file_type):
    text = ""
    # 文本
    if file_type == "txt":
        text = uploaded_file.getvalue().decode("utf-8")
    # PDF（先尝试提取文字，如果是空的，当成图片走视觉模型）
    elif file_type == "pdf":
        reader = PdfReader(io.BytesIO(uploaded_file.getvalue()))
        for page in reader.pages:
            page_text = page.extract_text()
            if page_text:
                text += page_text + "\n"
        text = clean_pdf_text(text)
        
        if not text.strip():
            st.info("检测到可能是扫描件 PDF，请将该 PDF 截图后上传图片格式")
  
    # Word
    elif file_type == "docx":
        doc = Document(io.BytesIO(uploaded_file.getvalue()))
        for para in doc.paragraphs:
            if para.text.strip():
                text += para.text + "\n"
    # 图片
    elif file_type in ["png", "jpg", "jpeg"]:
        mime = "image/jpeg" if file_type in ["jpg", "jpeg"] else "image/png"
        text = extract_text_from_image(uploaded_file.getvalue(), mime)
        
    return text

# ===== 4. 本地工具 =====
@tool
def calculate(expression: str) -> str:
    """用于计算复杂的数学算式"""
    try: return str(eval(expression))
    except Exception as e: return f"计算出错：{e}"

@tool
def get_weather(city: str) -> str:
    """用于查询城市天气"""
    weather_data = {"北京": ("晴", "25"), "南昌": ("大雨", "15")}
    if city in weather_data: return f"{city}今天{weather_data[city][0]}，{weather_data[city][1]}度"
    return f"未获取到{city}天气情况"

@tool
def search_knowledge_base(query: str) -> str:
    """当你需要回答关于用户上传的文档中的具体信息时，调用此工具搜索本地知识库"""
    try:
        # 动态连接我们建的库
        vectorstore = Chroma(persist_directory="./chroma_db", embedding_function=embeddings)
        results = vectorstore.similarity_search(query, k=4)
        return "\n\n".join([doc.page_content for doc in results])
    except Exception as e:
        return f"检索本地知识库失败：{e}"

@tool
def search_web(query: str) -> str:
    """当你需要查询实时信息（如今天天气、最新新闻、金价等）时，调用此工具联网搜索"""
    web_content  = ""
    api_key = os.getenv("BOCHA_API_KEY")
    url = "https://api.bochaai.com/v1/web-search"
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    payload = {"query": query, "summary": True, "count": 3}
    
    response = requests.post(url, headers=headers, json=payload)
    
    if response.status_code == 200:
        data = response.json()
        if "data" in data and "webPages" in data["data"]:
            results = data["data"]["webPages"]["value"]
            for i, res in enumerate(results):
                doc = f"""\n--- 结果 {i+1} ---
                标题: {res.get("name")}
                摘要: {res.get("snippet")}
                链接: {res.get("url")}"""
                web_content += doc
    else:
        return f"""请求失败，状态码：{response.status_code}"""
    return web_content

tools = [calculate, get_weather, search_knowledge_base, search_web]

# 第一步：初始化会话状态

# ===== 7. 状态与渲染 =====
# if "messages" not in st.session_state: st.session_state.messages = []
if "chat_sessions" not in st.session_state:
    st.session_state.chat_sessions = {"新对话": []}
    
if "current_session" not in st.session_state:
    st.session_state.current_session = "新对话"

# ===== 6. 侧边栏 =====
with st.sidebar:
    st.header("📄 上传你的文档")
    uploaded_file = st.file_uploader("选择一个文件", type=["txt", "pdf", "docx", "png", "jpg", "jpeg"])
    
    if uploaded_file is not None:
        file_extension = uploaded_file.name.split(".")[-1].lower()
        if st.button("开始学习这份文档"):
            with st.spinner(f"正在解析 {uploaded_file.name} 并入库..."):
                try:
                    text = parse_file(uploaded_file, file_extension)
                    
                    if not text.strip():
                        st.error("解析结果为空！")
                        st.stop()
                    
                    # 使用 LangChain 的切分器
                    text_splitter = RecursiveCharacterTextSplitter(chunk_size=250, chunk_overlap=30, separators=["\n\n", "\n", "。", "，", " ", ""])
                    chunks = text_splitter.create_documents([text], metadatas=[{"source": uploaded_file.name}])

                    Chroma.from_documents(
                        documents=chunks,
                        embedding=embeddings,
                        persist_directory="./chroma_db"
                    )

                    st.success(f"✅ 《{uploaded_file.name}》已入库，共 {len(chunks)} 块。")
                    st.rerun()
                except Exception as e:
                    st.error(f"解析失败：{e}")
    
    
    st.divider()

    # 第二步：在侧边栏添加多会话管理

    st.subheader("💬 历史对话")

    # 新建对话按钮
    if st.button("➕ 新建对话"):
        new_session_name = f"新对话 {len(st.session_state.chat_sessions) + 1}"
        st.session_state.chat_sessions[new_session_name] = []
        st.session_state.current_session = new_session_name
        st.rerun()

    # 遍历所有的会话，列出可点击的按钮
    for session_name in list(st.session_state.chat_sessions.keys()):
        col1, col2 = st.columns([4, 1])
        with col1:
            # 如果点击了某个对话，切换当前会话
            if st.button(f"📝 {session_name}", key=f"btn_{session_name}"):
                st.session_state.current_session = session_name
                st.rerun()
        with col2:
            # if st.button("🗑️", key=f"del_session_{session_name}"):
            #     # 删除这个会话
            #     del st.session_state.chat_sessions[session_name]

            #     # 如果删除的是当前会话，需要切换
            #     if st.session_state.current_session == session_name:
            #         # 如果删除完还有别的会话，切换到第一个
            #         if st.session_state.chat_sessions:
            #             st.session_state.current_session = list(st.session_state.chat_sessions.keys())[0]
            #         else:
            #             st.session_state.chat_sessions["新对话"] = []
            #             st.session_state.current_session = "新对话"
            #     st.rerun()
            def delete_session(session_name):
                if session_name in st.session_state.chat_sessions:
                    del st.session_state.chat_sessions[session_name]
                if st.session_state.current_session == session_name:
                    st.session_state.current_session = list(st.session_state.chat_sessions.keys())[0] if st.session_state.chat_sessions else "新对话"
                    if not st.session_state.chat_sessions:
                        st.session_state.chat_sessions["新对话"] = []

            st.button("🗑️", key=f"del_{session_name}", on_click=delete_session, args=(session_name,))
                
    
    # 显示知识库
    st.subheader("📚 当前知识库")
    try:
        # 1.连接 LangChain 的 Chroma
        vectorstore = Chroma(
            persist_directory="./chroma_db",
            embedding_function=embeddings
        )
        # 2. 获取所有数据
        all_data = vectorstore.get()

        # 从 metadatas 中提取所有不重复的 source
        sources = set()
        for meta in all_data["metadatas"]:
            if meta and "source" in meta:
                sources.add(meta["source"])
        
        if sources:
            for src in sorted(sources):
                col1, col2 = st.columns([4, 1])
                with col1:
                    st.write(f"📄 {src}")
                with col2:
                    # if st.button("❌", key=f"del_doc_{src}"):
                    #     # 删除该文件对应的所有向量
                    #     vectorstore.delete(where={"source": src})
                    #     st.toast(f"已删除【{src}】")
                    #     st.rerun()
                    def delete_doc(src):
                        vectorstore.delete(where={"source": src})
                        st.toast(f"已删除【{src}】")

                    st.button("❌", key=f"del_doc_{src}", on_click=delete_doc, args=(src,))
        else:
            st.write("暂无文档")
    except:
        st.write("暂无文档")

# 第三步：渲染历史对话

# 获取当前选中的对话列表
current_messages = st.session_state.chat_sessions[st.session_state.current_session]

# # 渲染历史
# for msg in st.session_state.messages:
for msg in current_messages:
    if msg["role"] in ["user", "assistant"] and msg.get("content"):
        with st.chat_message(msg["role"]):
            st.write(msg["content"])

# 第四步：修改 Agent 聊天逻辑

# ===== 8. Agent 聊天逻辑 =====
if prompt := st.chat_input("问我任何问题..."):
    # st.session_state.messages.append({"role": "user", "content": prompt})
    current_messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"): 
            st.write(prompt)

    with st.chat_message("assistant"):
        placeholder = st.empty()

        # 构造发给 Agent 的 messages 列表
        agent_messages = [("system", "你是一个全能助手，可以根据需要调用工具。如果不知道的，请如实说不知道。")]
        # for msg in st.session_state.messages:
        for msg in current_messages:
            if msg.get("content"):  # 只有内容不为空，才发给大模型
                agent_messages.append((msg["role"], msg["content"]))
        
        # 创建 Agent
        agent = create_agent(model=llm, tools=tools)

        try:
            full_text = ""
            # 直接使用同步的 stream 方法
            for chunk in agent.stream({"messages": agent_messages}):
                # 新版结构：{'model': {'messages': [AIMessage(...)]}}
                if "model" in chunk and "messages" in chunk["model"]:
                    for message in chunk["model"]["messages"]:
                        if hasattr(message, "content") and message.content:
                            if not getattr(message, "tool_calls", None):
                                content = message.content
                                # 防止重复拼接
                                if content not in full_text:
                                    full_text += content
                                    placeholder.markdown(full_text + "▌")
            
            placeholder.markdown(full_text)
            current_messages.append({"role": "assistant", "content": full_text})
            
            # 自动重命名（和你原来的逻辑保持一致）
            if st.session_state.current_session.startswith("新对话") and len(current_messages) == 2:
                new_name = prompt[:15] + "..." if len(prompt) > 15 else prompt
                st.session_state.chat_sessions[new_name] = st.session_state.chat_sessions.pop(st.session_state.current_session)
                st.session_state.current_session = new_name
                st.rerun()
                
        except Exception as e:
            st.error(f"出错了：{e}")