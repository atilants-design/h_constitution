import streamlit as st
import json
import os
import time
import base64
import uuid
from datetime import datetime
import numpy as np
import google.generativeai as genai
from sentence_transformers import SentenceTransformer
import faiss

# ===========================================================
# [1. 설정 및 보안]
# ===========================================================
st.set_page_config(
    page_title="합동 총회 헌법 자문 AI", 
    page_icon="⚖️", 
    layout="wide"
)

try:
    ADMIN_USER = st.secrets["auth"]["admin_username"]
    ADMIN_PASS = st.secrets["auth"]["admin_password"]
    API_KEY = st.secrets["api"]["gemini_api_key"]
except:
    st.error("❌ 설정을 불러올 수 없습니다. .streamlit/secrets.toml 파일을 확인하세요.")
    st.stop()

if API_KEY:
    genai.configure(api_key=API_KEY)
    # 2.5 Flash 모델 사용 (속도와 지능 균형)
    model = genai.GenerativeModel('gemini-2.5-flash')

# ===========================================================
# [2. 핵심 기능: 검색 엔진 & 로직 강화]
# ===========================================================

@st.cache_resource
def init_search_engine():
    """헌법 데이터를 로드하고 벡터 검색 엔진을 구축합니다."""
    # 파일 경로 찾기
    possible_paths = ["hapdong_constitution.jsonl", "data/hapdong_constitution.jsonl"]
    data_path = None
    for p in possible_paths:
        if os.path.exists(p):
            data_path = p
            break
    
    if not data_path: return None, None, None

    documents = []
    with open(data_path, 'r', encoding='utf-8') as f:
        for line in f:
            if line.strip():
                try:
                    doc = json.loads(line)
                    # 제목 추출
                    struct = doc.get('structData', {})
                    title = f"{struct.get('source', '')} {struct.get('chapter', '')} {struct.get('article', '')} {struct.get('title', '')}"
                    
                    # 본문 추출 (Base64 디코딩 포함)
                    content_data = doc.get('content', {})
                    text_content = ""
                    if 'rawBytes' in content_data:
                        try:
                            decoded = base64.b64decode(content_data['rawBytes'])
                            text_content = decoded.decode('utf-8', errors='ignore')
                        except: pass
                    else:
                        text_content = content_data.get('text', '')

                    # [중요] 검색 정확도를 위해 제목과 본문을 명확히 구분하여 저장
                    full_entry = {
                        "title": title.strip(),
                        "content": text_content.strip(),
                        "full_text": f"[{title.strip()}]\n{text_content.strip()}"
                    }
                    documents.append(full_entry)
                except: continue

    if not documents: return None, None, None

    # 임베딩 모델 (한국어 특화 경량 모델)
    embedder = SentenceTransformer('jhgan/ko-sroberta-multitask')
    
    # 검색용 텍스트만 추출하여 벡터화
    search_texts = [d["full_text"] for d in documents]
    embeddings = embedder.encode(search_texts)
    
    # FAISS 인덱스
    dimension = embeddings.shape[1]
    index = faiss.IndexFlatL2(dimension)
    index.add(np.array(embeddings))

    return documents, embedder, index

def generate_search_queries(user_question):
    """
    [업그레이드] 사용자의 질문을 분석하여 
    다양한 각도의 검색어 3~4개를 생성합니다 (Multi-Query).
    """
    prompt = f"""
    당신은 교회법 법률 검색 전문가입니다.
    사용자의 질문에 답변하기 위해 찾아야 할 법적 근거가 무엇인지 파악하여,
    **검색 효과가 가장 좋은 3개의 검색어**를 JSON 리스트로 생성하세요.
    
    사용자 질문: "{user_question}"
    
    [검색어 생성 규칙]
    1. 질문의 핵심 법률 용어(예: 이중직, 권징, 위임목사 등)를 반드시 포함하십시오.
    2. 조항 번호가 있다면 "제OO조" 형식을 포함하십시오.
    3. 문서명(정치, 권징조례, 헌법적 규칙, 예배모범)을 유추하여 포함하십시오.
    4. 질문이 포괄적이라면 구체적인 키워드로 세분화하십시오.

    **출력 형식(JSON):**
    ["검색어1", "검색어2", "검색어3"]
    """
    try:
        response = model.generate_content(prompt)
        text = response.text.replace("```json", "").replace("```", "").strip()
        # 대괄호 안의 내용만 추출 (안전장치)
        import re
        match = re.search(r'\[.*\]', text, re.DOTALL)
        if match:
            return json.loads(match.group())
        return [user_question]
    except:
        return [user_question]

# ===========================================================
# [3. 대화 기록 관리]
# ===========================================================
HISTORY_FILE = "chat_history.json"

def load_history():
    if os.path.exists(HISTORY_FILE):
        try:
            with open(HISTORY_FILE, "r", encoding="utf-8") as f:
                return json.load(f)
        except: return {}
    return {}

def save_history(data):
    with open(HISTORY_FILE, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)

def create_chat():
    nid = str(uuid.uuid4())
    st.session_state.curr_id = nid
    st.session_state.messages = []
    if "db" not in st.session_state: st.session_state.db = load_history()
    st.session_state.db[nid] = {
        "title": "새 대화", "time": datetime.now().strftime("%m-%d %H:%M"), "msgs": []
    }

def delete_chat(cid):
    if cid in st.session_state.db:
        del st.session_state.db[cid]
        save_history(st.session_state.db)
        if st.session_state.curr_id == cid: create_chat()
        st.rerun()

# ===========================================================
# [4. 메인 UI 실행]
# ===========================================================

# 1. 로그인 처리
if "auth" not in st.session_state: st.session_state.auth = False
if not st.session_state.auth:
    c1, c2, c3 = st.columns([1,2,1])
    with c2:
        st.markdown("### 🔒 헌법 자문 AI 접속")
        with st.form("l"):
            u = st.text_input("ID"); p = st.text_input("PW", type="password")
            if st.form_submit_button("로그인", use_container_width=True):
                if u==ADMIN_USER and p==ADMIN_PASS:
                    st.session_state.auth = True; st.rerun()
                else: st.error("접속 실패")
    st.stop()

# 2. 초기화
docs, embedder, index = init_search_engine()
if not docs: st.error("데이터 파일 없음"); st.stop()

if "db" not in st.session_state: st.session_state.db = load_history()
if "curr_id" not in st.session_state: create_chat()

# 3. 사이드바 (대화 목록)
with st.sidebar:
    if st.button("➕ 새 대화", use_container_width=True): create_chat(); st.rerun()
    st.divider()
    chats = sorted(st.session_state.db.items(), key=lambda x: x[1].get('time', "00-00 00:00"), reverse=True)
    for cid, dat in chats:
        c1, c2 = st.columns([4,1])
        if c1.button(f"💬 {dat['title']}", key=f"b_{cid}", use_container_width=True):
            st.session_state.curr_id = cid; st.session_state.messages = dat['msgs']; st.rerun()
        if c2.button("🗑️", key=f"d_{cid}"): delete_chat(cid)

# 4. 메인 채팅창
st.title("📜 총회 헌법 자문 AI (Pro)")
st.caption(f"Session: {st.session_state.db[st.session_state.curr_id]['time']} | Engine: Multi-Query RAG")

# 메시지 출력
msgs = st.session_state.db[st.session_state.curr_id]["msgs"]
for m in msgs:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])
        if "ref" in m:
            with st.expander("🔍 법적 근거 보기"): st.text(m["ref"])

# 5. 질문 처리 (핵심 로직)
if q := st.chat_input("질문을 입력하세요"):
    st.chat_message("user").markdown(q)
    msgs.append({"role": "user", "content": q})
    
    # 제목 자동 설정 (첫 질문일 때)
    if len(msgs) == 1:
        st.session_state.db[st.session_state.curr_id]["title"] = q[:15] + "..."

    with st.chat_message("assistant"):
        ph = st.empty()
        
        # [Step 1] 검색어 확장 (Multi-Query)
        with st.spinner("법률적 쟁점을 분석하여 정밀 검색 중..."):
            search_queries = generate_search_queries(q)
            
            # [Step 2] 다중 검색 수행
            all_found_indices = []
            for query in search_queries:
                qv = embedder.encode([query])
                D, I = index.search(qv, 3) # 쿼리당 3개씩 검색
                all_found_indices.extend(I[0])
            
            # 중복 제거 (순서 유지)
            seen = set()
            unique_indices = [x for x in all_found_indices if not (x in seen or seen.add(x))]
            
            # 상위 5~7개 문서만 최종 선택
            final_docs = [docs[i] for i in unique_indices[:7]]
            
            # 근거 텍스트 조합
            context_text = ""
            ref_log = f"검색 키워드: {search_queries}\n\n[검색된 조항]\n"
            for i, d in enumerate(final_docs):
                context_text += f"{d['full_text']}\n\n"
                ref_log += f"{i+1}. {d['title']}\n"

        # [Step 3] 답변 생성 (엄격한 페르소나 적용)
        sys_prompt = f"""
        당신은 대한예수교장로회(합동) 총회 헌법 법률 자문위원입니다.
        반드시 아래 제공된 [검색된 법령 데이터]만을 근거로 답변해야 합니다.
        자료에 없는 내용은 "규정에 명시된 내용이 없습니다"라고 답하십시오. 추측하지 마십시오.

        [검색된 법령 데이터]
        {context_text}

        [사용자 질문]
        {q}

        [답변 작성 지침]
        1. **법적 근거 우선**: 답변의 서두에 질문과 관련된 '문서명', '몇 장', '몇 조'를 명시하고 조문 내용을 그대로 인용하십시오.
        2. **법리적 해석**: 인용된 조문이 질문자의 상황에 어떻게 적용되는지 논리적으로 설명하십시오.
        3. **명확한 결론**: 가능하다/불가능하다/절차가 필요하다 등으로 결론을 내리십시오.
        4. 법적 위계: 총회헌법(정치) > 헌법적 규칙 > 권징조례 > 예배모범 순서로 우선순위를 두십시오.
        """

        try:
            full_res = ""
            resp = model.generate_content(sys_prompt, stream=True)
            for chunk in resp:
                full_res += chunk.text
                ph.markdown(full_res + "▌")
            ph.markdown(full_res)
            
            # 결과 저장
            msgs.append({"role": "assistant", "content": full_res, "ref": ref_log})
            st.session_state.db[st.session_state.curr_id]["msgs"] = msgs
            save_history(st.session_state.db)
            
        except Exception as e:
            st.error(f"오류 발생: {e}")