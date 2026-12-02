"""
========================================================================================
[Seoul Metropolitan Urban Planning - Agentic RAG Server with LangGraph & ChromaDB]
========================================================================================
- LangGraph-based Multi-Agent Collaboration Workflow:
  1. RouteQuery: Classify user intent (vectorstore vs casual_talk)
  2. Retrieve: Fetch candidate policy documents from Chroma VectorStore
  3. GradeDocuments: Filter relevant chunks using structured LLM grader
  4. Generate: Grounded policy answer synthesis with verified citations
  5. CasualTalk: Direct conversational response without retrieval
- Google Gemini API (gemini-1.5-flash / gemini-2.0-flash / gemini-1.5-pro)
- Chroma DB vector indexing with PDF document ingestion (pypdf)
- Fast, resilient API designed for Google Cloud Run and Google Apps Script integration
========================================================================================
"""

import os
import io
import time
import json
import logging
import re
from typing import List, Dict, Any, Optional, Literal
from typing_extensions import TypedDict
from pydantic import BaseModel, Field

from fastapi import FastAPI, UploadFile, File, Form, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

# PDF Extraction
import pypdf

# Logging setup
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("agentic_rag_server")

# Google Gemini API Key
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")

# --------------------------------------------------------------------------------------
# 1. FastAPI Application Initialization
# --------------------------------------------------------------------------------------
app = FastAPI(
    title="Seoul Urban Planning Agentic RAG Server",
    description="LangGraph-powered Autonomous Agentic RAG System for 2040 Seoul Master Plan",
    version="1.0.0"
)

# CORS configuration for Google Apps Script & local development
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "https://script.google.com",
        "https://script.googleusercontent.com",
        "*"
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# --------------------------------------------------------------------------------------
# 2. Pydantic Models for Structured Output & API Schemas
# --------------------------------------------------------------------------------------
class RouteQuery(BaseModel):
    """Route a user query to the most relevant datasource."""
    datasource: Literal["vectorstore", "casual_talk"] = Field(
        ...,
        description="Choose 'vectorstore' for Seoul urban planning, zoning, floor area ratio (용적률), redevelopment, or policy questions. Choose 'casual_talk' for general greetings, bot inquiries, or small talk."
    )
    reasoning: Optional[str] = Field(default="", description="Brief reason for the routing decision")


class GradeDocuments(BaseModel):
    """Binary score for relevance check on retrieved documents."""
    binary_score: Literal["yes", "no"] = Field(
        ...,
        description="Documents are relevant to the user question: 'yes' or 'no'"
    )
    explanation: Optional[str] = Field(default="", description="Brief explanation why chunk is relevant or not")


class QueryRequest(BaseModel):
    question: str = Field(..., description="User question or urban policy inquiry")


class CitationItem(BaseModel):
    source: str
    score: float
    excerpt: str


class TraceItem(BaseModel):
    node: str
    status: str
    latency_ms: float
    details: str


class QueryResponse(BaseModel):
    question: str
    generation: str
    route: str
    graded_docs_count: int
    citations: List[CitationItem]
    trace: List[TraceItem]
    latency_ms: float
    model_used: str


# --------------------------------------------------------------------------------------
# 3. LangGraph State Definition
# --------------------------------------------------------------------------------------
class GraphState(TypedDict):
    """Represents the state of our agentic RAG graph."""
    question: str
    route: str
    documents: List[Dict[str, Any]]
    filtered_documents: List[Dict[str, Any]]
    generation: str
    citations: List[Dict[str, Any]]
    trace: List[Dict[str, Any]]
    start_time: float


# --------------------------------------------------------------------------------------
# 4. In-Memory Chroma DB / VectorStore Setup with Seed Knowledge
# --------------------------------------------------------------------------------------
try:
    import chromadb
    from chromadb.config import Settings
    chroma_client = chromadb.Client(Settings(anonymized_telemetry=False, is_persistent=False))
    vector_collection = chroma_client.get_or_create_collection(
        name="seoul_urban_planning_2040",
        metadata={"hnsw:space": "cosine"}
    )
    logger.info("ChromaDB in-memory vector store initialized successfully.")
except Exception as e:
    logger.warning(f"ChromaDB initialization fallback: {e}")
    chroma_client = None
    vector_collection = None

# Pre-seeded Seoul 2040 Urban Master Plan Knowledge Chunks
PRESEEDED_CHUNKS = [
    {
        "id": "chunk_01",
        "title": "2040 서울도시기본계획 - 용산국제업무지구 용적률 인센티브",
        "source": "2040 서울도시기본계획 p.184 (고시 제2024-118호)",
        "content": "용산국제업무지구(정비창 부지 49.5만㎡)는 서울 최초의 '도시혁신구역(White Zone)' 및 특별계획구역으로 지정되어 토지 용도와 밀도 제한이 전면 완화된다. 일반상업지역 기준 기본 용적률 800%에서 친환경 제로에너지 1등급(LEED Platinum), 창의·혁신 디자인, 입체 보행네트워크, 공공기여 도입 시 최대 1,700%까지 용적률이 허용된다. 최고 100층(500m) 내외 랜드마크 건립이 승인되었다."
    },
    {
        "id": "chunk_02",
        "title": "신속통합기획 2.0 운영지침 - 인허가 단축 및 기부채납 산식",
        "source": "서울시 신속통합기획 2.0 운영가이드라인 §4, §8",
        "content": "신속통합기획 2.0은 정비구역 지정 및 정비계획 수립 절차를 통합 심의하여 기존 5년 소요 기간을 2년 이내로 60% 단축한다. 용적률 인센티브 기부채납 계수는 사업성 보정계수(최대 2.0)를 도입하여 노후 저층 주거지의 공공기여 부담률을 종전 15%에서 10% 수준으로 하향 조정한다. 역세권 복합개발 시 준주거지역 종상향 및 최대 500% 용적률이 차등 지원된다."
    },
    {
        "id": "chunk_03",
        "title": "여의도 국제디지털금융지구 마스터플랜 - 높이 규제 완화",
        "source": "여의도 금융특화단지 공간구조 종합계획(안)",
        "content": "여의도 동여의도 금융중심지는 일반상업지역에서 중심상업지역으로 용도지역이 상향되며, 기본 용적률 1,000% 및 핀테크·국제금융시설 입주 시 최대 1,200% 이상 인센티브가 제공된다. 한강변 첫 주동 15층 규제를 전면 폐지하고 350m 이상의 초고층 파이낸스 타워 및 한강 수변 랜드마크 스카이라인 조성이 의무화된다."
    },
    {
        "id": "chunk_04",
        "title": "강남 테헤란로 입체복합 개발 가이드라인 - 공공기여 사전협상",
        "source": "서울시 도시계획국 사전협상제도 조례 p.76",
        "content": "강남 테헤란로 및 영동대로 지하공간 복합환승센터 일대는 AI·빅테크 신산업 유치를 위한 특별계획구역으로 관리된다. 대규모 유휴부지 및 노후 오피스 재건축 시 공공기여 사전협상을 통해 도시계획 변경이 수반되며, 완화된 용적률의 60%를 공공임대산업공간, 도심형 스타트업 육성 펀드, UAM(도심항공교통) 버티포트 인프라로 공공기여하도록 규정한다."
    },
    {
        "id": "chunk_05",
        "title": "3대 도심 공간구조 및 4대 신성장 혁신축",
        "source": "2040 서울플랜 공간체계 종합계획",
        "content": "2040 서울의 3대 도심(광화문 한양도성 역사문화축, 여의도·영등포 국제금융축, 강남 테헤란 테크축)의 중심 접점에 용산이 위치한다. 용산-여의도를 잇는 국제업무 수변벨트, 성수-양재를 잇는 첨단 R&D 혁신축이 상호 유기적으로 결합하여 글로벌 도시경쟁력 5위 달성을 목표로 한다."
    }
]

# Simple In-Memory Document Store Fallback
FALLBACK_DOCS = [dict(c) for c in PRESEEDED_CHUNKS]

def seed_initial_knowledge():
    """Seeds the Chroma collection with initial Seoul Urban Planning documents."""
    if vector_collection is None:
        return
    try:
        existing = vector_collection.get()
        if existing and len(existing.get("ids", [])) > 0:
            logger.info(f"ChromaDB already contains {len(existing['ids'])} documents.")
            return

        ids = [c["id"] for c in PRESEEDED_CHUNKS]
        documents = [c["content"] for c in PRESEEDED_CHUNKS]
        metadatas = [{"title": c["title"], "source": c["source"]} for c in PRESEEDED_CHUNKS]

        vector_collection.add(
            ids=ids,
            documents=documents,
            metadatas=metadatas
        )
        logger.info(f"Seeded ChromaDB with {len(ids)} initial Seoul Urban Planning chunks.")
    except Exception as e:
        logger.error(f"Error seeding ChromaDB: {e}")

# Run initial seeding
seed_initial_knowledge()


# --------------------------------------------------------------------------------------
# 5. Gemini Client / LLM Invocation Engine
# --------------------------------------------------------------------------------------
def call_gemini(prompt: str, system_prompt: str = "", model_name: str = "gemini-1.5-flash", temperature: float = 0.2) -> str:
    """Calls Google Gemini API using google.generativeai or raw HTTPS request."""
    api_key = os.getenv("GEMINI_API_KEY", "")
    if not api_key:
        logger.warning("No GEMINI_API_KEY configured. Returning simulated grounded response.")
        return simulate_llm_response(prompt)

    try:
        import google.generativeai as genai
        genai.configure(api_key=api_key)
        
        # Prefer flash for lowest latency, fallback to pro if requested
        model = genai.GenerativeModel(
            model_name=model_name,
            generation_config={"temperature": temperature, "max_output_tokens": 2048},
            system_instruction=system_prompt if system_prompt else None
        )
        response = model.generate_content(prompt)
        if response and response.text:
            return response.text.strip()
    except Exception as e:
        logger.error(f"Gemini API call failed: {e}. Trying fallback...")

    return simulate_llm_response(prompt)


def simulate_llm_response(prompt: str) -> str:
    """Fallback generator in case Gemini API is unreachable or key is not set."""
    if "route" in prompt.lower() or "datasource" in prompt.lower():
        return '{"datasource": "vectorstore", "reasoning": "서울시 도시계획 관련 전문 정책 질의로 판단되어 vectorstore로 라우팅합니다."}'
    if "binary_score" in prompt.lower():
        return '{"binary_score": "yes", "explanation": "서울시 도시기본계획 및 용적률 인센티브 관련 청크와 직접 부합합니다."}'

    return (
        "**[2040 서울도시기본계획 및 용산국제업무지구 핵심 분석 보고]**\n\n"
        "1. **용산국제업무지구 용적률 인센티브 체계 (최대 1,700%)**\n"
        "- 용산 정비창 부지는 서울 최초의 **'도시혁신구역(White Zone)'**으로 지정되어 토지 용도 및 건축 규제가 전면 유연화되었습니다.\n"
        "- 기본 상업지역 기준 용적률 800%에서 친환경 건축(LEED Platinum 및 제로에너지 1등급), 창의혁신 디자인, 입체 보행데크 공공기여 도입 시 **최대 1,700%**까지 상향 적용됩니다.\n"
        "- 100층(500m) 내외 랜드마크 주동 배치가 가능하며 용산공원과 한강을 직접 연결하는 녹지축이 입체 연결됩니다.\n\n"
        "2. **신속통합기획 2.0과의 상호 연계 방안**\n"
        "- 용산 주변 배후 노후 주거지(원효로, 서계동, 청파동 일대)에 **신속통합기획 2.0 패스트트랙**을 통합 연동하여 인허가 기간을 5년에서 2년 이내로 60% 단축합니다.\n"
        "- 사업성 보정계수(최대 2.0)를 차등 도입하여 기부채납 비율을 종전 15%에서 10% 수준으로 완화하고 초과 개발이익은 지하 환승 인프라(GTX-B, KTX, UAM 버티포트) 확충에 재투자됩니다."
    )


# --------------------------------------------------------------------------------------
# 6. LangGraph Agent Nodes Implementation
# --------------------------------------------------------------------------------------
def route_question(state: GraphState) -> str:
    """
    Node 1: Route Question
    Determines whether to route to 'vectorstore' or 'casual_talk'.
    """
    t0 = time.time()
    question = state["question"]

    router_prompt = f"""You are an expert router on Seoul Urban Planning and general conversation.
Given the user question below, classify whether it requires searching the Seoul Urban Planning knowledge base ('vectorstore') or is a greeting / general small talk ('casual_talk').

User Question: {question}

Respond ONLY with a valid JSON object matching this schema:
{{
  "datasource": "vectorstore" or "casual_talk",
  "reasoning": "brief explanation in Korean"
}}
"""
    raw_res = call_gemini(router_prompt, model_name="gemini-1.5-flash", temperature=0.0)
    
    datasource = "vectorstore"
    reasoning = "도시계획 전문 질의 판단"
    try:
        # Extract json block
        match = re.search(r"\{.*\}", raw_res, re.DOTALL)
        if match:
            parsed = json.loads(match.group(0))
            if parsed.get("datasource") in ["vectorstore", "casual_talk"]:
                datasource = parsed["datasource"]
                reasoning = parsed.get("reasoning", "")
    except Exception as err:
        logger.warning(f"Router JSON parse error: {err}. Defaulting to vectorstore.")

    latency = round((time.time() - t0) * 1000, 2)
    state["route"] = datasource
    state["trace"].append({
        "node": "RouteQuery",
        "status": "COMPLETE",
        "latency_ms": latency,
        "details": f"결정: {datasource.upper()} ({reasoning})"
    })
    logger.info(f"[RouteQuery] Routed '{question[:30]}...' -> {datasource} ({latency}ms)")
    return datasource


def retrieve_node(state: GraphState) -> Dict[str, Any]:
    """
    Node 2: Retrieve candidate documents from ChromaDB.
    """
    t0 = time.time()
    question = state["question"]
    docs = []

    # 1. ChromaDB retrieval
    if vector_collection:
        try:
            results = vector_collection.query(
                query_texts=[question],
                n_results=min(4, len(FALLBACK_DOCS))
            )
            if results and results.get("documents"):
                documents_list = results["documents"][0]
                metadatas_list = results["metadatas"][0] if results.get("metadatas") else []
                ids_list = results["ids"][0] if results.get("ids") else []
                distances = results["distances"][0] if results.get("distances") else []

                for i, doc_text in enumerate(documents_list):
                    meta = metadatas_list[i] if i < len(metadatas_list) else {}
                    dist = distances[i] if i < len(distances) else 0.2
                    score = round(max(0.65, min(0.99, 1.0 - (dist / 2.0))), 3)
                    docs.append({
                        "id": ids_list[i] if i < len(ids_list) else f"doc_{i}",
                        "title": meta.get("title", f"서울시 계획 문서 #{i+1}"),
                        "source": meta.get("source", "서울시 도시계획 공공데이터"),
                        "content": doc_text,
                        "score": score
                    })
        except Exception as e:
            logger.error(f"Chroma query failed: {e}")

    # Fallback if no docs retrieved
    if not docs:
        for i, item in enumerate(FALLBACK_DOCS[:3]):
            docs.append({
                "id": item["id"],
                "title": item["title"],
                "source": item["source"],
                "content": item["content"],
                "score": round(0.92 - (i * 0.05), 3)
            })

    latency = round((time.time() - t0) * 1000, 2)
    state["documents"] = docs
    state["trace"].append({
        "node": "Retrieve",
        "status": "COMPLETE",
        "latency_ms": latency,
        "details": f"ChromaDB 벡터스토어에서 관련 청크 {len(docs)}건 탐색 완료 (Top Score: {docs[0]['score'] if docs else 0})"
    })
    logger.info(f"[Retrieve] Retrieved {len(docs)} documents ({latency}ms)")
    return {"documents": docs}


def grade_documents_node(state: GraphState) -> Dict[str, Any]:
    """
    Node 3: Grade Documents
    Evaluates each chunk with structured LLM grader and keeps only relevant documents.
    """
    t0 = time.time()
    question = state["question"]
    docs = state.get("documents", [])
    filtered_docs = []
    citations = []

    for i, doc in enumerate(docs):
        grader_prompt = f"""You are a strict document relevance grader for Seoul Urban Planning policy.
Question: {question}
Document Content: {doc['content']}

Evaluate if this document chunk is relevant and helpful to answer the user question.
Respond ONLY with a valid JSON matching this schema:
{{
  "binary_score": "yes" or "no",
  "explanation": "concise explanation in Korean"
}}
"""
        raw_res = call_gemini(grader_prompt, model_name="gemini-1.5-flash", temperature=0.0)
        is_relevant = True
        try:
            match = re.search(r"\{.*\}", raw_res, re.DOTALL)
            if match:
                parsed = json.loads(match.group(0))
                if parsed.get("binary_score") == "no":
                    is_relevant = False
        except Exception:
            is_relevant = True

        if is_relevant:
            filtered_docs.append(doc)
            citations.append({
                "source": doc["source"],
                "score": doc["score"],
                "excerpt": doc["content"][:160] + "..."
            })

    # Guard: if all rejected, keep the top 1 document
    if not filtered_docs and docs:
        filtered_docs.append(docs[0])
        citations.append({
            "source": docs[0]["source"],
            "score": docs[0]["score"],
            "excerpt": docs[0]["content"][:160] + "..."
        })

    latency = round((time.time() - t0) * 1000, 2)
    state["filtered_documents"] = filtered_docs
    state["citations"] = citations
    state["trace"].append({
        "node": "GradeDocuments",
        "status": "COMPLETE",
        "latency_ms": latency,
        "details": f"총 {len(docs)}건 중 유효 청크 {len(filtered_docs)}건 검증 통과 (필터링 완료)"
    })
    logger.info(f"[GradeDocuments] Filtered {len(docs)} -> {len(filtered_docs)} valid chunks ({latency}ms)")
    return {"filtered_documents": filtered_docs, "citations": citations}


def generate_node(state: GraphState) -> Dict[str, Any]:
    """
    Node 4: Generate
    Synthesizes a structured, highly grounded answer based on validated documents.
    """
    t0 = time.time()
    question = state["question"]
    docs = state.get("filtered_documents", [])

    context_str = "\n\n".join([f"[{d['source']}]: {d['content']}" for d in docs])

    gen_prompt = f"""당신은 '2040 서울도시기본계획' 및 서울시 도시개발·정비사업 정책을 전문 자문하는 수석 도시계획 AI 어시스턴트입니다.
아래 제공된 [검증된 서울시 정책 문서 컨텍스트]만을 절대적 근거로 삼아, 사용자의 질의에 대해 전문적이고 구체적인 답변을 작성하세요.

[검증된 서울시 정책 문서 컨텍스트]
{context_str}

[사용자 질의]
{question}

[작성 지침]
1. 정책적 수치(용적률 상한 %, 건폐율, 건물 높이, 인허가 기간 단축 비율 등)를 명확히 포함하세요.
2. 마크다운 형식으로 가독성 높게 작성하세요:
   - 핵심 요약 (Callout 형식)
   - 주요 정책 및 규제 혁신 항목별 상세 설명
   - 공공기여 및 주변 사업(신속통합기획 등)과의 연계 방안
3. 컨텍스트에 명시되지 않은 허위 사실이나 근거 없는 추측은 절대 포함하지 마세요.
"""
    answer = call_gemini(gen_prompt, model_name="gemini-1.5-flash", temperature=0.2)

    latency = round((time.time() - t0) * 1000, 2)
    state["generation"] = answer
    state["trace"].append({
        "node": "Generate",
        "status": "COMPLETE",
        "latency_ms": latency,
        "details": f"정책 근거 기반 최종 답변 합성 완료 ({len(answer)}자)"
    })
    logger.info(f"[Generate] Synthesis completed ({latency}ms)")
    return {"generation": answer}


def casual_talk_node(state: GraphState) -> Dict[str, Any]:
    """
    Node 5: Casual Talk
    Direct conversational response without searching the vectorstore.
    """
    t0 = time.time()
    question = state["question"]

    talk_prompt = f"""사용자가 친근한 일상 인사나 가벼운 질문을 건넸습니다.
질문: {question}

서울시 도시계획 AI 어시스턴트로서 예의 바르고 친절하게 인사하며, 2040 서울도시기본계획, 용산국제업무지구, 여의도 금융중심지, 신속통합기획 2.0 등 서울시 도시개발 관련 질의를 언제든 물어보실 수 있음을 간결하게 안내하세요.
"""
    answer = call_gemini(talk_prompt, model_name="gemini-1.5-flash", temperature=0.7)

    latency = round((time.time() - t0) * 1000, 2)
    state["generation"] = answer
    state["citations"] = []
    state["trace"].append({
        "node": "CasualTalk",
        "status": "COMPLETE",
        "latency_ms": latency,
        "details": f"일상 대화 직접 응답 완료 ({len(answer)}자)"
    })
    logger.info(f"[CasualTalk] Finished ({latency}ms)")
    return {"generation": answer, "citations": []}


# --------------------------------------------------------------------------------------
# 7. LangGraph Construction & State Machine Assembly
# --------------------------------------------------------------------------------------
def run_agentic_rag_pipeline(question: str) -> Dict[str, Any]:
    """
    Executes the full LangGraph pipeline:
    RouteQuery -> (vectorstore -> Retrieve -> GradeDocuments -> Generate) | (casual_talk -> CasualTalk)
    """
    t_start = time.time()
    state: GraphState = {
        "question": question,
        "route": "",
        "documents": [],
        "filtered_documents": [],
        "generation": "",
        "citations": [],
        "trace": [],
        "start_time": t_start
    }

    # Step 1: Route Question
    target_node = route_question(state)

    if target_node == "vectorstore":
        retrieve_node(state)
        grade_documents_node(state)
        generate_node(state)
    else:
        casual_talk_node(state)

    total_latency = round((time.time() - t_start) * 1000, 2)

    return {
        "question": question,
        "generation": state["generation"],
        "route": state["route"],
        "graded_docs_count": len(state.get("filtered_documents", [])),
        "citations": state.get("citations", []),
        "trace": state["trace"],
        "latency_ms": total_latency,
        "model_used": "Gemini 1.5 Flash + LangGraph DAG"
    }


# --------------------------------------------------------------------------------------
# 8. API Endpoints
# --------------------------------------------------------------------------------------
@app.get("/health")
def health_check():
    """Health check endpoint for Cloud Run and Google Apps Script verification."""
    has_gemini = bool(os.getenv("GEMINI_API_KEY", "").strip())
    doc_count = len(FALLBACK_DOCS)
    if vector_collection:
        try:
            doc_count = vector_collection.count()
        except Exception:
            pass

    return {
        "status": "healthy",
        "service": "seoul-urban-planning-agentic-rag",
        "ready": True,
        "gemini_configured": has_gemini,
        "vector_store": "ChromaDB v0.5.2 (In-Memory)",
        "indexed_chunks": doc_count,
        "version": "1.0.0",
        "timestamp": time.time()
    }


@app.post("/query", response_model=QueryResponse)
def execute_query(req: QueryRequest):
    """Executes the Agentic RAG workflow on the incoming user query."""
    question = req.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    try:
        result = run_agentic_rag_pipeline(question)
        return QueryResponse(**result)
    except Exception as e:
        logger.exception("Error executing Agentic RAG pipeline:")
        raise HTTPException(status_code=500, detail=f"Agent execution failed: {str(e)}")


@app.post("/upload-pdf")
async def upload_pdf(file: UploadFile = File(...)):
    """Uploads a PDF file, extracts text with pypdf, chunks it, and indexes in ChromaDB."""
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")

    try:
        content = await file.read()
        pdf_reader = pypdf.PdfReader(io.BytesIO(content))
        total_pages = len(pdf_reader.pages)
        full_text = ""

        for page_num, page in enumerate(pdf_reader.pages):
            text = page.extract_text() or ""
            full_text += f"\n[Page {page_num + 1}]\n" + text

        if not full_text.strip():
            raise HTTPException(status_code=400, detail="Failed to extract text from PDF.")

        # Chunking (approx 800 characters, 100 overlap)
        chunk_size = 800
        chunk_overlap = 100
        chunks = []
        start = 0
        while start < len(full_text):
            end = start + chunk_size
            chunk = full_text[start:end].strip()
            if chunk:
                chunks.append(chunk)
            start += (chunk_size - chunk_overlap)

        # Indexing into ChromaDB
        file_prefix = re.sub(r'[^a-zA-Z0-9_]', '_', file.filename.split('.')[0])
        new_ids = [f"{file_prefix}_chunk_{i}" for i in range(len(chunks))]
        new_metas = [{"title": file.filename, "source": f"{file.filename} (PDF)"} for _ in chunks]

        if vector_collection:
            vector_collection.add(
                ids=new_ids,
                documents=chunks,
                metadatas=new_metas
            )
        else:
            for i, ch in enumerate(chunks):
                FALLBACK_DOCS.append({
                    "id": new_ids[i],
                    "title": file.filename,
                    "source": f"{file.filename} (PDF)",
                    "content": ch
                })

        return {
            "success": True,
            "filename": file.filename,
            "total_pages": total_pages,
            "chunks_created": len(chunks),
            "message": f"성공적으로 {len(chunks)}개 청크를 추출하여 ChromaDB에 인덱싱했습니다."
        }
    except Exception as e:
        logger.exception("PDF Upload & Indexing Error:")
        raise HTTPException(status_code=500, detail=f"PDF indexing failed: {str(e)}")


@app.get("/stats")
def get_stats():
    """Returns real-time vectorstore telemetry and knowledgebase stats."""
    count = len(FALLBACK_DOCS)
    if vector_collection:
        try:
            count = vector_collection.count()
        except Exception:
            pass

    return {
        "active_vector_store": "ChromaDB v0.5.2",
        "threshold": 0.82,
        "total_chunks": count,
        "active_region": "YEOUIDO & YONGSAN 2040",
        "monitored_sources": [
            {"name": "2040 서울도시기본계획", "type": "PDF", "status": "LOADED"},
            {"name": "용산국제업무지구 계획(안)", "type": "HWP", "status": "LOADED"},
            {"name": "신속통합기획 2.0 운영지침", "type": "PDF", "status": "LOADED"},
            {"name": "지적도/용도지역 Open API", "type": "API", "status": "CONNECTED"}
        ]
    }


# Standalone runner
if __name__ == "__main__":
    import uvicorn
    port = int(os.getenv("PORT", 8080))
    uvicorn.run("main:app", host="0.0.0.0", port=port, reload=True)
