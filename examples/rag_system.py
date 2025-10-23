"""
RAG (Retrieval-Augmented Generation) 시스템 예제
문서 검색과 생성 AI를 결합한 시스템을 구현합니다.
"""

import os
from typing import TypedDict, Annotated, List
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from langgraph.graph import StateGraph, END
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage

# 환경 변수 로드
load_dotenv()


# 상태 정의
class RAGState(TypedDict):
    query: str
    retrieved_docs: Annotated[List[Document], "검색된 문서들"]
    answer: str
    context: str


# 샘플 문서 데이터
SAMPLE_DOCUMENTS = [
    "LangGraph는 LangChain의 확장으로, 복잡한 AI 워크플로우를 그래프 구조로 표현할 수 있게 해줍니다. 상태 기반의 다중 액터 애플리케이션을 구축할 수 있으며, 순환, 분기, 영속성 등의 기능을 지원합니다.",
    "LangGraph의 주요 특징은 다음과 같습니다: 1) 그래프 기반 워크플로우 설계, 2) 상태 관리, 3) 다중 에이전트 협업, 4) 인간-에이전트 협업 지원, 5) 복잡한 의사결정 로직 구현이 가능합니다.",
    "LangGraph를 사용하면 다양한 애플리케이션을 구축할 수 있습니다. 예를 들어, 자동화된 고객 서비스 시스템, 복잡한 데이터 분석 파이프라인, 다단계 의사결정 시스템, 그리고 창작 도구 등이 있습니다.",
    "LangGraph의 설치와 기본 사용법은 간단합니다. pip install langgraph 명령어로 설치하고, StateGraph 클래스를 사용하여 그래프를 정의할 수 있습니다. 각 노드는 함수로 구현되며, 엣지로 연결됩니다.",
    "LangGraph에서 상태 관리는 TypedDict를 사용하여 정의됩니다. 상태는 각 노드 간에 전달되며, 노드에서 상태를 수정하고 다음 노드로 전달할 수 있습니다. 이를 통해 복잡한 워크플로우의 상태를 효과적으로 관리할 수 있습니다.",
]


def create_rag_system():
    """RAG 시스템 생성"""

    # LLM 및 임베딩 모델 초기화
    llm = ChatOpenAI(model="gpt-3.5-turbo", temperature=0.3)
    embeddings = OpenAIEmbeddings()

    # 문서를 청크로 분할
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=100)

    # 샘플 문서를 Document 객체로 변환
    documents = [Document(page_content=doc) for doc in SAMPLE_DOCUMENTS]
    chunks = text_splitter.split_documents(documents)

    # 벡터 스토어 생성 (파일 저장)
    vectorstore_path = "vectorstore"

    # 기존 벡터 스토어가 있으면 로드, 없으면 새로 생성
    if os.path.exists(vectorstore_path):
        print("📁 기존 벡터 스토어를 로드합니다...")
        vectorstore = FAISS.load_local(
            vectorstore_path, embeddings, allow_dangerous_deserialization=True
        )
    else:
        print("🔄 새로운 벡터 스토어를 생성하고 저장합니다...")
        vectorstore = FAISS.from_documents(chunks, embeddings)
        vectorstore.save_local(vectorstore_path)
        print("✅ 벡터 스토어가 저장되었습니다!")

    def retrieve_documents(state: RAGState):
        """문서 검색 노드"""
        query = state["query"]

        # 유사한 문서 검색
        retrieved_docs = vectorstore.similarity_search(query, k=3)

        return {"retrieved_docs": retrieved_docs}

    def generate_answer(state: RAGState):
        """답변 생성 노드"""
        query = state["query"]
        retrieved_docs = state["retrieved_docs"]

        # 검색된 문서들을 컨텍스트로 결합
        context = "\n\n".join([doc.page_content for doc in retrieved_docs])

        # 프롬프트 구성
        prompt = f"""
        다음 컨텍스트를 바탕으로 질문에 답변해주세요.
        
        컨텍스트:
        {context}
        
        질문: {query}
        
        답변 시 다음 사항을 고려해주세요:
        1. 컨텍스트에 기반한 정확한 정보 제공
        2. 명확하고 이해하기 쉬운 설명
        3. 관련된 추가 정보가 있다면 포함
        4. 컨텍스트에 없는 내용은 추측하지 말고 명시
        """

        response = llm.invoke(
            [
                SystemMessage(
                    content="당신은 주어진 컨텍스트를 바탕으로 정확하고 유용한 답변을 제공하는 AI 어시스턴트입니다."
                ),
                HumanMessage(content=prompt),
            ]
        )

        return {"answer": response.content, "context": context}

    # 그래프 구성
    workflow = StateGraph(RAGState)

    # 노드 추가
    workflow.add_node("retrieve", retrieve_documents)
    workflow.add_node("generate", generate_answer)

    # 엣지 설정
    workflow.set_entry_point("retrieve")
    workflow.add_edge("retrieve", "generate")
    workflow.add_edge("generate", END)

    # 그래프 컴파일
    app = workflow.compile()

    return app


def main():
    """메인 실행 함수"""
    print("🔍 RAG (Retrieval-Augmented Generation) 시스템")
    print("문서 검색과 AI 생성을 결합한 질의응답 시스템입니다.")
    print("종료하려면 'quit' 또는 'exit'를 입력하세요.\n")

    # RAG 시스템 생성
    rag_system = create_rag_system()

    while True:
        # 사용자 질문 받기
        query = input("질문을 입력하세요: ").strip()

        if query.lower() in ["quit", "exit", "종료"]:
            print("RAG 시스템을 종료합니다. 안녕히 가세요!")
            break

        if not query:
            continue

        print(f"\n🔍 '{query}' 질문을 처리 중...\n")

        try:
            # 초기 상태 설정
            initial_state = {
                "query": query,
                "retrieved_docs": [],
                "answer": "",
                "context": "",
            }

            # RAG 시스템 실행
            result = rag_system.invoke(initial_state)

            # 결과 출력
            print("=" * 60)
            print("📋 검색된 문서들:")
            print("=" * 60)

            for i, doc in enumerate(result["retrieved_docs"], 1):
                print(f"\n📄 문서 {i}:")
                print("-" * 40)
                print(
                    doc.page_content[:200] + "..."
                    if len(doc.page_content) > 200
                    else doc.page_content
                )

            print("\n" + "=" * 60)
            print("🤖 AI 답변:")
            print("=" * 60)
            print(result["answer"])
            print("=" * 60 + "\n")

        except Exception as e:
            print(f"오류가 발생했습니다: {e}\n")


if __name__ == "__main__":
    main()
