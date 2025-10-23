"""
LangGraph 예제들을 웹 인터페이스로 실행할 수 있는 Streamlit 앱
"""

import streamlit as st
import os
import sys
from pathlib import Path

# 프로젝트 루트를 Python 경로에 추가
project_root = Path(__file__).parent
sys.path.append(str(project_root))

# 환경 변수 설정
from dotenv import load_dotenv

load_dotenv()


def main():
    st.set_page_config(page_title="LangGraph 예제 모음", page_icon="🤖", layout="wide")

    st.title("🤖 LangGraph 예제 모음")
    st.markdown("LangGraph를 사용한 다양한 AI 워크플로우 예제들을 체험해보세요!")

    # 사이드바에 예제 선택
    st.sidebar.title("📚 예제 선택")

    example = st.sidebar.selectbox(
        "실행할 예제를 선택하세요:",
        [
            "간단한 채팅봇",
            "다중 에이전트 협업",
            "RAG 시스템",
            "인간-에이전트 협업",
            "상태 관리 워크플로우",
        ],
    )

    # API 키 확인
    if not os.getenv("OPENAI_API_KEY"):
        st.error("⚠️ OpenAI API 키가 설정되지 않았습니다.")
        st.info("`.env` 파일에 `OPENAI_API_KEY=your_api_key`를 추가하세요.")
        return

    # 선택된 예제에 따라 실행
    if example == "간단한 채팅봇":
        run_simple_chatbot()
    elif example == "다중 에이전트 협업":
        run_multi_agent()
    elif example == "RAG 시스템":
        run_rag_system()
    elif example == "인간-에이전트 협업":
        run_human_agent()
    elif example == "상태 관리 워크플로우":
        run_state_management()


def run_simple_chatbot():
    st.header("💬 간단한 채팅봇")
    st.markdown("기본적인 대화형 AI 에이전트를 체험해보세요.")

    # 채팅봇 임포트 및 실행
    try:
        from examples.simple_chatbot import create_simple_chatbot

        if "chatbot_state" not in st.session_state:
            st.session_state.chatbot_state = {"messages": []}
            st.session_state.chatbot = create_simple_chatbot()

        # 채팅 인터페이스
        user_input = st.text_input("메시지를 입력하세요:", key="chatbot_input")

        if st.button("전송", key="chatbot_send"):
            if user_input:
                from langchain_core.messages import HumanMessage

                # 사용자 메시지 추가
                st.session_state.chatbot_state["messages"].append(
                    HumanMessage(content=user_input)
                )

                # 채팅봇 실행
                result = st.session_state.chatbot.invoke(st.session_state.chatbot_state)

                # 상태 업데이트
                st.session_state.chatbot_state = result

                st.rerun()

        # 채팅 기록 표시
        if st.session_state.chatbot_state["messages"]:
            st.subheader("💬 대화 기록")
            for i, msg in enumerate(st.session_state.chatbot_state["messages"]):
                if hasattr(msg, "content"):
                    if i % 2 == 0:  # 사용자 메시지
                        st.write(f"👤 사용자: {msg.content}")
                    else:  # 봇 메시지
                        st.write(f"🤖 봇: {msg.content}")

    except Exception as e:
        st.error(f"오류가 발생했습니다: {e}")


def run_multi_agent():
    st.header("🤝 다중 에이전트 협업")
    st.markdown("여러 에이전트가 협업하여 주제에 대한 완성된 글을 작성합니다.")

    try:
        from examples.multi_agent import create_multi_agent_system

        topic = st.text_input("작성할 주제를 입력하세요:", key="multi_agent_topic")

        if st.button("작업 시작", key="multi_agent_start"):
            if topic:
                with st.spinner("에이전트들이 협업 중입니다..."):
                    multi_agent = create_multi_agent_system()

                    initial_state = {
                        "messages": [],
                        "current_task": topic,
                        "task_status": "started",
                        "agent_responses": {},
                    }

                    result = multi_agent.invoke(initial_state)

                    # 결과 표시
                    responses = result["agent_responses"]

                    col1, col2, col3 = st.columns(3)

                    with col1:
                        st.subheader("🔍 연구 결과")
                        st.write(responses.get("researcher", "연구 결과 없음"))

                    with col2:
                        st.subheader("✍️ 작성된 글")
                        st.write(responses.get("writer", "작성된 글 없음"))

                    with col3:
                        st.subheader("📋 검토 결과")
                        st.write(responses.get("reviewer", "검토 결과 없음"))

    except Exception as e:
        st.error(f"오류가 발생했습니다: {e}")


def run_rag_system():
    st.header("🔍 RAG 시스템")
    st.markdown("문서 검색과 AI 생성을 결합한 질의응답 시스템입니다.")

    try:
        from examples.rag_system import create_rag_system

        # RAG 시스템을 한 번만 생성 (임베딩도 한 번만)
        if "rag_system" not in st.session_state:
            with st.spinner("RAG 시스템을 초기화하고 문서를 임베딩하는 중..."):
                st.session_state.rag_system = create_rag_system()
                st.success("✅ RAG 시스템이 준비되었습니다!")

        query = st.text_input("질문을 입력하세요:", key="rag_query")

        if st.button("검색 및 답변 생성", key="rag_search"):
            if query:
                with st.spinner("문서를 검색하고 답변을 생성 중입니다..."):
                    initial_state = {
                        "query": query,
                        "retrieved_docs": [],
                        "answer": "",
                        "context": "",
                    }

                    result = st.session_state.rag_system.invoke(initial_state)

                    # 검색된 문서 표시
                    st.subheader("📄 검색된 문서들")
                    for i, doc in enumerate(result["retrieved_docs"], 1):
                        with st.expander(f"문서 {i}"):
                            st.write(doc.page_content)

                    # AI 답변 표시
                    st.subheader("🤖 AI 답변")
                    st.write(result["answer"])

    except Exception as e:
        st.error(f"오류가 발생했습니다: {e}")


def run_human_agent():
    st.header("🤝 인간-에이전트 협업")
    st.markdown("AI와 함께 작업을 계획하고 실행하는 시스템입니다.")

    try:
        from examples.human_in_loop import create_human_agent_collaboration

        task = st.text_input("수행할 작업을 입력하세요:", key="human_agent_task")

        if st.button("협업 시작", key="human_agent_start"):
            if task:
                st.info(
                    "이 예제는 터미널에서 실행하는 것이 더 적합합니다. 웹 인터페이스에서는 제한된 기능만 제공됩니다."
                )

                with st.spinner("AI가 작업을 분석 중입니다..."):
                    collaboration_system = create_human_agent_collaboration()

                    state = {
                        "task": task,
                        "current_step": "start",
                        "ai_suggestion": "",
                        "human_feedback": "",
                        "final_result": "",
                        "needs_human_input": False,
                        "step_count": 0,
                    }

                    # 첫 번째 단계 실행
                    result = collaboration_system.invoke(state)

                    st.subheader("🤖 AI 제안")
                    st.write(result["ai_suggestion"])

                    st.info(
                        "더 자세한 협업을 위해서는 터미널에서 실행해보세요: `python examples/human_in_loop.py`"
                    )

    except Exception as e:
        st.error(f"오류가 발생했습니다: {e}")


def run_state_management():
    st.header("📊 상태 관리 워크플로우")
    st.markdown("복잡한 작업의 상태를 체계적으로 관리하는 시스템입니다.")

    try:
        from examples.state_management import create_state_management_workflow

        task_name = st.text_input("작업명을 입력하세요:", key="state_task")

        if st.button("워크플로우 시작", key="state_start"):
            if task_name:
                with st.spinner("워크플로우를 실행 중입니다..."):
                    workflow = create_state_management_workflow()

                    initial_state = {
                        "task_name": task_name,
                        "priority": "medium",
                        "status": "pending",
                        "current_phase": "",
                        "completed_steps": [],
                        "pending_steps": [],
                        "assigned_resources": [],
                        "required_resources": [],
                        "start_time": None,
                        "estimated_duration": "",
                        "actual_duration": None,
                        "quality_score": 0.0,
                        "review_comments": [],
                        "error_count": 0,
                        "error_messages": [],
                        "retry_count": 0,
                    }

                    result = workflow.invoke(initial_state)

                    # 결과 표시
                    col1, col2 = st.columns(2)

                    with col1:
                        st.subheader("📋 작업 정보")
                        st.write(f"**작업명:** {result['task_name']}")
                        st.write(f"**상태:** {result['status']}")
                        st.write(f"**시작 시간:** {result['start_time']}")
                        st.write(f"**품질 점수:** {result['quality_score']:.2f}")
                        st.write(f"**재시도 횟수:** {result['retry_count']}")

                    with col2:
                        st.subheader("✅ 완료된 단계들")
                        for i, step in enumerate(result["completed_steps"], 1):
                            st.write(f"{i}. {step}")

                    if result["review_comments"]:
                        st.subheader("📝 검토 의견")
                        for i, comment in enumerate(result["review_comments"], 1):
                            with st.expander(f"검토 의견 {i}"):
                                st.write(comment)

    except Exception as e:
        st.error(f"오류가 발생했습니다: {e}")


if __name__ == "__main__":
    main()
