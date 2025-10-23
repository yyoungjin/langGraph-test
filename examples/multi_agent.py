"""
다중 에이전트 워크플로우 예제
여러 에이전트가 협업하여 복잡한 작업을 수행하는 시스템을 구현합니다.
"""

import os
from typing import TypedDict, Annotated
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph, END
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage

# 환경 변수 로드
load_dotenv()

# 상태 정의
class MultiAgentState(TypedDict):
    messages: Annotated[list, "메시지 목록"]
    current_task: str
    task_status: str
    agent_responses: Annotated[dict, "에이전트별 응답"]

def create_multi_agent_system():
    """다중 에이전트 시스템 생성"""
    
    # LLM 초기화
    llm = ChatOpenAI(model="gpt-3.5-turbo", temperature=0.7)
    
    def researcher_agent(state: MultiAgentState):
        """연구 에이전트 - 주제에 대한 정보 수집"""
        task = state["current_task"]
        
        research_prompt = f"""
        다음 주제에 대해 상세한 정보를 수집하고 분석해주세요:
        주제: {task}
        
        다음 항목들을 포함해주세요:
        1. 핵심 개념 설명
        2. 주요 특징
        3. 장단점
        4. 실제 사용 사례
        """
        
        response = llm.invoke([
            SystemMessage(content="당신은 전문 연구원입니다. 주어진 주제에 대해 체계적이고 상세한 분석을 제공합니다."),
            HumanMessage(content=research_prompt)
        ])
        
        agent_responses = state.get("agent_responses", {})
        agent_responses["researcher"] = response.content
        
        return {
            "agent_responses": agent_responses,
            "task_status": "research_completed"
        }
    
    def writer_agent(state: MultiAgentState):
        """작가 에이전트 - 연구 결과를 바탕으로 글 작성"""
        research_result = state["agent_responses"].get("researcher", "")
        task = state["current_task"]
        
        writing_prompt = f"""
        다음 연구 결과를 바탕으로 '{task}'에 대한 매력적이고 읽기 쉬운 글을 작성해주세요:
        
        연구 결과:
        {research_result}
        
        다음 구조로 작성해주세요:
        1. 흥미로운 도입부
        2. 핵심 내용 설명
        3. 실용적인 팁이나 조언
        4. 마무리
        """
        
        response = llm.invoke([
            SystemMessage(content="당신은 전문 작가입니다. 복잡한 내용을 일반인도 이해하기 쉽게 작성합니다."),
            HumanMessage(content=writing_prompt)
        ])
        
        agent_responses = state["agent_responses"]
        agent_responses["writer"] = response.content
        
        return {
            "agent_responses": agent_responses,
            "task_status": "writing_completed"
        }
    
    def reviewer_agent(state: MultiAgentState):
        """검토 에이전트 - 작성된 글의 품질 검토 및 개선 제안"""
        written_content = state["agent_responses"].get("writer", "")
        
        review_prompt = f"""
        다음 글을 검토하고 개선 제안을 해주세요:
        
        {written_content}
        
        다음 관점에서 검토해주세요:
        1. 내용의 정확성
        2. 가독성과 구조
        3. 개선할 점
        4. 최종 평가
        """
        
        response = llm.invoke([
            SystemMessage(content="당신은 전문 편집자입니다. 글의 품질을 검토하고 개선 방안을 제시합니다."),
            HumanMessage(content=review_prompt)
        ])
        
        agent_responses = state["agent_responses"]
        agent_responses["reviewer"] = response.content
        
        return {
            "agent_responses": agent_responses,
            "task_status": "review_completed"
        }
    
    def should_continue(state: MultiAgentState):
        """다음 단계 결정"""
        status = state["task_status"]
        if status == "research_completed":
            return "writer"
        elif status == "writing_completed":
            return "reviewer"
        else:
            return END
    
    # 그래프 구성
    workflow = StateGraph(MultiAgentState)
    
    # 노드 추가
    workflow.add_node("researcher", researcher_agent)
    workflow.add_node("writer", writer_agent)
    workflow.add_node("reviewer", reviewer_agent)
    
    # 엣지 설정
    workflow.set_entry_point("researcher")
    workflow.add_conditional_edges(
        "researcher",
        should_continue,
        {
            "writer": "writer",
            END: END
        }
    )
    workflow.add_conditional_edges(
        "writer",
        should_continue,
        {
            "reviewer": "reviewer",
            END: END
        }
    )
    workflow.add_edge("reviewer", END)
    
    # 그래프 컴파일
    app = workflow.compile()
    
    return app

def main():
    """메인 실행 함수"""
    print("🤖 다중 에이전트 협업 시스템")
    print("여러 에이전트가 협업하여 주제에 대한 완성된 글을 작성합니다.\n")
    
    # 다중 에이전트 시스템 생성
    multi_agent = create_multi_agent_system()
    
    while True:
        # 사용자 입력 받기
        topic = input("작성할 주제를 입력하세요 (종료: quit): ").strip()
        
        if topic.lower() in ['quit', 'exit', '종료']:
            print("시스템을 종료합니다. 안녕히 가세요!")
            break
        
        if not topic:
            continue
        
        print(f"\n📝 '{topic}' 주제로 작업을 시작합니다...\n")
        
        try:
            # 초기 상태 설정
            initial_state = {
                "messages": [],
                "current_task": topic,
                "task_status": "started",
                "agent_responses": {}
            }
            
            # 시스템 실행
            result = multi_agent.invoke(initial_state)
            
            # 결과 출력
            print("=" * 60)
            print("📊 최종 결과")
            print("=" * 60)
            
            responses = result["agent_responses"]
            
            print("\n🔍 연구 결과:")
            print("-" * 40)
            print(responses.get("researcher", "연구 결과 없음"))
            
            print("\n✍️ 작성된 글:")
            print("-" * 40)
            print(responses.get("writer", "작성된 글 없음"))
            
            print("\n📋 검토 결과:")
            print("-" * 40)
            print(responses.get("reviewer", "검토 결과 없음"))
            
            print("\n" + "=" * 60)
            
        except Exception as e:
            print(f"오류가 발생했습니다: {e}\n")

if __name__ == "__main__":
    main()
