"""
인간-에이전트 협업 (Human-in-the-Loop) 예제
사용자와 AI가 협업하여 작업을 수행하는 시스템을 구현합니다.
"""

import os
from typing import TypedDict, Annotated, Literal
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph, END
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage

# 환경 변수 로드
load_dotenv()

# 상태 정의
class HumanAgentState(TypedDict):
    task: str
    current_step: str
    ai_suggestion: str
    human_feedback: str
    final_result: str
    needs_human_input: bool
    step_count: int

def create_human_agent_collaboration():
    """인간-에이전트 협업 시스템 생성"""
    
    # LLM 초기화
    llm = ChatOpenAI(model="gpt-3.5-turbo", temperature=0.7)
    
    def analyze_task(state: HumanAgentState):
        """작업 분석 노드"""
        task = state["task"]
        
        analysis_prompt = f"""
        다음 작업을 분석하고 실행 계획을 제안해주세요:
        
        작업: {task}
        
        다음 항목들을 포함해주세요:
        1. 작업의 복잡도 평가
        2. 필요한 단계들
        3. 예상 소요 시간
        4. 필요한 리소스
        5. 잠재적 위험 요소
        """
        
        response = llm.invoke([
            SystemMessage(content="당신은 프로젝트 관리 전문가입니다. 작업을 체계적으로 분석하고 실행 계획을 수립합니다."),
            HumanMessage(content=analysis_prompt)
        ])
        
        return {
            "ai_suggestion": response.content,
            "current_step": "analysis",
            "needs_human_input": True,
            "step_count": state.get("step_count", 0) + 1
        }
    
    def create_plan(state: HumanAgentState):
        """계획 수립 노드"""
        task = state["task"]
        human_feedback = state["human_feedback"]
        
        planning_prompt = f"""
        다음 작업에 대한 상세한 실행 계획을 수립해주세요:
        
        작업: {task}
        사용자 피드백: {human_feedback}
        
        다음 구조로 계획을 작성해주세요:
        1. 목표 정의
        2. 세부 단계별 계획
        3. 각 단계별 체크포인트
        4. 성공 기준
        5. 백업 계획
        """
        
        response = llm.invoke([
            SystemMessage(content="당신은 전략 기획 전문가입니다. 체계적이고 실행 가능한 계획을 수립합니다."),
            HumanMessage(content=planning_prompt)
        ])
        
        return {
            "ai_suggestion": response.content,
            "current_step": "planning",
            "needs_human_input": True,
            "step_count": state["step_count"] + 1
        }
    
    def execute_plan(state: HumanAgentState):
        """계획 실행 노드"""
        task = state["task"]
        human_feedback = state["human_feedback"]
        
        execution_prompt = f"""
        다음 계획을 바탕으로 실제 실행 단계를 제안해주세요:
        
        작업: {task}
        사용자 피드백: {human_feedback}
        
        다음을 포함해주세요:
        1. 즉시 실행 가능한 첫 번째 단계
        2. 필요한 도구나 리소스
        3. 예상 결과
        4. 다음 단계 제안
        """
        
        response = llm.invoke([
            SystemMessage(content="당신은 실행 전문가입니다. 계획을 실제 행동으로 옮기는 방법을 제시합니다."),
            HumanMessage(content=execution_prompt)
        ])
        
        return {
            "ai_suggestion": response.content,
            "current_step": "execution",
            "needs_human_input": True,
            "step_count": state["step_count"] + 1
        }
    
    def finalize_result(state: HumanAgentState):
        """결과 정리 노드"""
        task = state["task"]
        human_feedback = state["human_feedback"]
        
        finalization_prompt = f"""
        다음 작업의 최종 결과를 정리해주세요:
        
        작업: {task}
        사용자 피드백: {human_feedback}
        
        다음을 포함해주세요:
        1. 완료된 작업 요약
        2. 달성된 목표
        3. 학습된 교훈
        4. 향후 개선 방안
        """
        
        response = llm.invoke([
            SystemMessage(content="당신은 프로젝트 완료 전문가입니다. 작업 결과를 체계적으로 정리하고 향후 개선점을 제시합니다."),
            HumanMessage(content=finalization_prompt)
        ])
        
        return {
            "final_result": response.content,
            "current_step": "completed",
            "needs_human_input": False,
            "step_count": state["step_count"] + 1
        }
    
    def should_continue(state: HumanAgentState):
        """다음 단계 결정"""
        step = state["current_step"]
        step_count = state["step_count"]
        
        if step == "analysis":
            return "planning"
        elif step == "planning":
            return "execution"
        elif step == "execution":
            return "finalize"
        else:
            return END
    
    # 그래프 구성
    workflow = StateGraph(HumanAgentState)
    
    # 노드 추가
    workflow.add_node("analyze", analyze_task)
    workflow.add_node("planning", create_plan)
    workflow.add_node("execution", execute_plan)
    workflow.add_node("finalize", finalize_result)
    
    # 엣지 설정
    workflow.set_entry_point("analyze")
    workflow.add_conditional_edges(
        "analyze",
        should_continue,
        {
            "planning": "planning",
            END: END
        }
    )
    workflow.add_conditional_edges(
        "planning",
        should_continue,
        {
            "execution": "execution",
            END: END
        }
    )
    workflow.add_conditional_edges(
        "execution",
        should_continue,
        {
            "finalize": "finalize",
            END: END
        }
    )
    workflow.add_edge("finalize", END)
    
    # 그래프 컴파일
    app = workflow.compile()
    
    return app

def get_human_feedback(prompt: str) -> str:
    """사용자로부터 피드백 받기"""
    print(f"\n💬 {prompt}")
    feedback = input("피드백을 입력하세요: ").strip()
    return feedback if feedback else "피드백 없음"

def main():
    """메인 실행 함수"""
    print("🤝 인간-에이전트 협업 시스템")
    print("AI와 함께 작업을 계획하고 실행하는 시스템입니다.")
    print("종료하려면 'quit' 또는 'exit'를 입력하세요.\n")
    
    # 협업 시스템 생성
    collaboration_system = create_human_agent_collaboration()
    
    while True:
        # 사용자 작업 입력 받기
        task = input("수행할 작업을 입력하세요: ").strip()
        
        if task.lower() in ['quit', 'exit', '종료']:
            print("협업 시스템을 종료합니다. 안녕히 가세요!")
            break
        
        if not task:
            continue
        
        print(f"\n🚀 '{task}' 작업을 시작합니다...\n")
        
        try:
            # 초기 상태 설정
            state = {
                "task": task,
                "current_step": "start",
                "ai_suggestion": "",
                "human_feedback": "",
                "final_result": "",
                "needs_human_input": False,
                "step_count": 0
            }
            
            # 각 단계별 실행
            while state["current_step"] != "completed":
                # AI 제안 생성
                result = collaboration_system.invoke(state)
                state.update(result)
                
                # AI 제안 출력
                print("=" * 60)
                print(f"🤖 AI 제안 ({state['current_step']} 단계):")
                print("=" * 60)
                print(state["ai_suggestion"])
                print("=" * 60)
                
                # 사용자 피드백 받기
                if state["needs_human_input"]:
                    feedback_prompt = f"이 제안에 대한 피드백을 주세요 (다음 단계로 진행: 'next'):"
                    feedback = get_human_feedback(feedback_prompt)
                    
                    if feedback.lower() == 'next':
                        state["human_feedback"] = "다음 단계로 진행"
                    else:
                        state["human_feedback"] = feedback
                else:
                    break
            
            # 최종 결과 출력
            if state["final_result"]:
                print("\n" + "=" * 60)
                print("🎉 최종 결과:")
                print("=" * 60)
                print(state["final_result"])
                print("=" * 60 + "\n")
            
        except Exception as e:
            print(f"오류가 발생했습니다: {e}\n")

if __name__ == "__main__":
    main()
