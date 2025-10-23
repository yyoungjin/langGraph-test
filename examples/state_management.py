"""
상태 관리 워크플로우 예제
복잡한 상태를 관리하는 워크플로우를 구현합니다.
"""

import os
from typing import TypedDict, Annotated, List, Optional
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph, END
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from datetime import datetime

# 환경 변수 로드
load_dotenv()

# 상태 정의
class WorkflowState(TypedDict):
    # 기본 정보
    task_name: str
    priority: str
    status: str
    
    # 진행 상황
    current_phase: str
    completed_steps: Annotated[List[str], "완료된 단계들"]
    pending_steps: Annotated[List[str], "대기 중인 단계들"]
    
    # 리소스 관리
    assigned_resources: Annotated[List[str], "할당된 리소스들"]
    required_resources: Annotated[List[str], "필요한 리소스들"]
    
    # 시간 관리
    start_time: Optional[str]
    estimated_duration: str
    actual_duration: Optional[str]
    
    # 품질 관리
    quality_score: float
    review_comments: Annotated[List[str], "검토 의견들"]
    
    # 오류 처리
    error_count: int
    error_messages: Annotated[List[str], "오류 메시지들"]
    retry_count: int

def create_state_management_workflow():
    """상태 관리 워크플로우 생성"""
    
    # LLM 초기화
    llm = ChatOpenAI(model="gpt-3.5-turbo", temperature=0.3)
    
    def initialize_task(state: WorkflowState):
        """작업 초기화 노드"""
        task_name = state["task_name"]
        
        init_prompt = f"""
        다음 작업을 초기화하고 필요한 단계들을 계획해주세요:
        
        작업명: {task_name}
        
        다음 정보를 제공해주세요:
        1. 작업 단계들 (5-7단계)
        2. 필요한 리소스들
        3. 예상 소요 시간
        4. 우선순위에 따른 조정사항
        """
        
        response = llm.invoke([
            SystemMessage(content="당신은 프로젝트 관리 전문가입니다. 작업을 체계적으로 초기화하고 계획을 수립합니다."),
            HumanMessage(content=init_prompt)
        ])
        
        # 기본 단계들 정의
        basic_steps = [
            "요구사항 분석",
            "설계 및 계획",
            "구현",
            "테스트",
            "배포",
            "문서화"
        ]
        
        return {
            "status": "initialized",
            "current_phase": "planning",
            "completed_steps": [],
            "pending_steps": basic_steps,
            "assigned_resources": [],
            "required_resources": ["개발자", "테스터", "문서 작성자"],
            "start_time": datetime.now().isoformat(),
            "estimated_duration": "2-3일",
            "quality_score": 0.0,
            "review_comments": [],
            "error_count": 0,
            "error_messages": [],
            "retry_count": 0
        }
    
    def execute_step(state: WorkflowState):
        """단계 실행 노드"""
        current_phase = state["current_phase"]
        pending_steps = state["pending_steps"]
        
        if not pending_steps:
            return {
                "status": "completed",
                "current_phase": "completed"
            }
        
        # 다음 단계 실행
        next_step = pending_steps[0]
        remaining_steps = pending_steps[1:]
        completed_steps = state["completed_steps"] + [next_step]
        
        # 단계별 실행 시뮬레이션
        execution_prompt = f"""
        다음 단계를 실행하고 결과를 보고해주세요:
        
        현재 단계: {next_step}
        작업명: {state["task_name"]}
        
        다음을 포함해주세요:
        1. 실행 내용
        2. 결과 상태
        3. 발견된 이슈 (있다면)
        4. 다음 단계 준비사항
        """
        
        response = llm.invoke([
            SystemMessage(content="당신은 작업 실행 전문가입니다. 각 단계를 체계적으로 실행하고 결과를 보고합니다."),
            HumanMessage(content=execution_prompt)
        ])
        
        # 품질 점수 업데이트 (랜덤 시뮬레이션)
        import random
        quality_improvement = random.uniform(0.1, 0.3)
        new_quality_score = min(1.0, state["quality_score"] + quality_improvement)
        
        return {
            "current_phase": next_step,
            "completed_steps": completed_steps,
            "pending_steps": remaining_steps,
            "quality_score": new_quality_score,
            "status": "in_progress" if remaining_steps else "completed"
        }
    
    def quality_check(state: WorkflowState):
        """품질 검사 노드"""
        quality_score = state["quality_score"]
        completed_steps = state["completed_steps"]
        
        check_prompt = f"""
        다음 작업의 품질을 검사하고 개선사항을 제안해주세요:
        
        작업명: {state["task_name"]}
        완료된 단계: {', '.join(completed_steps)}
        현재 품질 점수: {quality_score:.2f}
        
        다음을 평가해주세요:
        1. 각 단계별 품질
        2. 전체적인 완성도
        3. 개선이 필요한 부분
        4. 최종 품질 점수 제안
        """
        
        response = llm.invoke([
            SystemMessage(content="당신은 품질 관리 전문가입니다. 작업의 품질을 평가하고 개선방안을 제시합니다."),
            HumanMessage(content=check_prompt)
        ])
        
        # 검토 의견 추가
        review_comments = state["review_comments"] + [response.content]
        
        return {
            "review_comments": review_comments,
            "current_phase": "quality_check"
        }
    
    def error_handling(state: WorkflowState):
        """오류 처리 노드"""
        error_count = state["error_count"]
        
        if error_count > 0:
            error_prompt = f"""
            다음 오류들을 분석하고 해결방안을 제시해주세요:
            
            오류 개수: {error_count}
            오류 메시지들: {', '.join(state["error_messages"])}
            
            다음을 포함해주세요:
            1. 오류 원인 분석
            2. 해결 방안
            3. 재시도 전략
            4. 예방 조치
            """
            
            response = llm.invoke([
                SystemMessage(content="당신은 오류 처리 전문가입니다. 오류를 분석하고 효과적인 해결방안을 제시합니다."),
                HumanMessage(content=error_prompt)
            ])
            
            return {
                "retry_count": state["retry_count"] + 1,
                "error_messages": [],  # 오류 메시지 초기화
                "error_count": 0
            }
        
        return state
    
    def should_continue(state: WorkflowState):
        """다음 단계 결정"""
        status = state["status"]
        pending_steps = state["pending_steps"]
        error_count = state["error_count"]
        
        if error_count > 0:
            return "error_handling"
        elif status == "completed":
            return END
        elif pending_steps:
            return "execute_step"
        else:
            return "quality_check"
    
    # 그래프 구성
    workflow = StateGraph(WorkflowState)
    
    # 노드 추가
    workflow.add_node("initialize", initialize_task)
    workflow.add_node("execute_step", execute_step)
    workflow.add_node("quality_check", quality_check)
    workflow.add_node("error_handling", error_handling)
    
    # 엣지 설정
    workflow.set_entry_point("initialize")
    workflow.add_edge("initialize", "execute_step")
    
    workflow.add_conditional_edges(
        "execute_step",
        should_continue,
        {
            "execute_step": "execute_step",
            "quality_check": "quality_check",
            "error_handling": "error_handling",
            END: END
        }
    )
    
    workflow.add_conditional_edges(
        "quality_check",
        should_continue,
        {
            "execute_step": "execute_step",
            END: END
        }
    )
    
    workflow.add_edge("error_handling", "execute_step")
    
    # 그래프 컴파일
    app = workflow.compile()
    
    return app

def main():
    """메인 실행 함수"""
    print("📊 상태 관리 워크플로우 시스템")
    print("복잡한 작업의 상태를 체계적으로 관리하는 시스템입니다.")
    print("종료하려면 'quit' 또는 'exit'를 입력하세요.\n")
    
    # 상태 관리 워크플로우 생성
    workflow = create_state_management_workflow()
    
    while True:
        # 사용자 작업 입력 받기
        task_name = input("작업명을 입력하세요: ").strip()
        
        if task_name.lower() in ['quit', 'exit', '종료']:
            print("워크플로우 시스템을 종료합니다. 안녕히 가세요!")
            break
        
        if not task_name:
            continue
        
        print(f"\n🚀 '{task_name}' 작업을 시작합니다...\n")
        
        try:
            # 초기 상태 설정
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
                "retry_count": 0
            }
            
            # 워크플로우 실행
            result = workflow.invoke(initial_state)
            
            # 결과 출력
            print("=" * 60)
            print("📋 작업 완료 보고서")
            print("=" * 60)
            
            print(f"\n📝 작업명: {result['task_name']}")
            print(f"📊 상태: {result['status']}")
            print(f"⏱️ 시작 시간: {result['start_time']}")
            print(f"🎯 품질 점수: {result['quality_score']:.2f}")
            print(f"🔄 재시도 횟수: {result['retry_count']}")
            
            print(f"\n✅ 완료된 단계들:")
            for i, step in enumerate(result['completed_steps'], 1):
                print(f"  {i}. {step}")
            
            if result['review_comments']:
                print(f"\n📝 검토 의견:")
                for i, comment in enumerate(result['review_comments'], 1):
                    print(f"  {i}. {comment[:100]}...")
            
            print("=" * 60 + "\n")
            
        except Exception as e:
            print(f"오류가 발생했습니다: {e}\n")

if __name__ == "__main__":
    main()
