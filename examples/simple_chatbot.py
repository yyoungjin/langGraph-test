"""
간단한 채팅봇 예제
LangGraph를 사용하여 기본적인 대화형 AI 에이전트를 구현합니다.
"""

import os
from typing import TypedDict, Annotated
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph, END
from langgraph.prebuilt import ToolNode
from langchain_core.messages import HumanMessage, AIMessage

# 환경 변수 로드
load_dotenv()

# 상태 정의
class ChatState(TypedDict):
    messages: Annotated[list, "대화 메시지 목록"]

def create_simple_chatbot():
    """간단한 채팅봇 그래프 생성"""
    
    # LLM 초기화
    llm = ChatOpenAI(model="gpt-3.5-turbo", temperature=0.7)
    
    def chat_node(state: ChatState):
        """채팅 노드 - 사용자 메시지에 응답"""
        messages = state["messages"]
        
        # 마지막 메시지가 사용자 메시지인지 확인
        if messages and isinstance(messages[-1], HumanMessage):
            # LLM에게 응답 생성 요청
            response = llm.invoke(messages)
            messages.append(response)
        
        return {"messages": messages}
    
    # 그래프 구성
    workflow = StateGraph(ChatState)
    
    # 노드 추가
    workflow.add_node("chat", chat_node)
    
    # 엣지 설정
    workflow.set_entry_point("chat")
    workflow.add_edge("chat", END)
    
    # 그래프 컴파일
    app = workflow.compile()
    
    return app

def main():
    """메인 실행 함수"""
    print("🤖 간단한 LangGraph 채팅봇")
    print("종료하려면 'quit' 또는 'exit'를 입력하세요.\n")
    
    # 채팅봇 생성
    chatbot = create_simple_chatbot()
    
    # 초기 상태
    state = {"messages": []}
    
    while True:
        # 사용자 입력 받기
        user_input = input("사용자: ").strip()
        
        if user_input.lower() in ['quit', 'exit', '종료']:
            print("채팅봇을 종료합니다. 안녕히 가세요!")
            break
        
        if not user_input:
            continue
        
        try:
            # 사용자 메시지 추가
            state["messages"].append(HumanMessage(content=user_input))
            
            # 채팅봇 실행
            result = chatbot.invoke(state)
            
            # 응답 출력
            if result["messages"]:
                last_message = result["messages"][-1]
                if isinstance(last_message, AIMessage):
                    print(f"봇: {last_message.content}\n")
            
            # 상태 업데이트
            state = result
            
        except Exception as e:
            print(f"오류가 발생했습니다: {e}\n")

if __name__ == "__main__":
    main()
