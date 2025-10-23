# LangGraph 프로젝트 예제

이 프로젝트는 LangGraph를 사용하여 다양한 AI 워크플로우를 구현하는 예제들을 포함합니다.

## 설치 방법

```bash
pip install -r requirements.txt
```

## 환경 설정

`.env` 파일을 생성하고 다음 환경 변수를 설정하세요:

```
OPENAI_API_KEY=your_openai_api_key_here
TAVILY_API_KEY=your_tavily_api_key_here
```

## 예제들

1. **간단한 채팅봇** (`examples/simple_chatbot.py`)
   - 기본적인 대화형 AI 에이전트

2. **다중 에이전트 워크플로우** (`examples/multi_agent.py`)
   - 여러 에이전트가 협업하는 시스템

3. **RAG 시스템** (`examples/rag_system.py`)
   - 검색 증강 생성 시스템

4. **인간-에이전트 협업** (`examples/human_in_loop.py`)
   - 사용자와 AI가 협업하는 시스템

5. **상태 관리 워크플로우** (`examples/state_management.py`)
   - 복잡한 상태를 관리하는 워크플로우

## 실행 방법

각 예제는 독립적으로 실행할 수 있습니다:

```bash
python examples/simple_chatbot.py
```
