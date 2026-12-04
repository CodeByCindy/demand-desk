"""Language-model access through LangChain. The model only (1) picks which tool answers a question and (2) explains numbers already computed.
It never produces a forecast or a figure. With no API key configured everything still works: rules route the question and a template writes the summary."""
import json, os

def _provider():
    p = os.getenv('LLM_PROVIDER', '').strip().lower()
    if p: return p
    return 'anthropic' if os.getenv('ANTHROPIC_API_KEY') else 'openai' if os.getenv('OPENAI_API_KEY') else ''

def model_name():
    p = _provider()
    return os.getenv('LLM_MODEL') or {'anthropic': 'claude-haiku-5-5', 'openai': 'gpt-4.1-mini'}.get(p, '')

def get_chat_model():
    """A LangChain chat model, or None when no key/package is available."""
    p = _provider()
    try:
        if p == 'anthropic' and os.getenv('ANTHROPIC_API_KEY'):
            from langchain_anthropic import ChatAnthropic
            return ChatAnthropic(model=model_name(), max_tokens=700, timeout=40, max_retries=1)
        if p == 'openai' and os.getenv('OPENAI_API_KEY'):
            from langchain_openai import ChatOpenAI
            return ChatOpenAI(model=model_name(), temperature=0, timeout=40, max_retries=1)
    except ImportError:
        return None
    return None

def stack_status():
    tracing = os.getenv('LANGSMITH_TRACING', '').lower() == 'true' and bool(os.getenv('LANGSMITH_API_KEY'))
    return {'framework': 'LangGraph + LangChain', 'model': f'{_provider()}:{model_name()}' if get_chat_model() is not None else None, 'tracing': tracing, 'project': os.getenv('LANGSMITH_PROJECT', 'default') if tracing else None}

class LLMWriter:
    """Explains already-computed numbers. A LangChain prompt | model | parser chain."""
    def __init__(self, model=None):
        self.model = model if model is not None else get_chat_model()
    @property
    def enabled(self): return self.model is not None
    def explain(self, facts):
        if self.model is None: return ''
        from langchain_core.prompts import ChatPromptTemplate
        from langchain_core.output_parsers import StrOutputParser
        prompt = ChatPromptTemplate.from_messages([
            ('system', 'You are an analyst briefing a non-expert about electricity demand. Write 4-6 sentences of plain English. Use ONLY the numbers in the JSON facts; do not add any figure, cause or claim that is not in it. '
                       'Mention the expected peak and hour, the range, how accurate this method has been recently compared with "same day last week", and how it compares with CAISO\'s published forecast if present. Say that temperature is not used.'),
            ('human', '{facts}')])
        return (prompt | self.model | StrOutputParser()).invoke({'facts': json.dumps(facts)}, config={'run_name': 'explain-forecast', 'tags': ['explain']}).strip()
