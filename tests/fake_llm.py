"""A scripted stand-in for a LangChain chat model, so tests never call a real API."""
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult

class ScriptedChat(BaseChatModel):
    script: list = []          # each item: {'name':..., 'args': {...}} or {'text': '...'} or an Exception
    seen: list = []
    @property
    def _llm_type(self): return 'scripted'
    def bind_tools(self, tools, **kw): return self
    def _generate(self, messages, stop=None, run_manager=None, **kw):
        self.seen.append([m.content for m in messages]); item = self.script.pop(0)
        if isinstance(item, Exception): raise item
        msg = AIMessage(content=item.get('text', ''), tool_calls=[{'name': item['name'], 'args': item['args'], 'id': 'call_1', 'type': 'tool_call'}] if 'name' in item else [])
        return ChatResult(generations=[ChatGeneration(message=msg)])
