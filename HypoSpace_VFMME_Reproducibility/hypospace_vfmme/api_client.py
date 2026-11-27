"""Minimal OpenAI-compatible HTTP client, with explicit request accounting."""
import json
import os
import urllib.request
import urllib.error

class ChatClient:
    def __init__(self, base_url, model, key_env='OPENAI_API_KEY', temperature=.7, max_tokens=512, timeout=120, token_field='max_tokens', thinking='auto'):
        self.url=base_url.rstrip('/')+'/chat/completions'; self.model=model
        self.key=os.environ.get(key_env)
        if not self.key: raise RuntimeError(f'Please export {key_env} before API runs')
        if thinking not in ('auto','enabled','disabled'): raise ValueError('Invalid thinking mode')
        self.thinking=thinking
        self.temperature=temperature;self.max_tokens=max_tokens;self.timeout=timeout;self.token_field=token_field
    def generate(self,prompt):
        payload={'model':self.model,'messages':[{'role':'user','content':prompt}],self.token_field:self.max_tokens}
        if self.temperature is not None: payload['temperature']=self.temperature
        if self.thinking != 'auto': payload['thinking']={'type':self.thinking}
        req=urllib.request.Request(self.url,data=json.dumps(payload).encode(),headers={'Authorization':'Bearer '+self.key,'Content-Type':'application/json'},method='POST')
        try:
            with urllib.request.urlopen(req,timeout=self.timeout) as resp:
                result=json.load(resp)
        except urllib.error.HTTPError as e:
            # Do not print headers or provider response containing credentials.
            raise RuntimeError(f'HTTP {e.code}; stopped without automatic retry. Check provider/model/key/limit.') from None
        except (urllib.error.URLError,TimeoutError) as e:
            raise RuntimeError(f'Network failure ({type(e).__name__}); stopped without automatic retry.') from None
        choices=result.get('choices',[])
        if not choices: raise RuntimeError('Provider response has no choices; stopped')
        content=choices[0].get('message',{}).get('content') or ''
        if not isinstance(content,str): raise RuntimeError('Unexpected non-text API response')
        usage=result.get('usage') or {}
        inp=usage.get('prompt_tokens'); out=usage.get('completion_tokens'); total=usage.get('total_tokens')
        if total is None and isinstance(inp,int) and isinstance(out,int): total=inp+out
        return content,{'prompt_tokens':inp,'completion_tokens':out,'total_tokens':total,'finish_reason':choices[0].get('finish_reason'),'response_id':result.get('id'),'reasoning_chars':len(choices[0].get('message',{}).get('reasoning_content') or ''),'requested_thinking':self.thinking}
