"""brewery talk: chat with a tuned run (or its base model) in a multi-turn loop. 
 
ChatSession keeps the conversation history and renders it with the model chat template; 
make_session loads a finished run once and gives you a session whose /base command switches 
between the tuned adapter and the base model, so you can compare them side by side. 
""" 
 
from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

log = logging.getLogger("brewery.chat") 
 
HELP = "commands: /base (toggle base model), /clear, /system <text>, /help, /exit" 
QUIT = ("/exit", "/quit", "/q") 
 
 
@dataclass 
class ChatSession: 
    """Conversation state; generate(messages) and base_generate(messages) produce answers.""" 
 
    generate: Callable[[list[dict[str, str]]], str] 
    base_generate: Callable[[list[dict[str, str]]], str] | None = None 
    system: str | None = None 
    max_turns: int = 8  # user+assistant pairs kept in the prompt 
    history: list[dict[str, str]] = field(default_factory=list) 
    use_base: bool = False 
 
    def messages(self, user: str) -> list[dict[str, str]]: 
        """The prompt messages: system message, recent history and the new user message.""" 
        out: list[dict[str, str]] = [] 
        if self.system: 
            out.append({"role": "system", "content": self.system}) 
        out.extend(self.history[-self.max_turns * 2:]) 
        out.append({"role": "user", "content": user}) 
        return out 
 
    def ask(self, user: str) -> str: 
        """One turn: generate an answer, remember it, return it.""" 
        fn = self.base_generate if (self.use_base and self.base_generate) else self.generate 
        answer = str(fn(self.messages(user))).strip() 
        self.history.append({"role": "user", "content": user}) 
        self.history.append({"role": "assistant", "content": answer}) 
        return answer 
 
    def handle(self, line: str) -> str | None: 
        """Run one input line; returns the text to print (None for blank input).""" 
        text = line.strip() 
        if not text: 
            return None 
        if text in QUIT: 
            raise SystemExit(0) 
        if text == "/help": 
            return HELP 
        if text == "/base": 
            if self.base_generate is None: 
                return "the base model is not loaded in this session" 
            self.use_base = not self.use_base 
            return "answering with the base model" if self.use_base else "answering with the tuned adapter" 
        if text == "/clear": 
            self.history.clear() 
            return "history cleared" 
        if text.startswith("/system"): 
            self.system = text[len("/system"):].strip() or None 
            return f"system prompt: {self.system}" if self.system else "system prompt cleared" 
        if text.startswith("/"): 
            return "unknown command; " + HELP 
        return self.ask(text) 
 
 
def render_messages(messages: list[dict[str, str]], tokenizer: Any = None) -> str: 
    """Chat-template the messages with the tokenizer, or a plain role-prefixed fallback.""" 
    if tokenizer is not None and getattr(tokenizer, "chat_template", None): 
        try: 
            return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True) 
        except Exception as exc:  # noqa: BLE001 - fall back to plain text 
            log.debug("chat template failed, using plain format: %s", exc) 
    return chr(10).join(f"{m['role']}: {m['content']}" for m in messages) + chr(10) + "assistant:" 
 
 
def make_session(run_dir: str | Path, *, system: str | None = None, max_new_tokens: int = 256, thinking: bool = False) -> ChatSession: 
    """Load a finished run once and build a session that generates with it. 
 
    The tuned adapter answers by default; /base switches to the base model (loaded in the 
    same process) so the two can be compared in one conversation. 
    """ 
    import torch

    from brewery_ai.train import model as tmodel
    from brewery_ai.train.infer import load_finetuned
 
    run_dir = Path(run_dir) 
    job, info, tok, model, is_adapter = load_finetuned(run_dir) 
    sampling = info.sampling("thinking" if thinking else "default") 
    stop = tmodel.stop_token_ids(tok, info) 
    fmt = info.chat_format_dict() 
    device = next(model.parameters()).device 
 
    def run(messages: list[dict[str, str]]) -> str: 
        kwargs: dict[str, Any] = {} 
        if fmt.get("thinking_flag"): 
            kwargs[fmt["thinking_flag"]] = thinking 
        enc = tok.apply_chat_template(messages, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt", **kwargs) 
        enc = {k: v.to(device) for k, v in enc.items()} 
        n = enc["input_ids"].shape[1] 
        with torch.no_grad(): 
            out = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=True, eos_token_id=stop, pad_token_id=tok.pad_token_id, **sampling) 
        return tok.decode(out[0][n:], skip_special_tokens=True).strip() 
 
    def run_base(messages: list[dict[str, str]]) -> str: 
        with model.disable_adapter(): 
            return run(messages) 
 
    return ChatSession(generate=run, base_generate=run_base if is_adapter else None, system=system) 
 
 
def run_cli(session: ChatSession, *, read: Callable[[str], str] = input, out: Callable[[str], Any] = print, prompt: str = "you> ") -> int: 
    """The interactive loop behind ``brewery talk`` (injectable read/out for tests).""" 
    out("type /help for commands") 
    while True: 
        try: 
            line = read(prompt) 
        except (EOFError, KeyboardInterrupt): 
            return 0  
        try: 
            reply = session.handle(line) 
        except SystemExit: 
            return 0  
        if reply is None: 
            continue 
        out(reply) 
