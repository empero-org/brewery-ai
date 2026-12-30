"""brewery talk: ChatSession history, commands, prompt rendering and the CLI loop.""" 
 
import pytest

from brewery_ai.train.chat import HELP, ChatSession, render_messages, run_cli


def _echo(messages): 
    return "re: " + messages[-1]["content"] 
 
 
def test_ask_remembers_the_turn(): 
    s = ChatSession(generate=_echo) 
    assert s.ask("hello") == "re: hello" 
    assert s.history == [{"role": "user", "content": "hello"}, {"role": "assistant", "content": "re: hello"}] 
 
 
def test_system_prompt_and_history_are_sent(): 
    seen = [] 
 
    def gen(messages): 
        seen.append(list(messages)) 
        return "ok" 
 
    s = ChatSession(generate=gen) 
    s.handle("/system be brief") 
    s.ask("one") 
    s.ask("two") 
    assert seen[-1][0] == {"role": "system", "content": "be brief"} 
    assert [m["content"] for m in seen[-1][1:]] == ["one", "ok", "two"] 
 
 
def test_history_is_trimmed_to_max_turns(): 
    s = ChatSession(generate=_echo, max_turns=2) 
    for i in range(5): 
        s.ask(f"q{i}") 
    seen = s.messages("last") 
    assert len(seen) == 5  
    assert seen[0]["content"] == "q3" 
 
 
def test_base_toggle_switches_the_generator(): 
    s = ChatSession(generate=lambda m: "tuned", base_generate=lambda m: "base") 
    assert s.handle("/base") == "answering with the base model" 
    assert s.ask("hi") == "base" 
    assert s.handle("/base") == "answering with the tuned adapter" 
    assert s.ask("hi") == "tuned" 
 
 
def test_base_toggle_without_a_base_model(): 
    s = ChatSession(generate=_echo) 
    assert "not loaded" in s.handle("/base") 
    assert s.use_base is False 
 
 
def test_clear_and_unknown_commands(): 
    s = ChatSession(generate=_echo) 
    s.ask("hello") 
    assert s.handle("/clear") == "history cleared" and s.history == [] 
    assert s.handle("/nope") == "unknown command; " + HELP 
    assert s.handle("   ") is None 
    assert s.handle("/help") == HELP 
 
 
def test_exit_raises_system_exit(): 
    with pytest.raises(SystemExit): 
        ChatSession(generate=_echo).handle("/exit") 
 
 
def test_render_messages_uses_the_chat_template_when_available(): 
    class Tok: 
        chat_template = "x" 
 
        def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True): 
            return "|".join(f"{m['role']}:{m['content']}" for m in messages) + "|assistant:" 
 
    out = render_messages([{"role": "user", "content": "hi"}], Tok()) 
    assert out == "user:hi|assistant:" 
 
 
def test_render_messages_falls_back_to_plain_text(): 
    out = render_messages([{"role": "system", "content": "s"}, {"role": "user", "content": "hi"}]) 
    assert out == "system: s" + chr(10) + "user: hi" + chr(10) + "assistant:" 
 
 
def test_run_cli_loop(): 
    lines = iter(["hello", "/clear", "", "/exit"]) 
    printed = [] 
    s = ChatSession(generate=_echo) 
    assert run_cli(s, read=lambda prompt: next(lines), out=printed.append) == 0  
    assert printed == ["type /help for commands", "re: hello", "history cleared"] 
 
 
def test_run_cli_handles_eof(): 
    def read(prompt): 
        raise EOFError 
 
    assert run_cli(ChatSession(generate=_echo), read=read, out=lambda s: None) == 0  
 
 
def test_cli_registers_talk(): 
    from brewery_ai import cli
 
    args = cli._parser().parse_args(["talk", "run_dir", "--system", "be brief", "--max-new-tokens", "64"]) 
    assert args.cmd == "talk" and args.system == "be brief" and args.max_new_tokens == 64  
